"""Frozen semantic encoders, vector caching, and exact-character bucket retrieval."""
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from polyphone.examples import TrainExample, TrainIndex, mark_sentence

DEFAULT_RETRIEVER_MODEL = "hfl/chinese-macbert-base"
POOLING_MODES = ("target", "mean", "cls", "last")


@dataclass(frozen=True)
class RetrievedExample:
    example: TrainExample
    score: float


def _unpack_row(row):
    if isinstance(row, TrainExample):
        return row.sentence, row.position, row.char
    sentence, position, char = row[:3]
    return sentence, position, char


def corpus_fingerprint(rows):
    """Deterministic SHA-256 fingerprint of the training corpus rows."""
    hasher = hashlib.sha256()
    for row in rows:
        if isinstance(row, TrainExample):
            sentence, position, char, label = row.sentence, row.position, row.char, row.label
        else:
            sentence, position, char, label = row
        hasher.update(f"{sentence}\t{position}\t{char}\t{label}\n".encode("utf-8"))
    return hasher.hexdigest()


def format_encoder_input(sentence, position, char, *, mark_target=False, instruction=None):
    """Format a row for the encoder and return (text, target_char_position)."""
    if not (0 <= position < len(sentence)):
        raise ValueError(f"position {position} out of range for sentence of length {len(sentence)}")
    if sentence[position] != char:
        raise ValueError(f"expected {char!r} at position {position}, found {sentence[position]!r}")
    if mark_target:
        text = mark_sentence(sentence, position, char)
        target_pos = position + 1
    else:
        text = sentence
        target_pos = position
    if instruction:
        prefix = f"指令：{instruction}\n句子："
        text = prefix + text
        target_pos += len(prefix)
    return text, target_pos


def target_token_indices(offsets, target_pos, special_tokens_mask=None):
    """Return token indices whose character offset span covers target_pos."""
    indices = []
    for idx, (start, end) in enumerate(offsets):
        if special_tokens_mask is not None and special_tokens_mask[idx]:
            continue
        if start < end and start <= target_pos < end:
            indices.append(idx)
    if not indices:
        raise ValueError(f"No non-special token covers target position {target_pos}")
    return indices


def pool_hidden_states(
    last_hidden_state,
    attention_mask,
    pooling,
    *,
    offset_mapping=None,
    target_positions=None,
    special_tokens_mask=None,
):
    """Pool token hidden states into L2-normalized float32 vectors."""
    if pooling not in POOLING_MODES:
        raise ValueError(f"Unsupported pooling mode {pooling!r}; expected one of {POOLING_MODES}")
    hidden = last_hidden_state.float()
    mask = attention_mask.to(device=hidden.device)
    if pooling == "target":
        if offset_mapping is None or target_positions is None:
            raise ValueError("target pooling requires offset_mapping and target_positions")
        offsets = torch.as_tensor(offset_mapping, dtype=torch.long, device=hidden.device)
        targets = torch.as_tensor(target_positions, dtype=torch.long, device=hidden.device)
        if offsets.ndim != 3 or offsets.shape[:2] != hidden.shape[:2] or offsets.shape[2] != 2:
            raise ValueError(
                f"Expected offset_mapping of shape ({hidden.shape[0]}, {hidden.shape[1]}, 2), "
                f"got {tuple(offsets.shape)}"
            )
        if targets.ndim != 1 or targets.shape[0] != hidden.shape[0]:
            raise ValueError(
                f"Expected 1D target_positions of length {hidden.shape[0]}, got {tuple(targets.shape)}"
            )
        starts = offsets[:, :, 0]
        ends = offsets[:, :, 1]
        target_col = targets.unsqueeze(1)
        valid = mask.bool() & (starts < ends) & (starts <= target_col) & (target_col < ends)
        if special_tokens_mask is not None:
            special = torch.as_tensor(special_tokens_mask, dtype=torch.bool, device=hidden.device)
            valid = valid & (~special)
        counts = valid.sum(dim=1)
        if not bool((counts > 0).all()):
            missing = int((counts == 0).nonzero(as_tuple=False)[0].item())
            raise ValueError(f"No non-special token covers target position {int(targets[missing].item())}")
        weights = valid.float().unsqueeze(-1)
        pooled = (hidden * weights).sum(dim=1) / counts.float().unsqueeze(-1)
    elif pooling == "mean":
        valid = mask.bool()
        if special_tokens_mask is not None:
            special = special_tokens_mask.to(device=hidden.device).bool()
            content = valid & (~special)
            valid = torch.where(content.any(dim=1, keepdim=True), content, valid)
        weights = valid.float().unsqueeze(-1)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
    elif pooling == "cls":
        pooled = hidden[:, 0]
    else:  # pooling == "last"
        seq_len = mask.shape[1]
        positions = torch.arange(seq_len, device=hidden.device).unsqueeze(0)
        masked_positions = torch.where(mask.bool(), positions, torch.full_like(positions, -1))
        last_indices = masked_positions.max(dim=1).values.clamp(min=0)
        batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = hidden[batch_indices, last_indices]
    return F.normalize(pooled, p=2, dim=-1)


def _resolve_max_length(config, tokenizer, max_length):
    if max_length is not None:
        return max_length
    candidates = []
    model_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(model_max, int) and 0 < model_max <= 100_000:
        candidates.append(model_max)
    pos_max = getattr(config, "max_position_embeddings", None)
    if isinstance(pos_max, int) and 0 < pos_max <= 100_000:
        candidates.append(pos_max)
    return min(candidates) if candidates else 512


class FrozenEncoder:
    """Frozen HuggingFace encoder producing L2-normalized float32 sentence/target vectors."""

    def __init__(
        self,
        model_id=DEFAULT_RETRIEVER_MODEL,
        revision="main",
        pooling="target",
        *,
        mark_target=False,
        query_instruction=None,
        max_length=None,
    ):
        if pooling not in POOLING_MODES:
            raise ValueError(f"Unsupported pooling mode {pooling!r}; expected one of {POOLING_MODES}")
        self.model_id = model_id
        self.pooling = pooling
        self.mark_target = bool(mark_target)
        self.query_instruction = query_instruction
        config = AutoConfig.from_pretrained(model_id, revision=revision)
        self.revision = getattr(config, "_commit_hash", None) or revision
        self.hidden_size = getattr(config, "hidden_size", None)
        self.model = AutoModel.from_pretrained(
            model_id, revision=self.revision, dtype="auto"
        ).eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and torch.backends.mps.is_available():
            device = "mps"
        self.model.to(device)
        padding_side = "left" if pooling == "last" else "right"
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=self.revision, use_fast=True, padding_side=padding_side
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if pooling == "target" and not getattr(self.tokenizer, "is_fast", False):
            raise ValueError("Target-token pooling requires a fast tokenizer with offset mapping")
        self.max_length = _resolve_max_length(config, self.tokenizer, max_length)

    def _sync_device(self):
        if self.model.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.model.device.type == "mps":
            torch.mps.synchronize()

    @torch.inference_mode()
    def encode_rows(self, rows, batch_size=256, *, is_query=False):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not rows:
            dim = self.hidden_size or 0
            return np.empty((0, dim), dtype=np.float32), 0.0
        instruction = self.query_instruction if is_query else None
        chunks = []
        elapsed = 0.0
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            texts = []
            target_positions = []
            for row in batch:
                sentence, position, char = _unpack_row(row)
                text, target_pos = format_encoder_input(
                    sentence, position, char, mark_target=self.mark_target, instruction=instruction
                )
                texts.append(text)
                target_positions.append(target_pos)
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
                return_offsets_mapping=(self.pooling == "target"),
                return_special_tokens_mask=(self.pooling in ("target", "mean")),
            )
            offset_mapping = encoded.pop("offset_mapping", None)
            special_tokens_mask = encoded.pop("special_tokens_mask", None)
            model_inputs = {k: v.to(self.model.device) for k, v in encoded.items()}
            if offset_mapping is not None:
                offset_mapping = offset_mapping.to(self.model.device)
            if special_tokens_mask is not None:
                special_tokens_mask = special_tokens_mask.to(self.model.device)
            target_pos_tensor = (
                torch.tensor(target_positions, dtype=torch.long, device=self.model.device)
                if self.pooling == "target"
                else None
            )
            self._sync_device()
            t0 = time.perf_counter()
            outputs = self.model(**model_inputs)
            vectors = pool_hidden_states(
                outputs.last_hidden_state,
                model_inputs["attention_mask"],
                self.pooling,
                offset_mapping=offset_mapping,
                target_positions=target_pos_tensor,
                special_tokens_mask=special_tokens_mask,
            )
            self._sync_device()
            elapsed += time.perf_counter() - t0
            chunks.append(vectors.cpu().numpy().astype(np.float32, copy=False))
        return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32), elapsed

    def close(self):
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def save_vector_cache(path, vectors, metadata):
    """Save normalized float32 train vectors and JSON metadata into a single .npz file."""
    path = Path(path)
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D vector array, got shape {arr.shape}")
    if metadata.get("num_rows") is not None and arr.shape[0] != metadata["num_rows"]:
        raise ValueError(f"Vector count {arr.shape[0]} != metadata num_rows {metadata['num_rows']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
    with path.open("wb") as stream:
        np.savez(stream, vectors=arr, metadata=np.array(meta_json))


def load_vector_cache(path):
    """Load normalized float32 train vectors and metadata from a .npz cache file."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if "vectors" not in data or "metadata" not in data:
            raise ValueError(f"Invalid vector cache {path}: missing 'vectors' or 'metadata'")
        vectors = np.ascontiguousarray(data["vectors"], dtype=np.float32)
        metadata = json.loads(str(data["metadata"].item()))
    if vectors.ndim != 2:
        raise ValueError(f"Invalid vector cache {path}: expected 2D array, got shape {vectors.shape}")
    return vectors, metadata


def validate_vector_cache(
    vectors,
    metadata,
    train_index,
    *,
    model=None,
    revision=None,
    pooling=None,
    mark_target=None,
):
    """Verify a loaded vector cache matches the current training corpus and requested encoder config."""
    expected_rows = len(train_index.examples)
    if vectors.shape[0] != expected_rows:
        raise ValueError(f"Cache has {vectors.shape[0]} vectors, expected {expected_rows} train rows")
    expected_sha = corpus_fingerprint(train_index.examples)
    if metadata.get("corpus_sha256") != expected_sha:
        raise ValueError("Cache corpus_sha256 does not match the current CPP train split")
    if model is not None and metadata.get("model") != model:
        raise ValueError(f"Cache model {metadata.get('model')!r} != requested {model!r}")
    if revision is not None and revision != "main" and metadata.get("revision") != revision:
        raise ValueError(f"Cache revision {metadata.get('revision')!r} != requested {revision!r}")
    if pooling is not None and metadata.get("pooling") != pooling:
        raise ValueError(f"Cache pooling {metadata.get('pooling')!r} != requested {pooling!r}")
    if mark_target is not None and bool(metadata.get("mark_target")) != bool(mark_target):
        raise ValueError(
            f"Cache mark_target {bool(metadata.get('mark_target'))} != requested {bool(mark_target)}"
        )


def build_cache_metadata(train_index, vectors, *, model, revision, pooling, mark_target, encode_seconds):
    return dict(
        model=model,
        revision=revision,
        pooling=pooling,
        mark_target=bool(mark_target),
        num_rows=len(train_index.examples),
        dim=int(vectors.shape[1]),
        dtype="float32",
        corpus_sha256=corpus_fingerprint(train_index.examples),
        encode_seconds=encode_seconds,
    )


def load_or_build_train_vectors(
    train_index,
    *,
    cache_path=None,
    model=None,
    revision=None,
    pooling=None,
    mark_target=None,
    query_instruction=None,
    batch_size=256,
    encoder_cls=FrozenEncoder,
):
    """Load validated train vectors from cache or encode and optionally save them.

    Returns (encoder, train_vectors, cache_meta, cache_hit, encode_train_seconds).
    """
    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None and cache.exists():
        train_vectors, cache_meta = load_vector_cache(cache)
        validate_vector_cache(
            train_vectors,
            cache_meta,
            train_index,
            model=model,
            revision=revision,
            pooling=pooling,
            mark_target=mark_target,
        )
        eff_model = cache_meta["model"]
        eff_revision = cache_meta["revision"]
        eff_pooling = cache_meta["pooling"]
        eff_mark_target = bool(cache_meta.get("mark_target", False))
        cache_hit = True
        encode_train_seconds = 0.0
    else:
        eff_model = model or DEFAULT_RETRIEVER_MODEL
        eff_revision = revision or "main"
        eff_pooling = pooling or "target"
        eff_mark_target = bool(mark_target)
        cache_hit = False
        train_vectors = None
        cache_meta = None
        encode_train_seconds = 0.0

    encoder = encoder_cls(
        eff_model,
        eff_revision,
        eff_pooling,
        mark_target=eff_mark_target,
        query_instruction=query_instruction,
    )
    if not cache_hit:
        train_vectors, encode_train_seconds = encoder.encode_rows(
            train_index.examples, batch_size=batch_size, is_query=False
        )
        cache_meta = build_cache_metadata(
            train_index,
            train_vectors,
            model=eff_model,
            revision=encoder.revision,
            pooling=eff_pooling,
            mark_target=eff_mark_target,
            encode_seconds=encode_train_seconds,
        )
        if cache is not None:
            save_vector_cache(cache, train_vectors, cache_meta)
    return encoder, train_vectors, cache_meta, cache_hit, encode_train_seconds


def _l2_normalize_rows(vectors):
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D vector array, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0.0).any():
        raise ValueError("All train vectors must have finite positive L2 norm")
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


class SemanticRetriever:
    """Rank same-character training examples by cosine similarity to a query vector."""

    def __init__(self, train_index: TrainIndex, train_vectors: np.ndarray):
        normalized = _l2_normalize_rows(train_vectors)
        if normalized.shape[0] != len(train_index.examples):
            raise ValueError(
                f"train_vectors has {normalized.shape[0]} rows, expected {len(train_index.examples)}"
            )
        self.dim = normalized.shape[1]
        self._buckets = {}
        for char, examples in train_index.by_char.items():
            indices = [ex.line - 1 for ex in examples]
            self._buckets[char] = (
                tuple(examples),
                np.ascontiguousarray(normalized[indices], dtype=np.float32),
            )

    def rank_bucket(self, char, query_vector, query_sentence):
        """Return all eligible same-character train examples ranked by descending cosine similarity."""
        bucket = self._buckets.get(char)
        if bucket is None:
            return []
        examples, vectors = bucket
        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self.dim:
            raise ValueError(f"Expected 1D query vector of length {self.dim}, got shape {query.shape}")
        norm = float(np.linalg.norm(query))
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValueError("Query vector must have finite positive L2 norm")
        query = query / norm
        scores = vectors @ query
        eligible = [
            (ex, float(score))
            for ex, score in zip(examples, scores.tolist(), strict=True)
            if ex.sentence != query_sentence
        ]
        eligible.sort(key=lambda item: (-item[1], item[0].line))
        return [RetrievedExample(ex, score) for ex, score in eligible]

    def retrieve(self, char, query_vector, query_sentence, k=5):
        """Return the top-k eligible same-character train examples by cosine similarity."""
        if k < 1:
            raise ValueError("k must be positive")
        return self.rank_bucket(char, query_vector, query_sentence)[:k]


def _slice_records(records):
    slices = [
        ("overall", records),
        ("hard", [r for r in records if r["hard"]]),
        ("non_majority", [r for r in records if r.get("majority") is not None and r["gold"] != r["majority"]]),
    ]
    if any("text_disjoint" in r for r in records):
        slices.append(("text_disjoint", [r for r in records if r.get("text_disjoint")]))
    return slices


def hit_rate_by_slice(records, field):
    """Compute boolean hit counts and rates across overall/hard/non_majority/text_disjoint slices."""
    result = {}
    for name, rows in _slice_records(records):
        hits = sum(bool(r[field]) for r in rows)
        result[name] = dict(hits=hits, total=len(rows), rate=hits / len(rows) if rows else None)
    return result


def retrieval_metrics(records, ks=(1, 5, 20)):
    """Compute hit@k and MRR across evaluation slices from records with gold and example_readings."""
    result = {}
    for name, rows in _slice_records(records):
        total = len(rows)
        hit_at = {}
        for k in ks:
            hits = sum(r["gold"] in r["example_readings"][:k] for r in rows)
            hit_at[f"hit@{k}"] = dict(hits=hits, total=total, rate=hits / total if total else None)
        rr_sum = 0.0
        for r in rows:
            try:
                rank = r["example_readings"].index(r["gold"]) + 1
                rr_sum += 1.0 / rank
            except ValueError:
                pass
        result[name] = dict(total=total, mrr=rr_sum / total if total else None, **hit_at)
    return result
