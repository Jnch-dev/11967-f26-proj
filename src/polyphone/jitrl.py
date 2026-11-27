"""One-step Just-In-Time Reinforcement Learning (JitRL) over complete candidate readings."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import time
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

from polyphone.candidates import argmax_reading, candidates_for_char, softmax_scores
from polyphone.cedict import load_cedict
from polyphone.cpp_data import hard_characters, load, reading_counts
from polyphone.examples import TrainIndex, eligible_examples
from polyphone.retrieval import (
    FrozenEncoder,
    SemanticRetriever,
    load_or_build_train_vectors,
)
from polyphone.scoring import candidate_coverage, error_audit, scores

PoolingLiteral = Literal["target", "mean", "cls", "last"]
SplitLiteral = Literal["pilot", "pilot_val", "dev", "test"]
SliceLiteral = Literal["overall", "hard", "non_majority", "text_disjoint"]


@dataclass(frozen=True)
class BucketEntry:
    """All eligible same-character training rows for one query (raw-text overlaps excluded)."""

    train_lines: tuple[int, ...]
    labels: tuple[str, ...]
    similarities: np.ndarray | None

    @property
    def size(self) -> int:
        return len(self.labels)


class JitRLConfigFile(BaseModel):
    """Validated JSON configuration for a single one-step JitRL or control run."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    out_dir: Path
    split: SplitLiteral = "pilot"
    pilot_dir: Path = Path("data")
    train_dir: Path = Path("external/g2pM/data")
    limit: PositiveInt | None = None
    cedict: Path = Path("data/cedict.txt.gz")
    candidate_scores: Path | None = None
    retriever_cache: Path | None = None
    retriever_model: str | None = None
    retriever_revision: str | None = None
    retriever_pooling: PoolingLiteral | None = None
    retriever_mark_target: bool | None = None
    retriever_query_instruction: str | None = None
    retriever_batch_size: PositiveInt = 256
    mode: Literal["jitrl", "memory_only"] = "jitrl"
    weighting: Literal["similarity", "uniform"] = "similarity"
    temperature: PositiveFloat | None = None
    beta: float | None = Field(default=None, ge=0.0)
    log_top_neighbors: int = Field(default=5, ge=0)

    @model_validator(mode="after")
    def _validate_combinations(self):
        if self.mode == "jitrl":
            if self.candidate_scores is None:
                raise ValueError("mode='jitrl' requires candidate_scores")
            if self.beta is None:
                raise ValueError("mode='jitrl' requires beta (>= 0)")
        else:
            if self.beta is not None:
                raise ValueError("mode='memory_only' must omit beta (set to null)")

        retriever_fields = (
            self.retriever_cache,
            self.retriever_model,
            self.retriever_revision,
            self.retriever_pooling,
            self.retriever_mark_target,
            self.retriever_query_instruction,
        )
        if self.weighting == "similarity":
            if self.temperature is None:
                raise ValueError("weighting='similarity' requires temperature (> 0)")
        else:
            if self.temperature is not None:
                raise ValueError("weighting='uniform' must omit temperature (set to null)")
            if any(value is not None for value in retriever_fields):
                raise ValueError("weighting='uniform' does not use retriever_* fields")
        return self


class JitRLSweepConfigFile(BaseModel):
    """Validated JSON configuration for sweeping one-step JitRL hyperparameters and controls."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    out_dir: Path
    split: SplitLiteral = "pilot"
    pilot_dir: Path = Path("data")
    train_dir: Path = Path("external/g2pM/data")
    limit: PositiveInt | None = None
    cedict: Path = Path("data/cedict.txt.gz")
    candidate_scores: Path
    retriever_cache: Path | None = None
    retriever_model: str | None = None
    retriever_revision: str | None = None
    retriever_pooling: PoolingLiteral | None = None
    retriever_mark_target: bool | None = None
    retriever_query_instruction: str | None = None
    retriever_batch_size: PositiveInt = 256
    temperatures: list[PositiveFloat] = Field(min_length=1)
    betas: list[Annotated[float, Field(ge=0.0)]] = Field(min_length=1)
    include_uniform_control: bool = True
    include_memory_only_control: bool = True
    include_beta_zero_control: bool = True
    select_metric: SliceLiteral = "overall"
    save_best_predictions: bool = True
    log_top_neighbors: int = Field(default=5, ge=0)

    @model_validator(mode="after")
    def _validate_grids(self):
        if len(set(self.temperatures)) != len(self.temperatures):
            raise ValueError("temperatures must not contain duplicates")
        if len(set(self.betas)) != len(self.betas):
            raise ValueError("betas must not contain duplicates")
        return self


def _count_stats(values):
    if not values:
        return dict(min=None, mean=None, median=None, max=None, total=0)
    return dict(
        min=min(values),
        mean=statistics.mean(values),
        median=statistics.median(values),
        max=max(values),
        total=sum(values),
    )


def build_query_buckets(rows, train_index: TrainIndex, *, retriever=None, query_vectors=None):
    """Build full eligible same-character memory buckets for all query rows.

    Identical raw sentences are always excluded. When retriever and query_vectors
    are provided, entries are ordered by descending cosine similarity with
    ascending train line tie-break; otherwise similarities is None.
    """
    if retriever is not None:
        if query_vectors is None or len(query_vectors) != len(rows):
            raise ValueError("query_vectors must match the number of query rows")
        buckets = []
        for (sentence, _, char, _), qvec in zip(rows, query_vectors, strict=True):
            ranked = retriever.rank_bucket(char, qvec, sentence)
            buckets.append(
                BucketEntry(
                    train_lines=tuple(item.example.line for item in ranked),
                    labels=tuple(item.example.label for item in ranked),
                    similarities=np.array([item.score for item in ranked], dtype=np.float64),
                )
            )
        return buckets

    buckets = []
    for sentence, _, char, _ in rows:
        eligible = eligible_examples(train_index.by_char.get(char, ()), sentence)
        buckets.append(
            BucketEntry(
                train_lines=tuple(ex.line for ex in eligible),
                labels=tuple(ex.label for ex in eligible),
                similarities=None,
            )
        )
    return buckets


def normalized_bucket_weights(bucket: BucketEntry, *, weighting: str, temperature: float | None = None) -> np.ndarray:
    """Compute nonnegative weights normalized to sum to 1 across all eligible rows in bucket."""
    if bucket.size == 0:
        return np.empty(0, dtype=np.float64)
    if weighting == "uniform":
        return np.full(bucket.size, 1.0 / bucket.size, dtype=np.float64)
    if weighting == "similarity":
        if temperature is None or not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("similarity weighting requires a finite positive temperature")
        if bucket.similarities is None:
            raise ValueError("similarity weighting requires bucket similarities")
        scaled = bucket.similarities / float(temperature)
        shifted = scaled - float(np.max(scaled))
        weights = np.exp(shifted)
        return weights / float(np.sum(weights))
    raise ValueError(f"Unsupported weighting mode {weighting!r}")


def estimate_q_values(candidates, bucket: BucketEntry, *, weighting: str, temperature: float | None = None):
    """Estimate Q_hat(a) = sum_i w_i * 1[y_i = a] / sum_i w_i over the full eligible bucket."""
    ordered = sorted(candidates)
    weights = normalized_bucket_weights(bucket, weighting=weighting, temperature=temperature)
    q_values = {reading: 0.0 for reading in ordered}
    for label, weight in zip(bucket.labels, weights.tolist(), strict=True):
        if label in q_values:
            q_values[label] += weight
    return q_values, weights


def adjust_candidate_scores(option_logits, q_values, *, mode: str, beta: float | None = None, bucket_size: int = 0):
    """Apply one-step JitRL adjustment p(a) = softmax(z_a + beta * Q_hat_a) or memory-vote-alone."""
    candidates = sorted(q_values)
    if mode == "memory_only":
        if not candidates or bucket_size == 0:
            return None, None, {reading: 0.0 for reading in candidates}
        prediction = argmax_reading(q_values)
        return prediction, None, {reading: float(q_values[reading]) for reading in candidates}

    if mode == "jitrl":
        if option_logits is None:
            raise ValueError("mode='jitrl' requires option_logits")
        if beta is None or not math.isfinite(beta) or beta < 0.0:
            raise ValueError("mode='jitrl' requires finite beta >= 0")
        if set(option_logits) != set(candidates):
            raise ValueError(
                f"option_logits keys {sorted(option_logits)} != candidates {candidates}"
            )
        adjusted = {
            reading: float(option_logits[reading]) + float(beta) * float(q_values[reading])
            for reading in candidates
        }
        return argmax_reading(adjusted), adjusted, softmax_scores(adjusted)

    raise ValueError(f"Unsupported mode {mode!r}")


def _resolve_predictions_path(path: Path) -> Path:
    if path.is_dir():
        return path / "predictions.jsonl"
    return path


def load_candidate_scores(path: Path, rows, expected_candidates):
    """Load and validate Stage 1 candidate-scored predictions.jsonl and optional sibling summary.json."""
    pred_path = _resolve_predictions_path(path)
    if not pred_path.is_file():
        raise FileNotFoundError(f"Candidate score file not found: {pred_path}")

    lines = pred_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < len(rows):
        raise ValueError(
            f"Candidate scores file {pred_path} has {len(lines)} rows, fewer than split size {len(rows)}"
        )
    if len(lines) > len(rows):
        raise ValueError(
            f"Candidate scores file {pred_path} has {len(lines)} rows, expected {len(rows)} "
            "(pass matching split/limit)"
        )

    loaded = []
    for idx, (line, row, expected_cands) in enumerate(zip(lines, rows, expected_candidates, strict=True)):
        rec = json.loads(line)
        sentence, position, char, gold = row
        if (
            rec.get("index") != idx
            or rec.get("sentence") != sentence
            or rec.get("position") != position
            or rec.get("char") != char
            or rec.get("gold") != gold
        ):
            raise ValueError(
                f"Row {idx} in {pred_path} does not match split row "
                f"(expected char={char!r} pos={position} gold={gold!r})"
            )
        opt_logits = rec.get("option_logits")
        if not isinstance(opt_logits, dict) or not opt_logits:
            raise ValueError(f"Row {idx} in {pred_path} is missing non-empty option_logits")
        if sorted(opt_logits) != expected_cands:
            raise ValueError(
                f"Row {idx} option_logits keys {sorted(opt_logits)} != expected candidates {expected_cands}"
            )
        clean_logits = {}
        for reading in expected_cands:
            val = float(opt_logits[reading])
            if not math.isfinite(val):
                raise ValueError(f"Row {idx} has non-finite logit for {reading!r}")
            clean_logits[reading] = val
        loaded.append(
            dict(
                option_logits=clean_logits,
                prompt_tokens=rec.get("prompt_tokens"),
            )
        )

    base_summary = None
    summary_path = pred_path.with_name("summary.json")
    if summary_path.is_file():
        base_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return loaded, base_summary, pred_path


def _top_neighbor_entries(bucket: BucketEntry, weights: np.ndarray, k: int):
    if k <= 0 or bucket.size == 0:
        return []
    if bucket.similarities is not None:
        # Bucket is already ordered by descending similarity (hence descending weight for tau > 0).
        indices = range(min(k, bucket.size))
    else:
        indices = range(min(k, bucket.size))
    entries = []
    for idx in indices:
        entries.append(
            dict(
                train_line=bucket.train_lines[idx],
                label=bucket.labels[idx],
                similarity=None if bucket.similarities is None else float(bucket.similarities[idx]),
                weight=float(weights[idx]),
            )
        )
    return entries


def _evaluate_setting(
    rows,
    candidates_list,
    buckets,
    q_values_list,
    weights_list,
    *,
    hard,
    majority,
    train_sentences,
    dictionary,
    base_records,
    mode: str,
    beta: float | None,
    log_top_neighbors: int,
    build_full_records: bool,
):
    t0 = time.perf_counter()
    records = []
    for idx, (row, cands, bucket, q_vals, weights) in enumerate(
        zip(rows, candidates_list, buckets, q_values_list, weights_list, strict=True)
    ):
        sentence, position, char, gold = row
        base = base_records[idx] if base_records is not None else None
        opt_logits = base["option_logits"] if base is not None else None
        pred, adjusted, probs = adjust_candidate_scores(
            opt_logits, q_vals, mode=mode, beta=beta, bucket_size=bucket.size
        )
        if build_full_records:
            record = dict(
                index=idx,
                sentence=sentence,
                position=position,
                char=char,
                gold=gold,
                hard=char in hard,
                text_disjoint=sentence not in train_sentences,
                majority=majority.get(char),
                candidates=cands,
                gold_in_candidates=gold in cands,
                dictionary_readings=sorted(dictionary.get(char, {})),
                prediction=pred,
                strict_prediction=pred,
                option_logits=opt_logits,
                q_values=q_vals,
                adjusted_logits=adjusted,
                probabilities=probs,
                bucket_size=bucket.size,
                top_neighbors=_top_neighbor_entries(bucket, weights, log_top_neighbors),
            )
            if base is not None and base.get("prompt_tokens") is not None:
                record["prompt_tokens"] = base["prompt_tokens"]
        else:
            record = dict(
                gold=gold,
                hard=char in hard,
                text_disjoint=sentence not in train_sentences,
                majority=majority.get(char),
                prediction=pred,
            )
        records.append(record)
    elapsed = time.perf_counter() - t0
    return records, elapsed


def _prepare_shared_inputs(
    *,
    split: str,
    pilot_dir: Path,
    train_dir: Path,
    limit: int | None,
    cedict_path: Path,
    candidate_scores_path: Path | None,
    need_similarity: bool,
    retriever_cache: Path | None,
    retriever_model: str | None,
    retriever_revision: str | None,
    retriever_pooling: str | None,
    retriever_mark_target: bool | None,
    retriever_query_instruction: str | None,
    retriever_batch_size: int,
    encoder_cls=FrozenEncoder,
):
    dictionary = load_cedict(cedict_path)
    if not dictionary:
        raise ValueError("CC-CEDICT contains no single-character readings")

    train_rows = load(train_dir, "train")
    train_index = TrainIndex.from_rows(train_rows)
    counts = reading_counts(train_rows)
    hard = hard_characters(counts)
    majority = {ch: c.most_common(1)[0][0] for ch, c in counts.items()}

    data_dir = pilot_dir if split in ("pilot", "pilot_val") else train_dir
    rows = load(data_dir, split)[:limit]
    candidates_list = [candidates_for_char(char, dictionary, counts) for _, _, char, _ in rows]

    base_records = None
    base_summary = None
    resolved_scores_path = None
    if candidate_scores_path is not None:
        base_records, base_summary, resolved_scores_path = load_candidate_scores(
            candidate_scores_path, rows, candidates_list
        )

    retrieval_info = None
    if need_similarity:
        encoder, train_vectors, cache_meta, cache_hit, encode_train_seconds = load_or_build_train_vectors(
            train_index,
            cache_path=retriever_cache,
            model=retriever_model,
            revision=retriever_revision,
            pooling=retriever_pooling,
            mark_target=retriever_mark_target,
            query_instruction=retriever_query_instruction,
            batch_size=retriever_batch_size,
            encoder_cls=encoder_cls,
        )
        try:
            query_vectors, encode_query_seconds = encoder.encode_rows(
                rows, batch_size=retriever_batch_size, is_query=True
            )
        finally:
            encoder.close()
        retriever = SemanticRetriever(train_index, train_vectors)
        t0 = time.perf_counter()
        buckets = build_query_buckets(rows, train_index, retriever=retriever, query_vectors=query_vectors)
        bucket_rank_seconds = time.perf_counter() - t0
        retrieval_info = dict(
            model=cache_meta["model"],
            revision=cache_meta["revision"],
            pooling=cache_meta["pooling"],
            mark_target=cache_meta["mark_target"],
            query_instruction=retriever_query_instruction,
            cache=str(retriever_cache) if retriever_cache else None,
            cache_hit=cache_hit,
            encode_train_seconds=encode_train_seconds,
            encode_query_seconds=encode_query_seconds,
            bucket_rank_seconds=bucket_rank_seconds,
        )
    else:
        t0 = time.perf_counter()
        buckets = build_query_buckets(rows, train_index)
        bucket_rank_seconds = time.perf_counter() - t0
        retrieval_info = dict(bucket_rank_seconds=bucket_rank_seconds)

    base_run = None
    if resolved_scores_path is not None:
        base_run = dict(candidate_scores=str(resolved_scores_path))
        if base_summary is not None:
            for key in (
                "model",
                "revision",
                "adapter",
                "dictionary",
                "dict_in_prompt",
                "candidate_include_eos",
                "prompt_tokens",
                "inference_seconds",
                "seconds_per_query",
            ):
                if key in base_summary:
                    base_run[key] = base_summary[key]

    return dict(
        dictionary=dictionary,
        train_index=train_index,
        hard=hard,
        majority=majority,
        rows=rows,
        candidates_list=candidates_list,
        base_records=base_records,
        base_run=base_run,
        buckets=buckets,
        retrieval_info=retrieval_info,
    )


def _compute_bucket_q_cache(candidates_list, buckets, *, weighting: str, temperature: float | None):
    t0 = time.perf_counter()
    q_values_list = []
    weights_list = []
    for cands, bucket in zip(candidates_list, buckets, strict=True):
        q_vals, weights = estimate_q_values(
            cands, bucket, weighting=weighting, temperature=temperature
        )
        q_values_list.append(q_vals)
        weights_list.append(weights)
    return q_values_list, weights_list, time.perf_counter() - t0


def _write_single_run_outputs(
    out_dir: Path,
    *,
    config_payload: dict,
    records: list[dict],
    split: str,
    mode: str,
    weighting: str,
    temperature: float | None,
    beta: float | None,
    base_run: dict | None,
    retrieval_info: dict | None,
    q_seconds: float,
    adjust_seconds: float,
    buckets: list[BucketEntry],
):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    bucket_sizes = [b.size for b in buckets]
    base_seconds = base_run.get("inference_seconds", 0.0) if (base_run and mode == "jitrl") else 0.0
    encode_query_seconds = retrieval_info.get("encode_query_seconds", 0.0) if retrieval_info else 0.0
    bucket_rank_seconds = retrieval_info.get("bucket_rank_seconds", 0.0) if retrieval_info else 0.0
    jitrl_seconds = q_seconds + adjust_seconds
    total_seconds = base_seconds + encode_query_seconds + bucket_rank_seconds + jitrl_seconds

    summary = dict(
        split=split,
        mode=mode,
        weighting=weighting,
        temperature=temperature,
        beta=beta,
        candidate_inventory="cedict_union_train",
        model_scores=scores(records, "prediction"),
        strict_scores=scores(records, "strict_prediction"),
        majority_scores=scores(records, "majority"),
        error_audit=error_audit(records, "prediction"),
        candidate_coverage=candidate_coverage(records),
        bucket_sizes={**_count_stats(bucket_sizes), "zero": sum(s == 0 for s in bucket_sizes)},
        base_run=base_run,
        retrieval=retrieval_info,
        q_estimate_seconds=q_seconds,
        adjust_seconds=adjust_seconds,
        jitrl_seconds=jitrl_seconds,
        total_inference_seconds=total_seconds,
        seconds_per_query=total_seconds / len(records) if records else None,
    )
    prompt_tokens = [r["prompt_tokens"] for r in records if r.get("prompt_tokens") is not None]
    if prompt_tokens:
        summary["prompt_tokens"] = _count_stats(prompt_tokens)
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (out_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    return summary


def run_jitrl(config: JitRLConfigFile, *, encoder_cls=FrozenEncoder):
    """Execute one single-configuration JitRL or control evaluation and save artifacts."""
    shared = _prepare_shared_inputs(
        split=config.split,
        pilot_dir=config.pilot_dir,
        train_dir=config.train_dir,
        limit=config.limit,
        cedict_path=config.cedict,
        candidate_scores_path=config.candidate_scores,
        need_similarity=(config.weighting == "similarity"),
        retriever_cache=config.retriever_cache,
        retriever_model=config.retriever_model,
        retriever_revision=config.retriever_revision,
        retriever_pooling=config.retriever_pooling,
        retriever_mark_target=config.retriever_mark_target,
        retriever_query_instruction=config.retriever_query_instruction,
        retriever_batch_size=config.retriever_batch_size,
        encoder_cls=encoder_cls,
    )
    q_values_list, weights_list, q_seconds = _compute_bucket_q_cache(
        shared["candidates_list"],
        shared["buckets"],
        weighting=config.weighting,
        temperature=config.temperature,
    )
    records, adjust_seconds = _evaluate_setting(
        shared["rows"],
        shared["candidates_list"],
        shared["buckets"],
        q_values_list,
        weights_list,
        hard=shared["hard"],
        majority=shared["majority"],
        train_sentences=shared["train_index"].sentences,
        dictionary=shared["dictionary"],
        base_records=shared["base_records"],
        mode=config.mode,
        beta=config.beta,
        log_top_neighbors=config.log_top_neighbors,
        build_full_records=True,
    )
    return _write_single_run_outputs(
        config.out_dir,
        config_payload=config.model_dump(mode="json"),
        records=records,
        split=config.split,
        mode=config.mode,
        weighting=config.weighting,
        temperature=config.temperature,
        beta=config.beta,
        base_run=shared["base_run"],
        retrieval_info=shared["retrieval_info"],
        q_seconds=q_seconds,
        adjust_seconds=adjust_seconds,
        buckets=shared["buckets"],
    )


def _metric_key(entry, select_metric: str):
    slice_scores = entry["scores"]
    primary = slice_scores[select_metric]["accuracy"]
    overall = slice_scores["overall"]["accuracy"]
    non_maj = slice_scores["non_majority"]["accuracy"]
    return (
        -1.0 if primary is None else primary,
        -1.0 if overall is None else overall,
        -1.0 if non_maj is None else non_maj,
    )


def format_sweep_table(sweep_summary: dict) -> str:
    """Format a compact Markdown table summarizing best-per-arm sweep results."""
    lines = [
        "| Arm | Weighting | tau | beta | Overall | Hard | Non-majority | Text-disjoint |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    arm_order = (
        "beta_zero",
        "memory_only_uniform",
        "memory_only_similarity",
        "jitrl_uniform",
        "jitrl_similarity",
    )
    best_by_arm = sweep_summary["best_by_arm"]

    def _fmt_acc(slice_dict):
        acc = slice_dict["accuracy"]
        return "—" if acc is None else f"{100.0 * acc:.2f}%"

    for arm in arm_order:
        if arm not in best_by_arm:
            continue
        entry = best_by_arm[arm]
        tau_str = "—" if entry["temperature"] is None else f"{entry['temperature']:g}"
        beta_str = "—" if entry["beta"] is None else f"{entry['beta']:g}"
        sc = entry["scores"]
        lines.append(
            f"| {arm} | {entry['weighting']} | {tau_str} | {beta_str} | "
            f"{_fmt_acc(sc['overall'])} | {_fmt_acc(sc['hard'])} | "
            f"{_fmt_acc(sc['non_majority'])} | {_fmt_acc(sc['text_disjoint'])} |"
        )
    return "\n".join(lines)


def run_jitrl_sweep(config: JitRLSweepConfigFile, *, encoder_cls=FrozenEncoder):
    """Run a hyperparameter sweep and all Core controls, writing sweep_summary.json and optional best run."""
    shared = _prepare_shared_inputs(
        split=config.split,
        pilot_dir=config.pilot_dir,
        train_dir=config.train_dir,
        limit=config.limit,
        cedict_path=config.cedict,
        candidate_scores_path=config.candidate_scores,
        need_similarity=True,
        retriever_cache=config.retriever_cache,
        retriever_model=config.retriever_model,
        retriever_revision=config.retriever_revision,
        retriever_pooling=config.retriever_pooling,
        retriever_mark_target=config.retriever_mark_target,
        retriever_query_instruction=config.retriever_query_instruction,
        retriever_batch_size=config.retriever_batch_size,
        encoder_cls=encoder_cls,
    )

    sweep_t0 = time.perf_counter()
    results = []

    def _record_entry(arm, mode, weighting, temperature, beta, q_vals_list, w_list):
        recs, elapsed = _evaluate_setting(
            shared["rows"],
            shared["candidates_list"],
            shared["buckets"],
            q_vals_list,
            w_list,
            hard=shared["hard"],
            majority=shared["majority"],
            train_sentences=shared["train_index"].sentences,
            dictionary=shared["dictionary"],
            base_records=shared["base_records"],
            mode=mode,
            beta=beta,
            log_top_neighbors=0,
            build_full_records=False,
        )
        entry = dict(
            arm=arm,
            mode=mode,
            weighting=weighting,
            temperature=temperature,
            beta=beta,
            scores=scores(recs, "prediction"),
            error_audit=error_audit(recs, "prediction"),
            eval_seconds=elapsed,
        )
        results.append(entry)
        return entry

    # Precompute uniform Q_hat once if needed for beta=0, uniform JitRL, or uniform memory-only.
    uniform_q, uniform_w, uniform_q_seconds = _compute_bucket_q_cache(
        shared["candidates_list"], shared["buckets"], weighting="uniform", temperature=None
    )

    if config.include_beta_zero_control:
        _record_entry("beta_zero", "jitrl", "uniform", None, 0.0, uniform_q, uniform_w)

    if config.include_memory_only_control:
        _record_entry("memory_only_uniform", "memory_only", "uniform", None, None, uniform_q, uniform_w)

    if config.include_uniform_control:
        for beta in config.betas:
            _record_entry("jitrl_uniform", "jitrl", "uniform", None, float(beta), uniform_q, uniform_w)

    # Precompute Q_hat once per temperature and reuse across memory_only + all betas.
    sim_q_cache = {}
    for tau in config.temperatures:
        q_list, w_list, q_sec = _compute_bucket_q_cache(
            shared["candidates_list"], shared["buckets"], weighting="similarity", temperature=float(tau)
        )
        sim_q_cache[float(tau)] = (q_list, w_list, q_sec)
        if config.include_memory_only_control:
            _record_entry("memory_only_similarity", "memory_only", "similarity", float(tau), None, q_list, w_list)
        for beta in config.betas:
            _record_entry("jitrl_similarity", "jitrl", "similarity", float(tau), float(beta), q_list, w_list)

    sweep_seconds = time.perf_counter() - sweep_t0

    best_by_arm = {}
    for entry in results:
        arm = entry["arm"]
        if arm not in best_by_arm or _metric_key(entry, config.select_metric) > _metric_key(
            best_by_arm[arm], config.select_metric
        ):
            best_by_arm[arm] = entry

    bucket_sizes = [b.size for b in shared["buckets"]]
    coverage_records = [
        dict(gold=row[3], candidates=cands, hard=row[2] in shared["hard"],
             majority=shared["majority"].get(row[2]),
             text_disjoint=row[0] not in shared["train_index"].sentences)
        for row, cands in zip(shared["rows"], shared["candidates_list"], strict=True)
    ]

    config.out_dir.mkdir(parents=True, exist_ok=True)
    (config.out_dir / "run_config.json").write_text(
        json.dumps(config.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    best_jitrl = best_by_arm["jitrl_similarity"]
    best_config_path = None
    best_run_summary = None
    if config.save_best_predictions:
        best_tau = float(best_jitrl["temperature"])
        best_beta = float(best_jitrl["beta"])
        q_list, w_list, q_sec = sim_q_cache[best_tau]
        best_records, adjust_sec = _evaluate_setting(
            shared["rows"],
            shared["candidates_list"],
            shared["buckets"],
            q_list,
            w_list,
            hard=shared["hard"],
            majority=shared["majority"],
            train_sentences=shared["train_index"].sentences,
            dictionary=shared["dictionary"],
            base_records=shared["base_records"],
            mode="jitrl",
            beta=best_beta,
            log_top_neighbors=config.log_top_neighbors,
            build_full_records=True,
        )
        best_cfg = JitRLConfigFile(
            out_dir=config.out_dir / "best",
            split=config.split,
            pilot_dir=config.pilot_dir,
            train_dir=config.train_dir,
            limit=config.limit,
            cedict=config.cedict,
            candidate_scores=config.candidate_scores,
            retriever_cache=config.retriever_cache,
            retriever_model=config.retriever_model,
            retriever_revision=config.retriever_revision,
            retriever_pooling=config.retriever_pooling,
            retriever_mark_target=config.retriever_mark_target,
            retriever_query_instruction=config.retriever_query_instruction,
            retriever_batch_size=config.retriever_batch_size,
            mode="jitrl",
            weighting="similarity",
            temperature=best_tau,
            beta=best_beta,
            log_top_neighbors=config.log_top_neighbors,
        )
        best_run_summary = _write_single_run_outputs(
            config.out_dir / "best",
            config_payload=best_cfg.model_dump(mode="json"),
            records=best_records,
            split=config.split,
            mode="jitrl",
            weighting="similarity",
            temperature=best_tau,
            beta=best_beta,
            base_run=shared["base_run"],
            retrieval_info=shared["retrieval_info"],
            q_seconds=q_sec,
            adjust_seconds=adjust_sec,
            buckets=shared["buckets"],
        )
        best_config_path = str(config.out_dir / "best" / "run_config.json")

    sweep_summary = dict(
        split=config.split,
        num_queries=len(shared["rows"]),
        select_metric=config.select_metric,
        candidate_inventory="cedict_union_train",
        candidate_coverage=candidate_coverage(coverage_records),
        majority_scores=scores(coverage_records, "majority"),
        bucket_sizes={**_count_stats(bucket_sizes), "zero": sum(s == 0 for s in bucket_sizes)},
        base_run=shared["base_run"],
        retrieval=shared["retrieval_info"],
        timing=dict(
            base_inference_seconds=shared["base_run"].get("inference_seconds") if shared["base_run"] else None,
            encode_query_seconds=shared["retrieval_info"].get("encode_query_seconds"),
            bucket_rank_seconds=shared["retrieval_info"].get("bucket_rank_seconds"),
            uniform_q_seconds=uniform_q_seconds,
            sweep_seconds=sweep_seconds,
        ),
        best_by_arm=best_by_arm,
        best_config_path=best_config_path,
        best_summary_path=str(config.out_dir / "best" / "summary.json") if best_run_summary else None,
        results=results,
    )
    (config.out_dir / "sweep_summary.json").write_text(
        json.dumps(sweep_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return sweep_summary
