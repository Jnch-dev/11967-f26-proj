"""Input preparation, Stage-1 token-score loading, and output artifact serialization."""
import json
from pathlib import Path
import time
from typing import Sequence

from transformers import AutoTokenizer

from polyphone.candidates import candidates_for_char
from polyphone.cedict import load_cedict
from polyphone.cpp_data import hard_characters, load, reading_counts
from polyphone.examples import TrainIndex
from polyphone.jitrl import BucketEntry, _count_stats, _resolve_predictions_path, build_query_buckets
from polyphone.retrieval import FrozenEncoder, SemanticRetriever, load_or_build_train_vectors
from polyphone.scoring import candidate_coverage, error_audit, scores
from polyphone.token_jitrl.trie import CandidateTrie, extract_edge_vocab_logprobs


def load_token_candidate_scores(path: Path, rows, expected_candidates):
    """Load and validate Stage-1 predictions.jsonl containing per-token candidate IDs & log-probs."""
    pred_path = _resolve_predictions_path(path)
    if not pred_path.is_file():
        raise FileNotFoundError(f"Token candidate score file not found: {pred_path}")

    lines = pred_path.read_text(encoding="utf-8").splitlines()
    if len(lines) != len(rows):
        raise ValueError(
            f"Token candidate scores file {pred_path} has {len(lines)} rows, expected {len(rows)}"
        )

    loaded = []
    tries = []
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
        tok_ids = rec.get("option_token_ids")
        tok_logps = rec.get("option_token_logprobs")
        if not isinstance(tok_ids, dict) or not isinstance(tok_logps, dict) or not tok_ids:
            raise ValueError(
                f"Row {idx} in {pred_path} is missing option_token_ids/option_token_logprobs "
                "(re-run Stage 1 with current run_eval.py --candidate-scoring, or pass model=... for online decoding)"
            )
        if sorted(tok_ids) != expected_cands or sorted(tok_logps) != expected_cands:
            raise ValueError(
                f"Row {idx} option_token_ids keys {sorted(tok_ids)} != expected candidates {expected_cands}"
            )
        trie = CandidateTrie.from_token_sequences(tok_ids)
        edge_logprobs = extract_edge_vocab_logprobs(trie, tok_ids, tok_logps)
        tries.append(trie)
        loaded.append(
            dict(
                edge_vocab_logprobs=edge_logprobs,
                option_logits=rec.get("option_logits"),
                prompt_tokens=rec.get("prompt_tokens"),
            )
        )

    base_summary = None
    summary_path = pred_path.with_name("summary.json")
    if summary_path.is_file():
        base_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return loaded, tries, base_summary, pred_path


def prepare_token_shared_inputs(
    *,
    split: str,
    pilot_dir: Path,
    train_dir: Path,
    limit: int | None,
    cedict_path: Path,
    candidate_source: str = "cedict_union_train",
    token_scores_path: Path | None,
    tokenizer_path: str | None,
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
    """Load split rows, CC-CEDICT, train buckets, optional retrieval vectors, and optional Stage-1 scores."""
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
    if candidate_source == "cedict_union_train":
        candidates_list = [candidates_for_char(char, dictionary, counts) for _, _, char, _ in rows]
    elif candidate_source == "train_only":
        candidates_list = [candidates_for_char(char, None, counts) for _, _, char, _ in rows]
    else:
        raise ValueError(f"Unsupported candidate_source {candidate_source!r}")

    base_records = None
    tries = None
    base_run = None
    if token_scores_path is not None:
        base_records, tries, base_summary, resolved_path = load_token_candidate_scores(
            token_scores_path, rows, candidates_list
        )
        base_run = dict(execution="offline_token_scores", token_scores=str(resolved_path))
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
    elif tokenizer_path is not None:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        trie_by_char = {
            char: (CandidateTrie.from_tokenizer(cands, tokenizer) if cands else None)
            for char, cands in {r[2]: c for r, c in zip(rows, candidates_list, strict=True)}.items()
        }
        tries = [trie_by_char[char] for _, _, char, _ in rows]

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

    return dict(
        dictionary=dictionary,
        train_index=train_index,
        hard=hard,
        majority=majority,
        rows=rows,
        candidates_list=candidates_list,
        tries=tries,
        base_records=base_records,
        base_run=base_run,
        buckets=buckets,
        retrieval_info=retrieval_info,
    )


def write_token_run_outputs(
    out_dir: Path,
    *,
    config_payload: dict,
    records: list[dict],
    split: str,
    mode: str,
    constrain_to_trie: bool = True,
    candidate_source: str = "cedict_union_train",
    max_new_tokens: int | None = None,
    weighting: str,
    temperature: float | None,
    beta: float | None,
    q_backup: str,
    epsilon: float,
    beam_size: int,
    base_run: dict | None,
    retrieval_info: dict | None,
    q_seconds: float,
    adjust_seconds: float,
    buckets: Sequence[BucketEntry],
):
    """Write run_config.json, predictions.jsonl, and summary.json for a token-level JitRL run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    bucket_sizes = [b.size for b in buckets]
    base_seconds = (
        base_run.get("inference_seconds", 0.0)
        if (base_run and mode in ("jitrl", "tone_only"))
        else 0.0
    )
    encode_query_seconds = retrieval_info.get("encode_query_seconds", 0.0) if retrieval_info else 0.0
    bucket_rank_seconds = retrieval_info.get("bucket_rank_seconds", 0.0) if retrieval_info else 0.0
    jitrl_seconds = q_seconds + adjust_seconds
    total_seconds = base_seconds + encode_query_seconds + bucket_rank_seconds + jitrl_seconds

    summary = dict(
        split=split,
        method="token_jitrl",
        mode=mode,
        constrain_to_trie=constrain_to_trie,
        max_new_tokens=None if constrain_to_trie else max_new_tokens,
        weighting=weighting,
        temperature=temperature,
        beta=beta,
        q_backup=q_backup,
        epsilon=epsilon,
        beam_size=beam_size,
        candidate_inventory=candidate_source,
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
