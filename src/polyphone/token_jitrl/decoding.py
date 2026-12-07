"""Step-wise Q_hat estimation and candidate-trie search (greedy, beam, tone-only, memory-only)."""
import math
from typing import Literal

from polyphone.token_jitrl.trie import CandidateTrie

TokenModeLiteral = Literal["jitrl", "tone_only", "memory_only"]
QBackupLiteral = Literal["max", "sum"]


def log_softmax_map(score_map: dict[int, float]) -> dict[int, float]:
    """Numerically stable log-softmax over a mapping of token_id -> logit/logprob."""
    peak = max(score_map.values())
    shifted = {tok: val - peak for tok, val in score_map.items()}
    log_z = math.log(sum(math.exp(val) for val in shifted.values()))
    return {tok: val - log_z for tok, val in shifted.items()}


def softmax_token_map(score_map: dict[int, float]) -> dict[int, float]:
    """Numerically stable softmax probabilities over a mapping of token_id -> score."""
    peak = max(score_map.values())
    exps = {tok: math.exp(val - peak) for tok, val in score_map.items()}
    total = sum(exps.values())
    return {tok: val / total for tok, val in exps.items()}


def estimate_step_q_values(
    trie: CandidateTrie,
    prefix: tuple[int, ...],
    leaf_q_values: dict[str, float],
    *,
    q_backup: QBackupLiteral = "max",
    epsilon: float = 0.05,
) -> tuple[dict[int, float], float]:
    """Estimate next-token Q_hat_t(u | x, y_<t) from prefix-compatible memory weights.

    Returns (q_step_by_token_id, prefix_memory_weight).
    When prefix_memory_weight == 0, returns 0.0 for all valid next tokens so decoding
    relies on Qwen's scores alone.
    """
    if epsilon < 0.0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and >= 0")
    valid_tokens = trie.children[prefix]
    compatible = trie.prefix_readings[prefix]
    prefix_mass = sum(float(leaf_q_values.get(reading, 0.0)) for reading in compatible)
    if prefix_mass <= 0.0:
        return {tok: 0.0 for tok in valid_tokens}, 0.0

    denom = float(epsilon) + prefix_mass
    q_step: dict[int, float] = {}
    if q_backup == "max":
        for tok in valid_tokens:
            edge_cands = trie.edge_readings[(prefix, tok)]
            numerator = max(float(leaf_q_values.get(r, 0.0)) for r in edge_cands)
            q_step[tok] = numerator / denom
    elif q_backup == "sum":
        for tok in valid_tokens:
            edge_cands = trie.edge_readings[(prefix, tok)]
            numerator = sum(float(leaf_q_values.get(r, 0.0)) for r in edge_cands)
            q_step[tok] = numerator / denom
    else:
        raise ValueError(f"Unsupported q_backup {q_backup!r}")
    return q_step, prefix_mass


def decode_candidate_trie(
    trie: CandidateTrie,
    leaf_q_values: dict[str, float],
    *,
    edge_vocab_logprobs: dict[tuple[tuple[int, ...], int], float] | None = None,
    mode: TokenModeLiteral = "jitrl",
    beta: float | None = None,
    q_backup: QBackupLiteral = "max",
    epsilon: float = 0.05,
    beam_size: int = 1,
    bucket_size: int = 0,
    build_trace: bool = False,
):
    """Decode one query over its canonical candidate trie using greedy (B=1) or trie beam (B>=1).

    At branching steps, adjusts vocab log-probabilities by +beta * Q_hat_t(u | x, y_<t)
    (which has identical step-wise posteriors and greedy argmax to trie-normalized log-softmax,
    while preserving exact joint log-probabilities across variable-length branches for B > 1).
    """
    if beam_size < 1:
        raise ValueError("beam_size must be positive")

    if mode == "memory_only":
        if bucket_size == 0 or not trie.readings:
            return None, None, None, []
        prefix: tuple[int, ...] = ()
        trace = []
        while not trie.is_complete(prefix):
            valid_tokens = trie.children[prefix]
            q_step, prefix_mass = estimate_step_q_values(
                trie, prefix, leaf_q_values, q_backup=q_backup, epsilon=epsilon
            )
            chosen = max(
                valid_tokens,
                key=lambda tok: (q_step[tok], -trie.readings.index(trie.edge_readings[(prefix, tok)][0])),
            )
            if build_trace:
                trace.append(
                    dict(
                        step=len(prefix),
                        prefix_token_ids=list(prefix),
                        valid_token_ids=list(valid_tokens),
                        is_branching=len(valid_tokens) > 1,
                        is_tone_step=prefix in trie.tone_steps,
                        prefix_memory_weight=prefix_mass,
                        vocab_logprobs=None,
                        trie_logprobs=None,
                        q_values={str(k): v for k, v in q_step.items()},
                        adjusted_scores={str(k): v for k, v in q_step.items()},
                        step_probabilities={str(k): v for k, v in softmax_token_map(q_step).items()},
                        chosen_token_id=chosen,
                    )
                )
            prefix = prefix + (chosen,)
        return trie.seq_to_reading[prefix], list(prefix), None, trace

    if mode not in ("jitrl", "tone_only"):
        raise ValueError(f"Unsupported mode {mode!r}")
    if edge_vocab_logprobs is None:
        raise ValueError(f"mode={mode!r} requires edge_vocab_logprobs")
    if beta is None or not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"mode={mode!r} requires finite beta >= 0")

    reading_rank = {reading: idx for idx, reading in enumerate(trie.readings)}

    def _seq_tie_rank(seq: tuple[int, ...]) -> int:
        if seq in trie.seq_to_reading:
            return reading_rank[trie.seq_to_reading[seq]]
        return reading_rank[trie.prefix_readings[seq][0]]

    beam: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
    step_details_cache: dict[tuple[int, ...], dict] = {}

    while any(not trie.is_complete(seq) for seq, _ in beam):
        next_candidates: list[tuple[tuple[int, ...], float]] = []
        for seq, cum_score in beam:
            if trie.is_complete(seq):
                next_candidates.append((seq, cum_score))
                continue

            valid_tokens = trie.children[seq]
            is_branching = len(valid_tokens) > 1
            is_tone = seq in trie.tone_steps
            apply_memory = is_branching and (mode == "jitrl" or (mode == "tone_only" and is_tone))
            beta_eff = float(beta) if apply_memory else 0.0

            q_step, prefix_mass = estimate_step_q_values(
                trie, seq, leaf_q_values, q_backup=q_backup, epsilon=epsilon
            )
            vocab_lp = {tok: edge_vocab_logprobs[(seq, tok)] for tok in valid_tokens}
            step_scores = {
                tok: vocab_lp[tok] + beta_eff * q_step[tok]
                for tok in valid_tokens
            }

            if build_trace and seq not in step_details_cache:
                trie_lp = log_softmax_map(vocab_lp)
                trie_adj = {tok: trie_lp[tok] + beta_eff * q_step[tok] for tok in valid_tokens}
                step_details_cache[seq] = dict(
                    step=len(seq),
                    prefix_token_ids=list(seq),
                    valid_token_ids=list(valid_tokens),
                    is_branching=is_branching,
                    is_tone_step=is_tone,
                    prefix_memory_weight=prefix_mass,
                    vocab_logprobs={str(k): vocab_lp[k] for k in valid_tokens},
                    trie_logprobs={str(k): trie_lp[k] for k in valid_tokens},
                    q_values={str(k): q_step[k] for k in valid_tokens},
                    adjusted_scores={str(k): trie_adj[k] for k in valid_tokens},
                    step_probabilities={str(k): v for k, v in softmax_token_map(trie_adj).items()},
                )

            for tok in valid_tokens:
                next_candidates.append((seq + (tok,), cum_score + step_scores[tok]))

        next_candidates.sort(key=lambda item: (-item[1], _seq_tie_rank(item[0])))
        beam = next_candidates[:beam_size]

    best_seq, best_score = beam[0]
    prediction = trie.seq_to_reading[best_seq]
    trace = []
    if build_trace:
        for depth in range(len(best_seq)):
            prefix = best_seq[:depth]
            entry = dict(step_details_cache[prefix])
            entry["chosen_token_id"] = best_seq[depth]
            trace.append(entry)
    return prediction, list(best_seq), float(best_score), trace
