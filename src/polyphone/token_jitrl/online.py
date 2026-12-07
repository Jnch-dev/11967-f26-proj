"""Live batched KV-cached PyTorch greedy decoding with on-the-fly token-level JitRL modulation."""
import inspect
import time
from typing import Sequence

import torch

from polyphone.candidates import _sync_model_device, prompt_ids
from polyphone.scoring import parse_reading, strict_reading
from polyphone.token_jitrl.decoding import (
    QBackupLiteral,
    TokenModeLiteral,
    estimate_step_q_values,
    log_softmax_map,
    softmax_token_map,
)
from polyphone.token_jitrl.trie import CandidateTrie, _decode_tokens


def _forward_with_cache(model, *, input_ids, attention_mask, cache=None, logits_to_keep=None):
    """Run one causal LM forward pass using key-value caching across transformers versions."""
    params = inspect.signature(model.forward).parameters
    kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    if logits_to_keep is not None and "logits_to_keep" in params:
        kwargs["logits_to_keep"] = logits_to_keep
    if cache is not None:
        if "cache" in params:
            kwargs["cache"] = cache
        else:
            kwargs["past_key_values"] = cache
    out = model(**kwargs)
    next_cache = getattr(out, "cache", None)
    if next_cache is None:
        next_cache = getattr(out, "past_key_values", None)
    return out.logits[:, -1, :], next_cache


@torch.inference_mode()
def decode_online_greedy_batch(
    model,
    tokenizer,
    prompts: Sequence[str],
    tries: Sequence[CandidateTrie],
    leaf_q_values_batch: Sequence[dict[str, float]],
    bucket_sizes: Sequence[int],
    *,
    mode: TokenModeLiteral = "jitrl",
    beta: float = 0.0,
    q_backup: QBackupLiteral = "max",
    epsilon: float = 0.05,
    build_trace: bool = False,
):
    """Online batched KV-cached greedy token-level JitRL decoding over canonical candidate tries.

    Prefills each prompt once (logits_to_keep=1, use_cache=True) and steps 1 token at a time,
    modulating next-token logits on the fly until all batch items emit EOS.
    """
    if not prompts:
        return [], [], 0.0
    if not (len(prompts) == len(tries) == len(leaf_q_values_batch) == len(bucket_sizes)):
        raise ValueError("prompts, tries, leaf_q_values_batch, and bucket_sizes must have equal length")

    prefixes = [prompt_ids(tokenizer, prompt) for prompt in prompts]
    if any(len(p) < 1 for p in prefixes):
        raise ValueError("Each tokenized prompt prefix must contain at least one token")
    prompt_token_counts = [len(p) for p in prefixes]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id")

    batch_len = len(prompts)
    max_prompt = max(prompt_token_counts)
    padded_ids = []
    padded_mask = []
    for p in prefixes:
        pad_len = max_prompt - len(p)
        padded_ids.append([pad_id] * pad_len + p)
        padded_mask.append([0] * pad_len + [1] * len(p))

    input_ids = torch.tensor(padded_ids, dtype=torch.long, device=model.device)
    attention_mask = torch.tensor(padded_mask, dtype=torch.long, device=model.device)

    _sync_model_device(model)
    t0 = time.perf_counter()

    step_logits, cache = _forward_with_cache(
        model, input_ids=input_ids, attention_mask=attention_mask, cache=None, logits_to_keep=1
    )
    vocab_logp_batch = step_logits.float().log_softmax(dim=-1).cpu()

    active_prefixes: list[tuple[int, ...]] = [() for _ in range(batch_len)]
    cum_scores = [0.0 for _ in range(batch_len)]
    traces: list[list[dict]] = [[] for _ in range(batch_len)]
    finished = [False for _ in range(batch_len)]

    while True:
        next_tokens = []
        for idx in range(batch_len):
            trie = tries[idx]
            seq = active_prefixes[idx]
            if finished[idx]:
                next_tokens.append(pad_id)
                continue

            valid_tokens = trie.children[seq]
            is_branching = len(valid_tokens) > 1
            is_tone = seq in trie.tone_steps
            apply_memory = is_branching and (mode == "jitrl" or (mode == "tone_only" and is_tone))
            beta_eff = float(beta) if apply_memory else 0.0

            q_step, prefix_mass = estimate_step_q_values(
                trie, seq, leaf_q_values_batch[idx], q_backup=q_backup, epsilon=epsilon
            )
            row_lp = vocab_logp_batch[idx]
            vocab_lp = {tok: float(row_lp[tok].item()) for tok in valid_tokens}
            step_scores = {tok: vocab_lp[tok] + beta_eff * q_step[tok] for tok in valid_tokens}

            reading_rank = {r: i for i, r in enumerate(trie.readings)}
            chosen = max(
                valid_tokens,
                key=lambda tok: (
                    step_scores[tok],
                    -reading_rank[trie.edge_readings[(seq, tok)][0]],
                ),
            )
            cum_scores[idx] += step_scores[chosen]
            if build_trace:
                trie_lp = log_softmax_map(vocab_lp)
                trie_adj = {tok: trie_lp[tok] + beta_eff * q_step[tok] for tok in valid_tokens}
                traces[idx].append(
                    dict(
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
                        chosen_token_id=chosen,
                    )
                )

            new_seq = seq + (chosen,)
            active_prefixes[idx] = new_seq
            next_tokens.append(chosen)
            if trie.is_complete(new_seq):
                finished[idx] = True

        if all(finished):
            break

        step_input = torch.tensor([[tok] for tok in next_tokens], dtype=torch.long, device=model.device)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((batch_len, 1), dtype=torch.long, device=model.device)],
            dim=1,
        )
        step_logits, cache = _forward_with_cache(
            model, input_ids=step_input, attention_mask=attention_mask, cache=cache
        )
        vocab_logp_batch = step_logits.float().log_softmax(dim=-1).cpu()

    _sync_model_device(model)
    elapsed = time.perf_counter() - t0

    decoded = []
    for idx in range(batch_len):
        seq = active_prefixes[idx]
        decoded.append(
            (
                tries[idx].seq_to_reading[seq],
                list(seq),
                float(cum_scores[idx]),
                traces[idx],
            )
        )
    return decoded, prompt_token_counts, elapsed


def _stop_token_ids(model, tokenizer) -> set[int]:
    gen_cfg = getattr(model, "generation_config", None)
    eos_cfg = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    stop_ids = {int(eos_cfg)} if isinstance(eos_cfg, int) else {int(tok) for tok in (eos_cfg or ())}
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    return stop_ids


@torch.inference_mode()
def decode_online_unconstrained_batch(
    model,
    tokenizer,
    prompts: Sequence[str],
    tries: Sequence[CandidateTrie | None],
    leaf_q_values_batch: Sequence[dict[str, float]],
    bucket_sizes: Sequence[int],
    *,
    mode: TokenModeLiteral = "jitrl",
    beta: float = 0.0,
    q_backup: QBackupLiteral = "max",
    epsilon: float = 0.05,
    max_new_tokens: int = 16,
    build_trace: bool = False,
):
    """Online full-vocabulary greedy token-level JitRL decoding without hard trie masking.

    At each step, decodes the generated prefix text and checks if it matches a canonical
    CandidateTrie node:
    - When matched, adds +beta * Q_hat_t(u) only to that node's trie children in the full
      vocabulary while leaving all other vocabulary tokens unmasked (Q_hat = 0).
    - When off-trie (e.g., after emitting subword "x" instead of "xing", or while emitting
      an unseen/invalid reading), applies zero memory adjustment; if subsequent tokens
      re-form a valid trie prefix (e.g., "x" + "ing" == "xing"), memory adjustment resumes.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if not prompts:
        return [], [], 0.0
    if not (len(prompts) == len(tries) == len(leaf_q_values_batch) == len(bucket_sizes)):
        raise ValueError("prompts, tries, leaf_q_values_batch, and bucket_sizes must have equal length")
    if not hasattr(tokenizer, "decode"):
        raise ValueError("Unconstrained token-level JitRL requires tokenizer.decode()")

    stop_ids = _stop_token_ids(model, tokenizer)
    if not stop_ids:
        raise ValueError("Model or tokenizer must define at least one EOS stop token ID")

    prefixes = [prompt_ids(tokenizer, prompt) for prompt in prompts]
    if any(len(p) < 1 for p in prefixes):
        raise ValueError("Each tokenized prompt prefix must contain at least one token")
    prompt_token_counts = [len(p) for p in prefixes]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id")

    batch_len = len(prompts)
    max_prompt = max(prompt_token_counts)
    padded_ids = []
    padded_mask = []
    for p in prefixes:
        pad_len = max_prompt - len(p)
        padded_ids.append([pad_id] * pad_len + p)
        padded_mask.append([0] * pad_len + [1] * len(p))

    input_ids = torch.tensor(padded_ids, dtype=torch.long, device=model.device)
    attention_mask = torch.tensor(padded_mask, dtype=torch.long, device=model.device)

    _sync_model_device(model)
    t0 = time.perf_counter()

    step_logits, cache = _forward_with_cache(
        model, input_ids=input_ids, attention_mask=attention_mask, cache=None, logits_to_keep=1
    )
    step_logp = step_logits.float().log_softmax(dim=-1)

    generated_ids: list[list[int]] = [[] for _ in range(batch_len)]
    cum_scores = [0.0 for _ in range(batch_len)]
    stop_tokens: list[int | None] = [None for _ in range(batch_len)]
    traces: list[list[dict]] = [[] for _ in range(batch_len)]
    finished = [False for _ in range(batch_len)]

    for step_idx in range(max_new_tokens):
        adjusted = step_logp.clone()
        step_meta = [None] * batch_len

        for idx in range(batch_len):
            if finished[idx]:
                continue
            trie = tries[idx]
            decoded_prefix = _decode_tokens(tokenizer, generated_ids[idx], skip_special_tokens=False)
            matched_prefix = trie.text_to_prefix.get(decoded_prefix) if trie is not None else None

            if matched_prefix is not None:
                valid_tokens = trie.children[matched_prefix]
                is_tone = matched_prefix in trie.tone_positions
                apply_memory = (mode == "jitrl") or (mode == "tone_only" and is_tone)
                beta_eff = float(beta) if apply_memory else 0.0
                q_step, prefix_mass = estimate_step_q_values(
                    trie,
                    matched_prefix,
                    leaf_q_values_batch[idx],
                    q_backup=q_backup,
                    epsilon=epsilon,
                )
                if beta_eff != 0.0:
                    for tok_id, q_val in q_step.items():
                        if q_val != 0.0:
                            adjusted[idx, tok_id] = adjusted[idx, tok_id] + beta_eff * q_val
            else:
                valid_tokens = ()
                is_tone = False
                q_step = {}
                prefix_mass = 0.0

            if build_trace:
                trie_vocab_lp = (
                    {
                        str(tok_id): float(step_logp[idx, tok_id].item())
                        for tok_id in valid_tokens
                    }
                    if valid_tokens
                    else {}
                )
                step_meta[idx] = (
                    decoded_prefix,
                    matched_prefix,
                    valid_tokens,
                    is_tone,
                    prefix_mass,
                    trie_vocab_lp,
                    q_step,
                )

        chosen_tensor = adjusted.argmax(dim=-1)
        chosen_scores = adjusted.gather(1, chosen_tensor.unsqueeze(1)).squeeze(1).tolist()
        chosen_ids = chosen_tensor.tolist()

        next_tokens = []
        for idx in range(batch_len):
            if finished[idx]:
                next_tokens.append(pad_id)
                continue
            chosen = int(chosen_ids[idx])
            score_val = float(chosen_scores[idx])
            cum_scores[idx] += score_val

            if build_trace:
                (
                    decoded_prefix,
                    matched_prefix,
                    valid_tokens,
                    is_tone,
                    prefix_mass,
                    trie_vocab_lp,
                    q_step,
                ) = step_meta[idx]
                traces[idx].append(
                    dict(
                        step=step_idx,
                        generated_token_ids_prefix=list(generated_ids[idx]),
                        decoded_prefix=decoded_prefix,
                        matched_trie=matched_prefix is not None,
                        matched_trie_prefix=list(matched_prefix) if matched_prefix is not None else None,
                        trie_valid_token_ids=list(valid_tokens),
                        is_tone_step=is_tone,
                        prefix_memory_weight=prefix_mass,
                        trie_vocab_logprobs=trie_vocab_lp,
                        q_values={str(k): v for k, v in q_step.items()},
                        chosen_token_id=chosen,
                        chosen_token_piece=_decode_tokens(tokenizer, [chosen], skip_special_tokens=False),
                        chosen_was_in_trie=chosen in valid_tokens,
                        chosen_adjusted_score=score_val,
                    )
                )

            generated_ids[idx].append(chosen)
            if chosen in stop_ids:
                stop_tokens[idx] = chosen
                finished[idx] = True
                next_tokens.append(pad_id)
            else:
                next_tokens.append(chosen)

        if all(finished) or step_idx == max_new_tokens - 1:
            break

        step_input = torch.tensor([[tok] for tok in next_tokens], dtype=torch.long, device=model.device)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((batch_len, 1), dtype=torch.long, device=model.device)],
            dim=1,
        )
        step_logits, cache = _forward_with_cache(
            model, input_ids=step_input, attention_mask=attention_mask, cache=cache
        )
        step_logp = step_logits.float().log_softmax(dim=-1)

    _sync_model_device(model)
    elapsed = time.perf_counter() - t0

    decoded = []
    for idx in range(batch_len):
        gen_seq = generated_ids[idx]
        stop_id = stop_tokens[idx]
        content_ids = gen_seq[:-1] if (stop_id is not None and gen_seq and gen_seq[-1] == stop_id) else gen_seq
        raw = _decode_tokens(tokenizer, content_ids, skip_special_tokens=True)
        decoded.append(
            (
                parse_reading(raw),
                strict_reading(raw),
                raw,
                list(gen_seq),
                stop_id,
                float(cum_scores[idx]),
                traces[idx],
            )
        )
    return decoded, prompt_token_counts, elapsed
