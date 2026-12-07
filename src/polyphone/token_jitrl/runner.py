"""Single-configuration evaluation runner (offline cached scores or online KV-cached model)."""
import time
from typing import Sequence

import numpy as np

from polyphone.candidates import score_candidate_tokens_batch
from polyphone.examples import PROMPT, QUERY, mark_sentence, optional_rag_context
from polyphone.inference import ChatModel
from polyphone.jitrl import BucketEntry, _compute_bucket_q_cache, _top_neighbor_entries
from polyphone.retrieval import FrozenEncoder
from polyphone.token_jitrl.config import TokenJitRLConfigFile
from polyphone.token_jitrl.decoding import QBackupLiteral, TokenModeLiteral, decode_candidate_trie
from polyphone.token_jitrl.io import prepare_token_shared_inputs, write_token_run_outputs
from polyphone.token_jitrl.online import decode_online_greedy_batch, decode_online_unconstrained_batch
from polyphone.token_jitrl.trie import CandidateTrie, extract_edge_vocab_logprobs


def evaluate_offline_token_setting(
    rows,
    candidates_list,
    tries: Sequence[CandidateTrie],
    buckets: Sequence[BucketEntry],
    leaf_q_list: Sequence[dict[str, float]],
    weights_list: Sequence[np.ndarray],
    *,
    hard,
    majority,
    train_sentences,
    dictionary,
    base_records,
    mode: TokenModeLiteral,
    beta: float | None,
    q_backup: QBackupLiteral,
    epsilon: float,
    beam_size: int,
    log_top_neighbors: int,
    build_full_records: bool,
):
    """Evaluate one token-level JitRL setting over precomputed Stage-1 token log-probabilities."""
    t0 = time.perf_counter()
    records = []
    for idx, (row, cands, trie, bucket, leaf_q, weights) in enumerate(
        zip(rows, candidates_list, tries, buckets, leaf_q_list, weights_list, strict=True)
    ):
        sentence, position, char, gold = row
        base = base_records[idx] if base_records is not None else None
        edge_logps = base["edge_vocab_logprobs"] if base is not None else None
        pred, tok_seq, score, trace = decode_candidate_trie(
            trie,
            leaf_q,
            edge_vocab_logprobs=edge_logps,
            mode=mode,
            beta=beta,
            q_backup=q_backup,
            epsilon=epsilon,
            beam_size=beam_size,
            bucket_size=bucket.size,
            build_trace=build_full_records,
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
                mode=mode,
                q_backup=q_backup,
                epsilon=epsilon,
                beam_size=beam_size,
                leaf_q_values=leaf_q,
                selected_token_ids=tok_seq,
                selected_score=score,
                step_trace=trace,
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


def evaluate_online_token_setting(
    config: TokenJitRLConfigFile,
    shared: dict,
    leaf_q_list: Sequence[dict[str, float]],
    weights_list: Sequence[np.ndarray],
    *,
    chat_model_cls=None,
):
    """Evaluate one token-level JitRL setting online with ChatModel (KV-cached for B=1)."""
    if chat_model_cls is None:
        chat_model_cls = ChatModel
    dictionary = shared["dictionary"]
    rows = shared["rows"]
    candidates_list = shared["candidates_list"]
    buckets = shared["buckets"]
    hard = shared["hard"]
    majority = shared["majority"]
    train_sentences = shared["train_index"].sentences

    chat_model = (
        chat_model_cls(config.model, config.revision, adapter=config.adapter)
        if config.adapter
        else chat_model_cls(config.model, config.revision)
    )
    tokenizer = chat_model.tokenizer
    unique_chars = {row[2]: cands for row, cands in zip(rows, candidates_list, strict=True)}
    if config.constrain_to_trie and any(not cands for cands in unique_chars.values()):
        empty_chars = sorted(ch for ch, cands in unique_chars.items() if not cands)
        raise ValueError(
            f"constrain_to_trie=True requires non-empty candidates for every character; empty: {empty_chars}"
        )
    trie_by_char = {
        char: (CandidateTrie.from_tokenizer(cands, tokenizer) if cands else None)
        for char, cands in unique_chars.items()
    }
    tries = [trie_by_char[char] for _, _, char, _ in rows]

    rag_slot = "{rag_context}" if config.dict_in_prompt else ""
    template = PROMPT + rag_slot + QUERY

    records = []
    llm_seconds = 0.0
    adjust_seconds = 0.0

    for start in range(0, len(rows), config.batch_size):
        end = min(start + config.batch_size, len(rows))
        batch_rows = rows[start:end]
        batch_cands = candidates_list[start:end]
        batch_tries = tries[start:end]
        batch_buckets = buckets[start:end]
        batch_leaf_q = leaf_q_list[start:end]
        batch_weights = weights_list[start:end]

        prompts = []
        for sentence, position, char, _ in batch_rows:
            marked = mark_sentence(sentence, position, char)
            readings = dictionary.get(char) if config.dict_in_prompt else None
            prompts.append(
                template.format(
                    marked_sentence=marked,
                    rag_context=optional_rag_context(char, readings, None),
                )
            )

        if not config.constrain_to_trie:
            unconstrained_dec, prompt_tokens, elapsed = decode_online_unconstrained_batch(
                chat_model.model,
                tokenizer,
                prompts,
                batch_tries,
                batch_leaf_q,
                [b.size for b in batch_buckets],
                mode=config.mode,
                beta=float(config.beta),
                q_backup=config.q_backup,
                epsilon=config.epsilon,
                max_new_tokens=config.max_new_tokens,
                build_trace=True,
            )
            llm_seconds += elapsed
            decoded = unconstrained_dec
        elif config.beam_size == 1:
            greedy_dec, prompt_tokens, elapsed = decode_online_greedy_batch(
                chat_model.model,
                tokenizer,
                prompts,
                batch_tries,
                batch_leaf_q,
                [b.size for b in batch_buckets],
                mode=config.mode,
                beta=float(config.beta),
                q_backup=config.q_backup,
                epsilon=config.epsilon,
                build_trace=True,
            )
            llm_seconds += elapsed
            decoded = [
                (pred, pred, None, tok_seq, trie.eos_token_id, score, trace)
                for (pred, tok_seq, score, trace), trie in zip(greedy_dec, batch_tries, strict=True)
            ]
        else:
            _, opt_tok_ids, opt_tok_logps, prompt_tokens, elapsed = score_candidate_tokens_batch(
                chat_model.model,
                tokenizer,
                prompts,
                batch_cands,
                seq_batch_size=config.batch_size,
            )
            llm_seconds += elapsed
            t_adj = time.perf_counter()
            decoded = []
            for trie, leaf_q, bucket, row_ids, row_lps in zip(
                batch_tries, batch_leaf_q, batch_buckets, opt_tok_ids, opt_tok_logps, strict=True
            ):
                edge_lps = extract_edge_vocab_logprobs(trie, row_ids, row_lps)
                pred, tok_seq, score, trace = decode_candidate_trie(
                    trie,
                    leaf_q,
                    edge_vocab_logprobs=edge_lps,
                    mode=config.mode,
                    beta=float(config.beta),
                    q_backup=config.q_backup,
                    epsilon=config.epsilon,
                    beam_size=config.beam_size,
                    bucket_size=bucket.size,
                    build_trace=True,
                )
                decoded.append((pred, pred, None, tok_seq, trie.eos_token_id, score, trace))
            adjust_seconds += time.perf_counter() - t_adj

        for offset, (row, cands, bucket, leaf_q, weights, dec, n_tok) in enumerate(
            zip(
                batch_rows,
                batch_cands,
                batch_buckets,
                batch_leaf_q,
                batch_weights,
                decoded,
                prompt_tokens,
                strict=True,
            )
        ):
            sentence, position, char, gold = row
            pred, strict_pred, raw, tok_seq, stop_id, score, trace = dec
            rec = dict(
                index=start + offset,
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
                strict_prediction=strict_pred,
                mode=config.mode,
                constrain_to_trie=config.constrain_to_trie,
                q_backup=config.q_backup,
                epsilon=config.epsilon,
                beam_size=config.beam_size,
                leaf_q_values=leaf_q,
                selected_token_ids=tok_seq,
                stop_token_id=stop_id,
                selected_score=score,
                step_trace=trace,
                prompt_tokens=n_tok,
                bucket_size=bucket.size,
                top_neighbors=_top_neighbor_entries(bucket, weights, config.log_top_neighbors),
            )
            if not config.constrain_to_trie:
                rec["raw"] = raw
                rec["prediction_in_candidates"] = pred in cands if pred is not None else False
            records.append(rec)

    if not config.constrain_to_trie:
        exec_kind = "online_unconstrained_kv_cache"
    elif config.beam_size == 1:
        exec_kind = "online_kv_cache"
    else:
        exec_kind = "online_trie_beam"

    base_run = dict(
        execution=exec_kind,
        model=config.model,
        revision=chat_model.revision,
        adapter=str(config.adapter) if config.adapter else None,
        dictionary=str(config.cedict),
        dict_in_prompt=config.dict_in_prompt,
        batch_size=config.batch_size,
        inference_seconds=llm_seconds,
        seconds_per_query=llm_seconds / len(records) if records else None,
    )
    return records, adjust_seconds, base_run


def run_token_jitrl(
    config: TokenJitRLConfigFile,
    *,
    encoder_cls=FrozenEncoder,
    chat_model_cls=None,
):
    """Execute one single-configuration token-level JitRL evaluation (offline or online)."""
    if chat_model_cls is None:
        chat_model_cls = ChatModel
    shared = prepare_token_shared_inputs(
        split=config.split,
        pilot_dir=config.pilot_dir,
        train_dir=config.train_dir,
        limit=config.limit,
        cedict_path=config.cedict,
        candidate_source=config.candidate_source,
        token_scores_path=config.token_scores,
        tokenizer_path=config.tokenizer_path,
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
    leaf_q_list, weights_list, q_seconds = _compute_bucket_q_cache(
        shared["candidates_list"],
        shared["buckets"],
        weighting=config.weighting,
        temperature=config.temperature,
    )

    if config.model is not None:
        records, adjust_seconds, base_run = evaluate_online_token_setting(
            config, shared, leaf_q_list, weights_list, chat_model_cls=chat_model_cls
        )
    else:
        records, adjust_seconds = evaluate_offline_token_setting(
            shared["rows"],
            shared["candidates_list"],
            shared["tries"],
            shared["buckets"],
            leaf_q_list,
            weights_list,
            hard=shared["hard"],
            majority=shared["majority"],
            train_sentences=shared["train_index"].sentences,
            dictionary=shared["dictionary"],
            base_records=shared["base_records"],
            mode=config.mode,
            beta=config.beta,
            q_backup=config.q_backup,
            epsilon=config.epsilon,
            beam_size=config.beam_size,
            log_top_neighbors=config.log_top_neighbors,
            build_full_records=True,
        )
        base_run = shared["base_run"]

    return write_token_run_outputs(
        config.out_dir,
        config_payload=config.model_dump(mode="json"),
        records=records,
        split=config.split,
        mode=config.mode,
        constrain_to_trie=config.constrain_to_trie,
        candidate_source=config.candidate_source,
        max_new_tokens=config.max_new_tokens,
        weighting=config.weighting,
        temperature=config.temperature,
        beta=config.beta,
        q_backup=config.q_backup,
        epsilon=config.epsilon,
        beam_size=config.beam_size,
        base_run=base_run,
        retrieval_info=shared["retrieval_info"],
        q_seconds=q_seconds,
        adjust_seconds=adjust_seconds,
        buckets=shared["buckets"],
    )
