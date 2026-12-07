"""Evaluate marked-character pronunciation on a CPP split."""
import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from polyphone.candidates import argmax_reading, candidates_for_char, softmax_scores
from polyphone.cedict import load_cedict
from polyphone.cpp_data import hard_characters, load, reading_counts
from polyphone.examples import (
    PROMPT,
    QUERY,
    TrainIndex,
    format_examples,
    mark_sentence,
    optional_rag_context,
    sample_per_reading,
    sample_same_char,
)
from polyphone.inference import ChatModel
from polyphone.retrieval import (
    POOLING_MODES,
    FrozenEncoder,
    SemanticRetriever,
    hit_rate_by_slice,
    load_or_build_train_vectors,
)
from polyphone.scoring import candidate_coverage, error_audit, parse_reading, scores, strict_reading


NEUTRAL_PROMPT = (
    "请根据句意写出【】中单字的普通话拼音。先判断这个字在句中是否读轻声。"
    "如果读轻声，在拼音末尾写数字5；如果读一、二、三、四声，分别写数字1、2、3、4。"
    "只输出一个带声调数字的拼音音节，ü写作u:。\n"
)


# One-based line numbers in CPP train.sent and train.lb.
FEW_SHOT_TRAIN_LINES = (12252, 30, 34962)


def _count_stats(values):
    if not values:
        return dict(min=None, mean=None, median=None, max=None, total=0)
    return dict(min=min(values), mean=statistics.mean(values), median=statistics.median(values),
                max=max(values), total=sum(values))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("pilot", "pilot_val", "dev", "test"), default="pilot")
    parser.add_argument("--pilot-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-dir", type=Path, default=Path("external/g2pM/data"))
    parser.add_argument("--adapter", type=Path, help="Load trained LoRA weights (e.g. best_adapter/) onto the base model before evaluation")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--neutral-tone-prompt", action="store_true")
    variants.add_argument("--few-shot", action="store_true", help="Include three demonstrations (default: zero-shot)")
    variants.add_argument(
        "--random-examples",
        choices=("per-reading", "same-char"),
        help="Sample same-character train examples into <RAG>: up to k per CC-CEDICT reading, or k total from the character bucket",
    )
    variants.add_argument(
        "--semantic-examples",
        action="store_true",
        help="Retrieve top-k same-character train examples into <RAG> by frozen-encoder cosine similarity",
    )
    parser.add_argument("--examples-k", type=int, default=5,
                        help="Max examples per CC-CEDICT reading (per-reading) or total from the character bucket (same-char / semantic)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and shuffling examples")
    parser.add_argument("--retriever-model", default=None,
                        help="Frozen HuggingFace encoder for --semantic-examples (default: cache metadata or hfl/chinese-macbert-base)")
    parser.add_argument("--retriever-revision", default=None,
                        help="Encoder revision for --semantic-examples (default: cache metadata or main)")
    parser.add_argument("--retriever-pooling", choices=POOLING_MODES, default=None,
                        help="Pooling mode for --semantic-examples (default: cache metadata or target)")
    parser.add_argument("--retriever-mark-target", action=argparse.BooleanOptionalAction, default=None,
                        help="Wrap the target character in 【】 before encoding (default: cache metadata or false)")
    parser.add_argument("--retriever-query-instruction", default=None,
                        help="Optional query instruction prefix for instruction-tuned encoders")
    parser.add_argument("--retriever-cache", type=Path, default=None,
                        help="Train vector cache (.npz) for --semantic-examples; loads if present, saves if missing")
    parser.add_argument("--retriever-batch-size", type=int, default=None,
                        help="Batch size for encoding train/query rows (default: 256)")
    parser.add_argument("--cedict", type=Path, help="CC-CEDICT v1 file (adds dictionary definitions to <RAG> unless --no-dict-context)")
    parser.add_argument("--no-dict-context", action="store_true",
                        help="Omit CC-CEDICT definitions from <RAG> (e.g. keep only per-reading example sentences)")
    parser.add_argument("--candidate-scoring", action="store_true",
                        help="Score each character's candidate readings (CC-CEDICT union train) by summed token log-probability including EOS")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    if args.examples_k < 1:
        parser.error("--examples-k must be positive")
    retriever_flags_used = any(
        value is not None
        for value in (
            args.retriever_model,
            args.retriever_revision,
            args.retriever_pooling,
            args.retriever_mark_target,
            args.retriever_query_instruction,
            args.retriever_cache,
            args.retriever_batch_size,
        )
    )
    if retriever_flags_used and not args.semantic_examples:
        parser.error("--retriever-* options require --semantic-examples")
    retriever_batch_size = 256 if args.retriever_batch_size is None else args.retriever_batch_size
    if retriever_batch_size < 1:
        parser.error("--retriever-batch-size must be positive")
    if args.random_examples == "per-reading" and not args.cedict:
        parser.error("--random-examples per-reading requires --cedict")
    if args.no_dict_context and not args.cedict:
        parser.error("--no-dict-context requires --cedict")
    if args.candidate_scoring and not args.cedict:
        parser.error("--candidate-scoring requires --cedict")
    include_dict = bool(args.cedict) and not args.no_dict_context
    dictionary = load_cedict(args.cedict) if args.cedict else {}
    if args.cedict and not dictionary:
        parser.error("CC-CEDICT contains no single-character readings")
    prompt = NEUTRAL_PROMPT if args.neutral_tone_prompt else PROMPT
    train = load(args.train_dir, "train")
    train_index = TrainIndex.from_rows(train)
    if args.few_shot:
        prompt += format_examples([train_index.examples[line - 1] for line in FEW_SHOT_TRAIN_LINES])
    rag_slot = "{rag_context}" if (include_dict or args.random_examples or args.semantic_examples) else ""
    query = "{marked_sentence}" if args.neutral_tone_prompt else QUERY
    template = prompt + rag_slot + query
    # To reduce memory use, make cpp_data.load return a dataset that reads rows
    # on demand and batch it with a DataLoader here. Keep eval in input order
    # so prediction indices match the split, and enable shuffling for training.
    data_dir = args.pilot_dir if args.split in ("pilot", "pilot_val") else args.train_dir
    rows = load(data_dir, args.split)[:args.limit]
    counts = reading_counts(train)
    hard = hard_characters(counts)
    majority = {ch: c.most_common(1)[0][0] for ch, c in counts.items()}
    rng = random.Random(args.seed) if args.random_examples else None

    semantic_retrieved = None
    retrieval_info = None
    if args.semantic_examples:
        try:
            encoder, train_vectors, cache_meta, cache_hit, encode_train_seconds = load_or_build_train_vectors(
                train_index,
                cache_path=args.retriever_cache,
                model=args.retriever_model,
                revision=args.retriever_revision,
                pooling=args.retriever_pooling,
                mark_target=args.retriever_mark_target,
                query_instruction=args.retriever_query_instruction,
                batch_size=retriever_batch_size,
                encoder_cls=FrozenEncoder,
            )
        except ValueError as exc:
            parser.error(str(exc))
        try:
            query_vectors, encode_query_seconds = encoder.encode_rows(
                rows, batch_size=retriever_batch_size, is_query=True
            )
        finally:
            encoder.close()
        retriever = SemanticRetriever(train_index, train_vectors)
        t0 = time.perf_counter()
        semantic_retrieved = [
            retriever.retrieve(char, qvec, sentence, k=args.examples_k)
            for (sentence, _, char, _), qvec in zip(rows, query_vectors, strict=True)
        ]
        retrieval_seconds = time.perf_counter() - t0
        retrieval_info = dict(
            model=cache_meta["model"],
            revision=cache_meta["revision"],
            pooling=cache_meta["pooling"],
            mark_target=cache_meta["mark_target"],
            query_instruction=args.retriever_query_instruction,
            cache=str(args.retriever_cache) if args.retriever_cache else None,
            cache_hit=cache_hit,
            encode_train_seconds=encode_train_seconds,
            encode_query_seconds=encode_query_seconds,
            retrieval_seconds=retrieval_seconds,
        )

    if args.adapter:
        model = ChatModel(args.model, args.revision, adapter=args.adapter)
    else:
        model = ChatModel(args.model, args.revision)
    records = []
    inference_seconds = 0.0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            prompts = []
            batch_examples = []
            batch_scores = []
            for offset, (sentence, position, char, _) in enumerate(batch):
                marked = mark_sentence(sentence, position, char)
                readings = dictionary.get(char)
                example_scores = None
                if args.random_examples == "per-reading":
                    examples = sample_per_reading(train_index, char, readings, sentence, rng, args.examples_k)
                elif args.random_examples == "same-char":
                    examples = sample_same_char(train_index, char, sentence, rng, args.examples_k)
                elif args.semantic_examples:
                    retrieved_items = semantic_retrieved[start + offset]
                    examples = [item.example for item in retrieved_items]
                    example_scores = [item.score for item in retrieved_items]
                else:
                    examples = None
                batch_examples.append(examples)
                batch_scores.append(example_scores)
                prompts.append(template.format(
                    marked_sentence=marked,
                    rag_context=optional_rag_context(char, readings if include_dict else None, examples),
                ))
            if args.candidate_scoring:
                batch_candidates = [candidates_for_char(char, dictionary, counts) for _, _, char, _ in batch]
                if hasattr(model, "score_candidate_tokens_batch"):
                    (
                        option_logits_batch,
                        option_token_ids_batch,
                        option_token_logprobs_batch,
                        prompt_tokens,
                        elapsed,
                    ) = model.score_candidate_tokens_batch(
                        prompts, batch_candidates, seq_batch_size=args.batch_size
                    )
                else:
                    option_logits_batch, prompt_tokens, elapsed = model.score_candidates_batch(
                        prompts, batch_candidates, seq_batch_size=args.batch_size
                    )
                    option_token_ids_batch = [None] * len(batch)
                    option_token_logprobs_batch = [None] * len(batch)
                raws = [None] * len(batch)
                stops = [None] * len(batch)
            else:
                batch_candidates = [None] * len(batch)
                option_logits_batch = [None] * len(batch)
                option_token_ids_batch = [None] * len(batch)
                option_token_logprobs_batch = [None] * len(batch)
                raws, prompt_tokens, elapsed, stops = model.generate_batch_with_stops(prompts)
            inference_seconds += elapsed
            for offset, (
                row,
                raw,
                n_tokens,
                examples,
                example_scores,
                row_candidates,
                opt_logits,
                opt_tok_ids,
                opt_tok_logps,
            ) in enumerate(
                zip(
                    batch,
                    raws,
                    prompt_tokens,
                    batch_examples,
                    batch_scores,
                    batch_candidates,
                    option_logits_batch,
                    option_token_ids_batch,
                    option_token_logprobs_batch,
                    strict=True,
                )
            ):
                sentence, position, char, gold = row
                if args.candidate_scoring:
                    prediction = argmax_reading(opt_logits)
                    strict_pred = prediction
                else:
                    prediction = parse_reading(raw)
                    strict_pred = strict_reading(raw)
                record = dict(index=start + offset, sentence=sentence, position=position,
                              char=char, gold=gold, hard=char in hard,
                              text_disjoint=sentence not in train_index.sentences,
                              raw=raw, prediction=prediction,
                              strict_prediction=strict_pred, option_logits=opt_logits,
                              majority=majority.get(char), prompt=prompts[offset],
                              prompt_tokens=n_tokens, stop_token_id=stops[offset])
                if args.candidate_scoring:
                    record["candidates"] = row_candidates
                    record["option_probabilities"] = softmax_scores(opt_logits)
                    record["gold_in_candidates"] = gold in row_candidates
                    if opt_tok_ids is not None:
                        record["option_token_ids"] = opt_tok_ids
                        record["option_token_logprobs"] = opt_tok_logps
                if args.cedict:
                    record["dictionary_readings"] = sorted(dictionary.get(char, {}))
                if args.random_examples or args.semantic_examples:
                    example_readings = [ex.label for ex in examples]
                    record["example_train_lines"] = [ex.line for ex in examples]
                    record["example_readings"] = example_readings
                    record["example_count"] = len(examples)
                    record["gold_in_examples"] = gold in example_readings
                if args.semantic_examples:
                    record["example_scores"] = example_scores
                    record["top1_gold_hit"] = bool(example_readings and example_readings[0] == gold)
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
    summary = dict(split=args.split, model=args.model, revision=model.revision, prompt=prompt, prompt_template=template,
                   batch_size=args.batch_size,
                   max_new_tokens=None if args.candidate_scoring else model.max_new_tokens,
                   do_sample=None if args.candidate_scoring else model.do_sample,
                   enable_thinking=model.enable_thinking,
                   candidate_scoring=args.candidate_scoring,
                   model_scores=scores(records, "prediction"),
                   strict_scores=scores(records, "strict_prediction"),
                   majority_scores=scores(records, "majority"),
                   error_audit=error_audit(records, "prediction"),
                   prompt_tokens=_count_stats([r["prompt_tokens"] for r in records]),
                   inference_seconds=inference_seconds,
                   seconds_per_query=inference_seconds / len(records) if records else None)
    if args.candidate_scoring:
        summary.update(
            candidate_inventory="cedict_union_train",
            candidate_include_eos=True,
            candidate_token_logprobs=any("option_token_logprobs" in r for r in records),
            candidate_coverage=candidate_coverage(records),
        )
    if args.adapter:
        summary["adapter"] = str(args.adapter)
    if args.few_shot:
        summary["few_shot_train_lines"] = FEW_SHOT_TRAIN_LINES
    if args.cedict:
        summary.update(dictionary=str(args.cedict), dictionary_sha256=hashlib.sha256(args.cedict.read_bytes()).hexdigest(),
                       dict_in_prompt=include_dict,
                       retrieved=sum(bool(r["dictionary_readings"]) for r in records),
                       gold_retrieved=sum(r["gold"] in r["dictionary_readings"] for r in records))
    if args.random_examples or args.semantic_examples:
        example_counts = [r["example_count"] for r in records]
        hits = sum(r["gold_in_examples"] for r in records)
        summary.update(
            examples_k=args.examples_k,
            example_counts={**_count_stats(example_counts), "zero": sum(c == 0 for c in example_counts)},
            gold_in_examples=dict(
                hits=hits,
                total=len(records),
                rate=hits / len(records) if records else None,
                by_slice=hit_rate_by_slice(records, "gold_in_examples"),
            ),
        )
    if args.random_examples:
        summary.update(random_examples=args.random_examples, seed=args.seed)
    if args.semantic_examples:
        top1_hits = sum(r["top1_gold_hit"] for r in records)
        retrieval_info["hit_at_1"] = dict(
            hits=top1_hits,
            total=len(records),
            rate=top1_hits / len(records) if records else None,
            by_slice=hit_rate_by_slice(records, "top1_gold_hit"),
        )
        summary.update(semantic_examples=True, retrieval=retrieval_info)
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
