"""Evaluate marked-character pronunciation on a CPP split."""
import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

from cpp_data import hard_characters, load, reading_counts
from polyphone.cedict import load_cedict
from polyphone.examples import (
    TrainIndex,
    format_examples,
    mark_sentence,
    rag_context,
    sample_per_reading,
    sample_same_char,
)
from polyphone.inference import ChatModel
from polyphone.scoring import parse_reading, scores, strict_reading

PROMPT = "请根据句意写出【】中单字的普通话拼音。只输出一个拼音音节，声调用数字1到5表示，轻声用5，ü写作u:。\n"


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
    parser.add_argument("--split", choices=("pilot", "dev", "test"), default="pilot")
    parser.add_argument("--pilot-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-dir", type=Path, default=Path("external/g2pM/data"))
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--neutral-tone-prompt", action="store_true")
    variants.add_argument("--few-shot", action="store_true", help="Include three demonstrations (default: zero-shot)")
    variants.add_argument(
        "--random-examples",
        choices=("per-reading", "same-char"),
        help="Sample same-character train examples into <RAG>: up to k per CC-CEDICT reading, or k total from the character bucket",
    )
    parser.add_argument("--examples-k", type=int, default=5,
                        help="Max examples per CC-CEDICT reading (per-reading) or total from the character bucket (same-char)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and shuffling examples")
    parser.add_argument("--cedict", type=Path, help="CC-CEDICT v1 file (adds dictionary definitions to <RAG> unless --no-dict-context)")
    parser.add_argument("--no-dict-context", action="store_true",
                        help="Omit CC-CEDICT definitions from <RAG> (e.g. keep only per-reading example sentences)")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    if args.examples_k < 1:
        parser.error("--examples-k must be positive")
    if args.random_examples == "per-reading" and not args.cedict:
        parser.error("--random-examples per-reading requires --cedict")
    if args.no_dict_context and not args.cedict:
        parser.error("--no-dict-context requires --cedict")
    include_dict = bool(args.cedict) and not args.no_dict_context
    dictionary = load_cedict(args.cedict) if args.cedict else {}
    if args.cedict and not dictionary:
        parser.error("CC-CEDICT contains no single-character readings")
    prompt = NEUTRAL_PROMPT if args.neutral_tone_prompt else PROMPT
    train = load(args.train_dir, "train")
    train_index = TrainIndex.from_rows(train)
    if args.few_shot:
        prompt += format_examples([train_index.examples[line - 1] for line in FEW_SHOT_TRAIN_LINES])
    rag_slot = "{rag_context}" if (include_dict or args.random_examples) else ""
    query = "{marked_sentence}" if args.neutral_tone_prompt else "句子：{marked_sentence}\n答案："
    template = prompt + rag_slot + query
    # To reduce memory use, make cpp_data.load return a dataset that reads rows
    # on demand and batch it with a DataLoader here. Keep eval in input order
    # so prediction indices match the split, and enable shuffling for training.
    data_dir = args.pilot_dir if args.split == "pilot" else args.train_dir
    rows = load(data_dir, args.split)[:args.limit]
    counts = reading_counts(train)
    hard = hard_characters(counts)
    majority = {ch: c.most_common(1)[0][0] for ch, c in counts.items()}
    rng = random.Random(args.seed) if args.random_examples else None
    model = ChatModel(args.model, args.revision)
    records = []
    inference_seconds = 0.0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            prompts = []
            batch_examples = []
            for sentence, position, char, _ in batch:
                marked = mark_sentence(sentence, position, char)
                readings = dictionary.get(char)
                if args.random_examples == "per-reading":
                    examples = sample_per_reading(train_index, char, readings, sentence, rng, args.examples_k)
                elif args.random_examples == "same-char":
                    examples = sample_same_char(train_index, char, sentence, rng, args.examples_k)
                else:
                    examples = None
                batch_examples.append(examples)
                prompts.append(template.format(
                    marked_sentence=marked,
                    rag_context=rag_context(char, readings if include_dict else None, examples),
                ))
            raws, prompt_tokens, elapsed = model.generate_batch(prompts)
            inference_seconds += elapsed
            for offset, (row, raw, n_tokens, examples) in enumerate(
                zip(batch, raws, prompt_tokens, batch_examples, strict=True)
            ):
                sentence, position, char, gold = row
                record = dict(index=start + offset, sentence=sentence, position=position,
                              char=char, gold=gold, hard=char in hard,
                              text_disjoint=sentence not in train_index.sentences,
                              raw=raw, prediction=parse_reading(raw),
                              strict_prediction=strict_reading(raw), option_logits=None,
                              majority=majority.get(char), prompt=prompts[offset],
                              prompt_tokens=n_tokens)
                if args.cedict:
                    record["dictionary_readings"] = sorted(dictionary.get(char, {}))
                if args.random_examples:
                    example_readings = [ex.label for ex in examples]
                    record["example_train_lines"] = [ex.line for ex in examples]
                    record["example_readings"] = example_readings
                    record["example_count"] = len(examples)
                    record["gold_in_examples"] = gold in example_readings
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
    summary = dict(split=args.split, model=args.model, revision=model.revision, prompt=prompt, prompt_template=template,
                   batch_size=args.batch_size, max_new_tokens=model.max_new_tokens, do_sample=model.do_sample,
                   enable_thinking=model.enable_thinking, model_scores=scores(records, "prediction"),
                   strict_scores=scores(records, "strict_prediction"),
                   majority_scores=scores(records, "majority"),
                   prompt_tokens=_count_stats([r["prompt_tokens"] for r in records]),
                   inference_seconds=inference_seconds,
                   seconds_per_query=inference_seconds / len(records) if records else None)
    if args.few_shot:
        summary["few_shot_train_lines"] = FEW_SHOT_TRAIN_LINES
    if args.cedict:
        summary.update(dictionary=str(args.cedict), dictionary_sha256=hashlib.sha256(args.cedict.read_bytes()).hexdigest(),
                       dict_in_prompt=include_dict,
                       retrieved=sum(bool(r["dictionary_readings"]) for r in records),
                       gold_retrieved=sum(r["gold"] in r["dictionary_readings"] for r in records))
    if args.random_examples:
        example_counts = [r["example_count"] for r in records]
        hits = sum(r["gold_in_examples"] for r in records)
        summary.update(
            random_examples=args.random_examples,
            examples_k=args.examples_k,
            seed=args.seed,
            example_counts={**_count_stats(example_counts), "zero": sum(c == 0 for c in example_counts)},
            gold_in_examples=dict(hits=hits, total=len(records), rate=hits / len(records) if records else None),
        )
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
