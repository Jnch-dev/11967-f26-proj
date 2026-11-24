"""Evaluate marked-character pronunciation on a CPP split."""
import argparse
import hashlib
import json
from pathlib import Path

from cpp_data import hard_characters, load, reading_counts
from polyphone.cedict import dictionary_context, load_cedict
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


def main():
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
    parser.add_argument("--cedict", type=Path, help="Add CC-CEDICT v1 definitions before the query")
    args = parser.parse_args()
    dictionary = load_cedict(args.cedict) if args.cedict else {}
    if args.cedict and not dictionary:
        parser.error("CC-CEDICT contains no single-character readings")
    prompt = NEUTRAL_PROMPT if args.neutral_tone_prompt else PROMPT
    train = load(args.train_dir, "train")
    if args.few_shot:
        for line in FEW_SHOT_TRAIN_LINES:
            sentence, i, char, label = train[line - 1]
            prompt += f"句子：{sentence[:i]}【{char}】{sentence[i+1:]}\n答案：{label}\n"
    context_slot = "{dictionary_context}" if args.cedict else ""
    query = "{marked_sentence}" if args.neutral_tone_prompt else "句子：{marked_sentence}\n答案："
    template = prompt + context_slot + query
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    # To reduce memory use, make cpp_data.load return a dataset that reads rows
    # on demand and batch it with a DataLoader here. Keep eval in input order
    # so prediction indices match the split, and enable shuffling for training.
    data_dir = args.pilot_dir if args.split == "pilot" else args.train_dir
    rows = load(data_dir, args.split)[:args.limit]
    counts = reading_counts(train)
    hard = hard_characters(counts)
    majority = {ch: c.most_common(1)[0][0] for ch, c in counts.items()}
    model = ChatModel(args.model, args.revision)
    records = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            prompts = []
            for sentence, position, char, _ in batch:
                marked = sentence[:position] + "【" + char + "】" + sentence[position+1:]
                prompts.append(template.format(marked_sentence=marked,
                                               dictionary_context=dictionary_context(char, dictionary.get(char))))
            for offset, (row, raw) in enumerate(zip(batch, model.generate(prompts), strict=True)):
                sentence, position, char, gold = row
                record = dict(index=start + offset, sentence=sentence, position=position,
                              char=char, gold=gold, hard=char in hard, raw=raw,
                              prediction=parse_reading(raw), strict_prediction=strict_reading(raw),
                              option_logits=None, majority=majority.get(char))
                record["prompt"] = prompts[offset]
                if args.cedict:
                    record["dictionary_readings"] = sorted(dictionary.get(char, {}))
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
    summary = dict(split=args.split, model=args.model, revision=model.revision, prompt=prompt, prompt_template=template,
                   batch_size=args.batch_size, max_new_tokens=model.max_new_tokens, do_sample=model.do_sample,
                   enable_thinking=model.enable_thinking, model_scores=scores(records, "prediction"),
                   strict_scores=scores(records, "strict_prediction"),
                   majority_scores=scores(records, "majority"))
    if args.few_shot:
        summary["few_shot_train_lines"] = FEW_SHOT_TRAIN_LINES
    if args.cedict:
        summary.update(dictionary=str(args.cedict), dictionary_sha256=hashlib.sha256(args.cedict.read_bytes()).hexdigest(),
                       retrieved=sum(bool(r["dictionary_readings"]) for r in records),
                       gold_retrieved=sum(r["gold"] in r["dictionary_readings"] for r in records))
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
