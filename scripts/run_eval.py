"""Evaluate marked-character pronunciation on a CPP split."""
import argparse
import json
from pathlib import Path

from cpp_data import hard_characters, load, reading_counts
from polyphone.inference import ChatModel
from polyphone.scoring import parse_reading, scores, strict_reading

PROMPT = "请根据句意写出【】中单字的普通话拼音。只输出一个拼音音节，声调用数字1到5表示，轻声用5，ü写作u:。\n"


NEUTRAL_PROMPT = (
    "请根据句意写出【】中单字的普通话拼音。先判断这个字在句中是否读轻声。"
    "如果读轻声，在拼音末尾写数字5；如果读一、二、三、四声，分别写数字1、2、3、4。"
    "只输出一个带声调数字的拼音音节，ü写作u:。\n"
)


FEW_SHOTS = (
    ("我下班后去银【行】取钱。", "hang2"),
    ("你把钥匙放在哪儿【了】？", "le5"),
    ("我想买一件【绿】色的外套。", "lu:4"),
)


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
    variants.add_argument("--few-shot", action="store_true")
    args = parser.parse_args()
    prompt = NEUTRAL_PROMPT if args.neutral_tone_prompt else PROMPT
    if args.few_shot:
        prompt += "".join(f"句子：{s}\n答案：{label}\n" for s, label in FEW_SHOTS) + "句子："
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    # To reduce memory use, make cpp_data.load return a dataset that reads rows
    # on demand and batch it with a DataLoader here. Keep eval in input order
    # so prediction indices match the split, and enable shuffling for training.
    data_dir = args.pilot_dir if args.split == "pilot" else args.train_dir
    rows = load(data_dir, args.split)[:args.limit]
    counts = reading_counts(load(args.train_dir, "train"))
    hard = hard_characters(counts)
    majority = {ch: c.most_common(1)[0][0] for ch, c in counts.items()}
    model = ChatModel(args.model, args.revision)
    records = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            prompts = [prompt + s[:i] + "【" + ch + "】" + s[i+1:] for s, i, ch, _ in batch]
            if args.few_shot:
                prompts = [p + "\n答案：" for p in prompts]
            for offset, (row, raw) in enumerate(zip(batch, model.generate(prompts), strict=True)):
                sentence, position, char, gold = row
                record = dict(index=start + offset, sentence=sentence, position=position,
                              char=char, gold=gold, hard=char in hard, raw=raw,
                              prediction=parse_reading(raw), strict_prediction=strict_reading(raw),
                              option_logits=None, majority=majority.get(char))
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
    summary = dict(split=args.split, model=args.model, revision=model.revision, prompt=prompt,
                   batch_size=args.batch_size, max_new_tokens=model.max_new_tokens, do_sample=model.do_sample,
                   enable_thinking=model.enable_thinking, model_scores=scores(records, "prediction"),
                   strict_scores=scores(records, "strict_prediction"),
                   majority_scores=scores(records, "majority"))
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
