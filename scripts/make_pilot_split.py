"""Build a fixed 500-example CPP pilot from dev, aiming for 250 hard examples."""

import argparse
import random
from pathlib import Path

from polyphone.cpp_data import MARK, hard_characters, load, reading_counts

PILOT_SIZE = 500
SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("external/g2pM/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=("pilot", "pilot_val"), default="pilot",
                        help="Output filename stem")
    args = parser.parse_args()

    try:
        dev = load(args.data_dir, "dev")
        if len(dev) < PILOT_SIZE:
            parser.error(f"need at least {PILOT_SIZE} dev examples, found {len(dev)}")
        train = load(args.data_dir, "train")
    except OSError as exc:
        parser.error(str(exc))

    hard_chars = hard_characters(reading_counts(train))

    hard = []
    other = []
    for index, (_, _, char, _) in enumerate(dev):
        (hard if char in hard_chars else other).append(index)

    # Fill any shortage in either group from the other group.
    hard_count = min(len(hard), max(PILOT_SIZE // 2, PILOT_SIZE - len(other)))
    rng = random.Random(args.seed)
    selected = rng.sample(hard, hard_count) + rng.sample(other, PILOT_SIZE - hard_count)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / f"{args.split}.sent").open("w", encoding="utf-8") as sentences, (
        args.out_dir / f"{args.split}.lb"
    ).open("w", encoding="utf-8") as labels:
        for index in sorted(selected):
            sentence, position, char, label = dev[index]
            sentences.write(f"{sentence[:position]}{MARK}{char}{MARK}{sentence[position + 1:]}\n")
            labels.write(f"{label}\n")

    print(f"Wrote {PILOT_SIZE} examples ({hard_count} hard) to {args.out_dir}/{args.split}.sent and {args.split}.lb (seed {args.seed})")


if __name__ == "__main__":
    main()
