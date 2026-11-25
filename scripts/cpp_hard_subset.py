"""Size the 'ambiguous' CPP subset: chars whose non-majority readings make up >= a threshold share of train."""
import sys
from pathlib import Path

from polyphone.cpp_data import hard_characters, load, reading_counts


def main(data_dir):
    data_dir = Path(data_dir)
    readings = reading_counts(load(data_dir, "train"))
    test = load(data_dir, "test")
    for percent in (5, 10, 20):
        hard = hard_characters(readings, percent)
        rows = [r for r in test if r[2] in hard]
        maj = sum(readings[r[2]].most_common(1)[0][0] == r[3] for r in rows)
        print(f"minority share >= {percent}%: {len(hard)} chars, test n={len(rows)}, "
              f"majority baseline acc={maj / len(rows):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
