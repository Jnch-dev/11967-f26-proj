"""Size the 'ambiguous' CPP subset: chars whose non-majority readings make up >= a threshold share of train."""
import collections
import sys
from pathlib import Path

from cpp_stats import load


def main(data_dir):
    data_dir = Path(data_dir)
    readings = collections.defaultdict(collections.Counter)
    for _, _, ch, lb in load(data_dir, "train"):
        readings[ch][lb] += 1
    test = load(data_dir, "test")
    for thr in (0.05, 0.10, 0.20):
        hard = {ch for ch, c in readings.items()
                if 1 - c.most_common(1)[0][1] / sum(c.values()) >= thr}
        rows = [r for r in test if r[2] in hard]
        maj = sum(readings[r[2]].most_common(1)[0][0] == r[3] for r in rows)
        print(f"minority share >= {thr:.0%}: {len(hard)} chars, test n={len(rows)}, "
              f"majority baseline acc={maj / len(rows):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
