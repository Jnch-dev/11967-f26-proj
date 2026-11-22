"""Summarize the CPP polyphone dataset: split sizes, sentence lengths, label distribution."""
import collections
import statistics
import sys
from pathlib import Path

MARK = "▁"


def load(data_dir, split):
    sents = (data_dir / f"{split}.sent").read_text(encoding="utf-8").splitlines()
    labels = (data_dir / f"{split}.lb").read_text(encoding="utf-8").splitlines()
    assert len(sents) == len(labels), (split, len(sents), len(labels))
    rows = []
    for s, lb in zip(sents, labels):
        i = s.index(MARK)
        char = s[i + 1]
        assert s[i + 2] == MARK, s
        rows.append((s.replace(MARK, ""), i, char, lb.strip()))
    return rows


def main(data_dir):
    data_dir = Path(data_dir)
    readings = collections.defaultdict(collections.Counter)
    for split in ("train", "dev", "test"):
        rows = load(data_dir, split)
        lens = [len(r[0]) for r in rows]
        print(f"{split}: n={len(rows)}  len mean={statistics.mean(lens):.1f} "
              f"median={statistics.median(lens)} max={max(lens)}  chars={len({r[2] for r in rows})}")
        if split == "train":
            for r in rows:
                readings[r[2]][r[3]] += 1
            for r in rows[:3]:
                print("  e.g.", r)
    total = sum(sum(c.values()) for c in readings.values())
    majority = sum(c.most_common(1)[0][1] for c in readings.values())
    print(f"train majority-reading accuracy: {majority / total:.4f}")
    multi = sum(1 for c in readings.values() if len(c) > 1)
    print(f"chars with >1 reading observed in train: {multi}/{len(readings)}")
    top = collections.Counter({ch: sum(c.values()) for ch, c in readings.items()}).most_common(15)
    for ch, n in top:
        print(f"  {ch} {n} {dict(readings[ch].most_common(4))}")
    labels = collections.Counter(lb for c in readings.values() for lb in c)
    print("sample label strings:", list(labels)[:10])


if __name__ == "__main__":
    main(sys.argv[1])
