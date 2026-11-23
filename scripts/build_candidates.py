# Build the candidate set: for each of CPP's 623 target characters, the readings a model may choose from.
#
# Output
#   data/candidates.json (set with --out): a JSON object that maps each target character
#   to its list of candidate readings, written in CPP's label format:
#       {"了": ["le5", "liao3", "liao4"], "女": ["nu:3", "nu:4", "ru3"], ...}
#   Each list starts with pypinyin's readings in pypinyin's order (most common first),
#   followed by any readings seen only in train, most frequent first.
#   The lists are not shown to the model in the no-hint baseline. They are used for dataset stats,
#   for error analysis (is a wrong answer another real reading of the character, or not a reading of it at all?),
#   and as the fixed set of answers whose scores JitRL adjusts.
#
#   stdout: a report, not saved. It shows candidate-set sizes, the readings added from train,
#   and how many dev/test gold readings are missing from their character's list.
#
# Why a dictionary
#   286 of the 623 characters show only one reading in the train split.
#   If candidates come only from train, those examples become free points and the baseline looks inflated.
#
# How
#   1. Get each character's full list of readings from pypinyin
#      (heteronym=True, Style.TONE3, neutral_tone_with_five=True, so the neutral tone is written le5 as in CPP).
#   2. Convert ü to CPP's spelling: pypinyin writes "v" (lv4, nve4), CPP writes "u:" (lu:4, nu:e4).
#   3. Add any readings seen in train that the dictionary lacks.
#   Only train readings are added. Dev/test labels are used only for the coverage report, never to build the lists.
#
# Usage: python scripts/build_candidates.py [--data-dir external/g2pM/data] [--out data/candidates.json]
import argparse
import collections
import json
import re
from pathlib import Path

from pypinyin import Style, pinyin

MARK = "▁"
LABEL_RE = re.compile(r"^[a-z:]+[1-5]$")


def load(data_dir, split):
    """Return (target char, gold reading) pairs for one CPP split."""
    sents = (data_dir / f"{split}.sent").read_text(encoding="utf-8").splitlines()
    labels = (data_dir / f"{split}.lb").read_text(encoding="utf-8").splitlines()
    assert len(sents) == len(labels), (split, len(sents), len(labels))
    rows = []
    for s, lb in zip(sents, labels):
        i = s.index(MARK)
        assert s[i + 2] == MARK, s
        rows.append((s[i + 1], lb.strip()))
    return rows


def to_cpp(reading):
    """pypinyin TONE3 -> CPP label spelling (ü: v -> u:)."""
    return reading.replace("v", "u:")


def dict_readings(char):
    """All readings pypinyin lists for a single character, in its order (most common first), CPP spelling."""
    out = pinyin(char, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True, errors="ignore")
    seen = []
    for r in (out[0] if out else []):
        r = to_cpp(r)
        if r not in seen:
            seen.append(r)
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("external/g2pM/data"))
    ap.add_argument("--out", type=Path, default=Path("data/candidates.json"))
    ap.add_argument("--eval-splits", nargs="+", default=["dev", "test"])
    args = ap.parse_args()

    train = load(args.data_dir, "train")
    train_counts = collections.defaultdict(collections.Counter)
    for ch, lb in train:
        train_counts[ch][lb] += 1

    bad = sorted({lb for _, lb in train if not LABEL_RE.match(lb)})
    assert not bad, f"unexpected CPP label format: {bad[:10]}"

    candidates = {}
    from_dict = {}
    train_only = {}  # char -> readings seen in train that the dictionary lacks
    for ch in sorted(train_counts):
        d = dict_readings(ch)
        from_dict[ch] = d
        # Dictionary order first, then train-only readings by train frequency.
        extra = [r for r, _ in train_counts[ch].most_common() if r not in d]
        if extra:
            train_only[ch] = extra
        candidates[ch] = d + extra

    # --- Report: what the dictionary contributes ---
    n_chars = len(candidates)
    one_in_train = sum(1 for c in train_counts.values() if len(c) == 1)
    one_cand = [ch for ch, c in candidates.items() if len(c) == 1]
    no_dict = [ch for ch, d in from_dict.items() if not d]
    sizes = [len(c) for c in candidates.values()]
    print(f"characters: {n_chars}")
    print(f"  one reading seen in train: {one_in_train}")
    print(f"  one candidate after merge: {len(one_cand)} {''.join(one_cand)}")
    print(f"  no pypinyin entry:         {len(no_dict)} {''.join(no_dict)}")
    print(f"candidates per char: mean {sum(sizes) / n_chars:.2f}  max {max(sizes)}  "
          f"distribution {dict(sorted(collections.Counter(sizes).items()))}")
    unseen = sum(1 for ch, d in from_dict.items() for r in d if r not in train_counts[ch])
    print(f"dictionary readings never seen in train: {unseen} of {sum(len(d) for d in from_dict.values())}")

    n_extra = sum(len(v) for v in train_only.values())
    n_extra_ex = sum(train_counts[ch][r] for ch, rs in train_only.items() for r in rs)
    print(f"train readings missing from dictionary (added): {n_extra} readings on {len(train_only)} chars, "
          f"{n_extra_ex} train examples")
    for ch, rs in sorted(train_only.items(), key=lambda kv: -sum(train_counts[kv[0]][r] for r in kv[1])):
        print(f"  {ch} dict={from_dict[ch]} added={[(r, train_counts[ch][r]) for r in rs]}")

    # --- Report: gold coverage on held-out splits ---
    for split in args.eval_splits:
        rows = load(args.data_dir, split)
        unknown_char = [(ch, lb) for ch, lb in rows if ch not in candidates]
        missing = [(ch, lb) for ch, lb in rows if ch in candidates and lb not in candidates[ch]]
        print(f"{split}: n={len(rows)}  gold not in candidates: {len(missing)} ({len(missing) / len(rows):.3%})  "
              f"target char not in train: {len(unknown_char)}")
        for (ch, lb), n in collections.Counter(missing + unknown_char).most_common(20):
            print(f"  {ch} gold={lb} x{n}  candidates={candidates.get(ch)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(candidates, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({n_chars} chars)")


if __name__ == "__main__":
    main()
