"""Shared CPP split and training-label statistics."""
import collections

MARK = "▁"


def load(data_dir, split):
    sents = (data_dir / f"{split}.sent").read_text(encoding="utf-8").splitlines()
    labels = (data_dir / f"{split}.lb").read_text(encoding="utf-8").splitlines()
    if len(sents) != len(labels):
        raise ValueError(f"{split} has {len(sents)} sentences and {len(labels)} labels")
    rows = []
    for line, (sentence, label) in enumerate(zip(sents, labels), 1):
        parts = sentence.split(MARK)
        if len(parts) != 3 or len(parts[1]) != 1:
            raise ValueError(f"{split}.sent line {line} must mark exactly one character")
        before, char, after = parts
        rows.append((before + char + after, len(before), char, label.strip()))
    return rows


def reading_counts(rows):
    counts = collections.defaultdict(collections.Counter)
    for _, _, char, label in rows:
        counts[char][label] += 1
    return counts


def hard_characters(readings, percent=10):
    """Include the exact threshold boundary using integer arithmetic."""
    return {char for char, counts in readings.items()
            if 100 * (counts.total() - max(counts.values())) >= percent * counts.total()}


def held_out_indices(rows, training_rows):
    """Keep dev indices whose marked occurrence is absent from the pilot."""
    used = {row[:3] for row in training_rows}
    return [i for i, row in enumerate(rows) if row[:3] not in used]
