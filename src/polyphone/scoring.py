"""Strict and normalized tone scoring in CPP spelling."""
import re
import statistics
import unicodedata


def strict_reading(text):
    label = text.strip().lower().replace("ü", "u:").replace("v", "u:")
    return label if re.fullmatch(r"(?:u:|[a-z])+[1-5]", label) else None


TONE_MARKS = {"\u0304": "1", "\u0301": "2", "\u030c": "3", "\u0300": "4"}


def parse_reading(text):
    """Accept a single explicit tone, including a matching mark and digit."""
    base = []
    tone = None
    for ch in unicodedata.normalize("NFD", text.strip().lower()):
        if ch in TONE_MARKS:
            if tone or not base or base[-1] not in "aeioumn\u0308\u0302":
                return None
            tone = TONE_MARKS[ch]
        else:
            base.append(ch)
    label = unicodedata.normalize("NFC", "".join(base))
    if tone:
        if label[-1:] in ("1", "2", "3", "4", "5"):
            if label[-1] != tone:
                return None
        else:
            label += tone
    return strict_reading(label)


def _eval_slices(records):
    slices = [
        ("overall", records),
        ("hard", [r for r in records if r["hard"]]),
        ("non_majority", [r for r in records if r.get("majority") is not None and r["gold"] != r["majority"]]),
    ]
    if any("text_disjoint" in r for r in records):
        slices.append(("text_disjoint", [r for r in records if r.get("text_disjoint")]))
    return slices


def scores(records, field):
    result = {}
    for name, rows in _eval_slices(records):
        correct = sum(r[field] == r["gold"] for r in rows)
        invalid = sum(r[field] is None for r in rows)
        result[name] = dict(correct=correct, total=len(rows),
                            accuracy=correct / len(rows) if rows else None,
                            invalid=invalid, invalid_rate=invalid / len(rows) if rows else None)
    return result


def error_audit(records, field="prediction"):
    """Break down errors into tone-only, syllable, majority-regression, and neutral-tone counts."""
    result = {}
    for name, rows in _eval_slices(records):
        total = len(rows)
        correct = 0
        invalid = 0
        tone_only = 0
        syllable = 0
        majority_reg = 0
        neutral_tone = 0
        for r in rows:
            pred = r[field]
            gold = r["gold"]
            if pred == gold:
                correct += 1
                continue
            if pred is None:
                invalid += 1
            elif pred[:-1] == gold[:-1]:
                tone_only += 1
            else:
                syllable += 1
            if r.get("majority") is not None and gold != r["majority"] and pred == r["majority"]:
                majority_reg += 1
            if gold.endswith("5") or (pred is not None and pred.endswith("5")):
                neutral_tone += 1
        errors = total - correct
        result[name] = dict(
            total=total,
            correct=correct,
            errors=errors,
            invalid=invalid,
            tone_only_errors=tone_only,
            syllable_errors=syllable,
            majority_regressions=majority_reg,
            neutral_tone_errors=neutral_tone,
            tone_correction_ceiling=(correct + tone_only) / total if total else None,
        )
    return result


def candidate_coverage(records):
    """Summarize candidate-set coverage and candidate-set sizes across evaluated records."""
    total = len(records)
    if not total:
        return dict(total=0, covered=0, coverage_rate=None, single_candidate=0,
                    size_stats=dict(min=None, mean=None, median=None, max=None))
    covered = sum(r["gold"] in r["candidates"] for r in records)
    sizes = [len(r["candidates"]) for r in records]
    return dict(
        total=total,
        covered=covered,
        coverage_rate=covered / total,
        single_candidate=sum(size == 1 for size in sizes),
        size_stats=dict(
            min=min(sizes),
            mean=statistics.mean(sizes),
            median=statistics.median(sizes),
            max=max(sizes),
        ),
    )
