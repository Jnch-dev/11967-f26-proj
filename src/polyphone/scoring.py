"""Strict and normalized tone scoring in CPP spelling."""
import re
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


def scores(records, field):
    result = {}
    for name, rows in (("overall", records), ("hard", [r for r in records if r["hard"]])):
        correct = sum(r[field] == r["gold"] for r in rows)
        invalid = sum(r[field] is None for r in rows)
        result[name] = dict(correct=correct, total=len(rows),
                            accuracy=correct / len(rows) if rows else None,
                            invalid=invalid, invalid_rate=invalid / len(rows) if rows else None)
    return result
