"""Exact-character retrieval from MDBG's CC-CEDICT v1 export."""
import gzip
import re

from polyphone.scoring import strict_reading


def load_cedict(path):
    entries = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            trad, simp, content = line.rstrip().split(" ", 2)
            if len(simp) != 1 and len(trad) != 1:
                continue
            match = re.fullmatch(r"\[([^\]]+)\] /(.+)/", content)
            if not match:
                raise ValueError(f"Invalid CC-CEDICT v1 entry: {line}")
            reading = strict_reading(match[1])
            if reading:
                for char in {trad, simp}:
                    if len(char) == 1:
                        senses = entries.setdefault(char, {}).setdefault(reading, [])
                        for sense in match[2].split("/"):
                            if sense not in senses:
                                senses.append(sense)
    return entries


def dictionary_lines(char, readings):
    if not readings:
        return []
    lines = [f"词典参考（{char}）："]
    lines.extend(f"{pinyin} — {'; '.join(senses)}" for pinyin, senses in sorted(readings.items()))
    return lines


def dictionary_context(char, readings):
    lines = dictionary_lines(char, readings)
    return "\n".join(["<RAG>", *lines, "</RAG>"]) + "\n" if lines else ""
