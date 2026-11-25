"""Training-example indexing, random sampling, and prompt formatting."""
import collections
from dataclasses import dataclass

from polyphone.cedict import dictionary_lines


PROMPT = "请根据句意写出【】中单字的普通话拼音。只输出一个拼音音节，声调用数字1到5表示，轻声用5，ü写作u:。\n"
QUERY = "句子：{marked_sentence}\n答案："


@dataclass(frozen=True)
class TrainExample:
    line: int
    sentence: str
    position: int
    char: str
    label: str


class TrainIndex:
    def __init__(self, examples, by_char, by_char_reading, sentences):
        self.examples = examples
        self.by_char = by_char
        self.by_char_reading = by_char_reading
        self.sentences = sentences

    @classmethod
    def from_rows(cls, rows):
        examples = []
        by_char = collections.defaultdict(list)
        by_char_reading = collections.defaultdict(list)
        sentences = set()
        for line, (sentence, position, char, label) in enumerate(rows, 1):
            example = TrainExample(line, sentence, position, char, label)
            examples.append(example)
            by_char[char].append(example)
            by_char_reading[(char, label)].append(example)
            sentences.add(sentence)
        return cls(tuple(examples), dict(by_char), dict(by_char_reading), frozenset(sentences))


def mark_sentence(sentence, position, char):
    return f"{sentence[:position]}【{char}】{sentence[position + 1:]}"


def eligible_examples(examples, query_sentence):
    return [ex for ex in examples if ex.sentence != query_sentence]


def sample_per_reading(index, char, dictionary_readings, query_sentence, rng, max_per_reading=5):
    """Sample up to max_per_reading train examples for each CC-CEDICT reading."""
    if not dictionary_readings or len(dictionary_readings) <= 1:
        return []
    selected = []
    for reading in sorted(dictionary_readings):
        pool = eligible_examples(index.by_char_reading.get((char, reading), ()), query_sentence)
        if pool:
            selected.extend(rng.sample(pool, min(max_per_reading, len(pool))))
    rng.shuffle(selected)
    return selected


def sample_same_char(index, char, query_sentence, rng, max_examples=5):
    """Sample up to max_examples train examples from the same-character eligible bucket."""
    pool = eligible_examples(index.by_char.get(char, ()), query_sentence)
    if not pool:
        return []
    return rng.sample(pool, min(max_examples, len(pool)))


def format_examples(examples):
    return "".join(
        f"句子：{mark_sentence(ex.sentence, ex.position, ex.char)}\n答案：{ex.label}\n"
        for ex in examples
    )


def optional_rag_context(char, readings=None, examples=None):
    """Format optional CC-CEDICT definitions and/or retrieved train examples inside <RAG>...</RAG>."""
    lines = []
    if readings:
        lines.extend(dictionary_lines(char, readings))
    if examples:
        lines.append(f"例句参考（{char}）：")
        lines.append(format_examples(examples).rstrip("\n"))
    if not lines:
        return ""
    return "\n".join(["<RAG>", *lines, "</RAG>"]) + "\n"
