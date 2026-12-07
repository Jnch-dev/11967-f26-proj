"""Canonical token-ID prefix trie and teacher-forced edge log-prob mapping for candidate readings."""
from dataclasses import dataclass
import math
from typing import Sequence

from polyphone.candidates import candidate_token_ids


def _decode_tokens(tokenizer, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
    if not token_ids:
        return ""
    try:
        return tokenizer.decode(list(token_ids), skip_special_tokens=skip_special_tokens)
    except TypeError:
        return tokenizer.decode(list(token_ids))


@dataclass(frozen=True)
class CandidateTrie:
    """Canonical token-ID prefix trie for one character's candidate readings (including EOS)."""

    readings: tuple[str, ...]
    eos_token_id: int
    reading_to_tokens: dict[str, tuple[int, ...]]
    seq_to_reading: dict[tuple[int, ...], str]
    children: dict[tuple[int, ...], tuple[int, ...]]
    prefix_readings: dict[tuple[int, ...], tuple[str, ...]]
    edge_readings: dict[tuple[tuple[int, ...], int], tuple[str, ...]]
    tone_steps: frozenset[tuple[int, ...]]
    tone_positions: frozenset[tuple[int, ...]]
    text_to_prefix: dict[str, tuple[int, ...]]
    max_depth: int

    @classmethod
    def from_token_sequences(
        cls,
        reading_to_token_ids: dict[str, Sequence[int]],
        *,
        prefix_texts: dict[tuple[int, ...], str] | None = None,
    ) -> "CandidateTrie":
        if not reading_to_token_ids:
            raise ValueError("CandidateTrie requires at least one candidate reading")

        ordered_readings = tuple(sorted(reading_to_token_ids))
        reading_to_tokens: dict[str, tuple[int, ...]] = {}
        seq_to_reading: dict[tuple[int, ...], str] = {}
        eos_ids = set()

        for reading in ordered_readings:
            seq = tuple(int(tok) for tok in reading_to_token_ids[reading])
            if len(seq) < 2:
                raise ValueError(
                    f"Candidate {reading!r} must have at least 1 reading token plus EOS, got {seq}"
                )
            eos_id = seq[-1]
            if eos_id in seq[:-1]:
                raise ValueError(f"EOS token {eos_id} appears before end of sequence for {reading!r}")
            if seq in seq_to_reading:
                other = seq_to_reading[seq]
                raise ValueError(
                    f"Distinct candidates {other!r} and {reading!r} share identical token IDs {seq}"
                )
            eos_ids.add(eos_id)
            reading_to_tokens[reading] = seq
            seq_to_reading[seq] = reading

        if len(eos_ids) != 1:
            raise ValueError(f"All candidates must share one EOS token ID, got {sorted(eos_ids)}")
        eos_token_id = next(iter(eos_ids))

        children_sets: dict[tuple[int, ...], list[int]] = {}
        prefix_map: dict[tuple[int, ...], list[str]] = {}
        edge_map: dict[tuple[tuple[int, ...], int], list[str]] = {}

        for reading in ordered_readings:
            seq = reading_to_tokens[reading]
            for depth in range(len(seq)):
                prefix = seq[:depth]
                nxt = seq[depth]
                prefix_map.setdefault(prefix, []).append(reading)
                edge_key = (prefix, nxt)
                if edge_key not in edge_map:
                    children_sets.setdefault(prefix, []).append(nxt)
                    edge_map[edge_key] = []
                edge_map[edge_key].append(reading)

        # Order children at each prefix by the earliest canonical reading under each child edge.
        children = {
            prefix: tuple(sorted(nxt_list, key=lambda nxt: edge_map[(prefix, nxt)][0]))
            for prefix, nxt_list in children_sets.items()
        }
        prefix_readings = {prefix: tuple(r_list) for prefix, r_list in prefix_map.items()}
        edge_readings = {key: tuple(r_list) for key, r_list in edge_map.items()}

        # A branching prefix is a pure tone step iff all compatible readings share one syllable.
        tone_steps = frozenset(
            prefix
            for prefix, nxt_tuple in children.items()
            if len(nxt_tuple) > 1 and len({r[:-1] for r in prefix_readings[prefix]}) == 1
        )
        # In unconstrained full-vocab decoding, even a single-tone syllable node (e.g. "xing" -> "2")
        # competes against other tone digits in the 248k vocab once the syllable is spelled.
        tone_positions = frozenset(
            prefix
            for prefix in children
            if len({r[:-1] for r in prefix_readings[prefix]}) == 1
            and all(len(reading_to_tokens[r]) == len(prefix) + 2 for r in prefix_readings[prefix])
        )
        text_to_prefix: dict[str, tuple[int, ...]] = {}
        if prefix_texts is not None:
            for prefix in sorted(children, key=lambda p: (len(p), prefix_readings[p][0])):
                if prefix in prefix_texts:
                    text_to_prefix.setdefault(prefix_texts[prefix], prefix)
        max_depth = max(len(seq) for seq in reading_to_tokens.values())

        return cls(
            readings=ordered_readings,
            eos_token_id=eos_token_id,
            reading_to_tokens=reading_to_tokens,
            seq_to_reading=seq_to_reading,
            children=children,
            prefix_readings=prefix_readings,
            edge_readings=edge_readings,
            tone_steps=tone_steps,
            tone_positions=tone_positions,
            text_to_prefix=text_to_prefix,
            max_depth=max_depth,
        )

    @classmethod
    def from_tokenizer(cls, candidates: Sequence[str], tokenizer) -> "CandidateTrie":
        mapping = {reading: candidate_token_ids(tokenizer, reading) for reading in candidates}
        prefix_texts = None
        if hasattr(tokenizer, "decode"):
            prefix_texts = {}
            for seq in mapping.values():
                for depth in range(len(seq)):
                    prefix = tuple(int(tok) for tok in seq[:depth])
                    if prefix not in prefix_texts:
                        prefix_texts[prefix] = _decode_tokens(tokenizer, prefix)
        return cls.from_token_sequences(mapping, prefix_texts=prefix_texts)

    def is_complete(self, seq: tuple[int, ...]) -> bool:
        return bool(seq) and seq[-1] == self.eos_token_id


def extract_edge_vocab_logprobs(
    trie: CandidateTrie,
    option_token_ids: dict[str, Sequence[int]],
    option_token_logprobs: dict[str, Sequence[float]],
) -> dict[tuple[tuple[int, ...], int], float]:
    """Map every trie edge (prefix, next_token_id) to its teacher-forced vocab log-probability."""
    if set(option_token_ids) != set(trie.readings) or set(option_token_logprobs) != set(trie.readings):
        raise ValueError("option_token_ids and option_token_logprobs keys must match trie readings")
    edge_logprobs: dict[tuple[tuple[int, ...], int], float] = {}
    for reading in trie.readings:
        ids = tuple(int(t) for t in option_token_ids[reading])
        if ids != trie.reading_to_tokens[reading]:
            raise ValueError(f"Token ID mismatch for candidate {reading!r}")
        logps = option_token_logprobs[reading]
        if len(logps) != len(ids):
            raise ValueError(
                f"Candidate {reading!r} has {len(logps)} token logprobs for {len(ids)} token IDs"
            )
        for depth, (tok, lp) in enumerate(zip(ids, logps, strict=True)):
            val = float(lp)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite token logprob for {reading!r} at step {depth}")
            key = (ids[:depth], tok)
            if key not in edge_logprobs:
                edge_logprobs[key] = val
    return edge_logprobs
