"""Evaluate frozen semantic retrieval quality (hit@k, MRR) without running an LLM."""
import argparse
import json
import time
from pathlib import Path

from polyphone.cpp_data import hard_characters, load, reading_counts
from polyphone.examples import TrainIndex
from polyphone.retrieval import (
    POOLING_MODES,
    FrozenEncoder,
    SemanticRetriever,
    load_or_build_train_vectors,
    retrieval_metrics,
)


def _parse_ks(raw):
    ks = tuple(sorted({int(part.strip()) for part in raw.split(",") if part.strip()}))
    if not ks or any(k < 1 for k in ks):
        raise argparse.ArgumentTypeError("--ks must be a comma-separated list of positive integers")
    return ks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("pilot", "dev", "test"), default="dev")
    parser.add_argument("--pilot-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-dir", type=Path, default=Path("external/g2pM/data"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--pooling", choices=POOLING_MODES, default=None)
    parser.add_argument(
        "--mark-target",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Wrap the target character in 【】 before encoding (inherits from cache if omitted)",
    )
    parser.add_argument("--query-instruction", default=None, help="Optional query instruction prefix")
    parser.add_argument("--cache", type=Path, help="Train vector cache (.npz); loads if present, saves if missing")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ks", type=_parse_ks, default=(1, 5, 20), help="Comma-separated k values for hit@k")
    parser.add_argument("--out-dir", type=Path, help="Optional directory for retrieval.jsonl and summary.json")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")

    train_rows = load(args.train_dir, "train")
    train_index = TrainIndex.from_rows(train_rows)
    data_dir = args.pilot_dir if args.split == "pilot" else args.train_dir
    rows = load(data_dir, args.split)[:args.limit]
    counts = reading_counts(train_rows)
    hard = hard_characters(counts)
    majority = {ch: c.most_common(1)[0][0] for ch, c in counts.items()}

    try:
        encoder, train_vectors, cache_meta, cache_hit, encode_train_seconds = load_or_build_train_vectors(
            train_index,
            cache_path=args.cache,
            model=args.model,
            revision=args.revision,
            pooling=args.pooling,
            mark_target=args.mark_target,
            query_instruction=args.query_instruction,
            batch_size=args.batch_size,
            encoder_cls=FrozenEncoder,
        )
    except ValueError as exc:
        parser.error(str(exc))

    try:
        query_vectors, encode_query_seconds = encoder.encode_rows(
            rows, batch_size=args.batch_size, is_query=True
        )
    finally:
        encoder.close()

    retriever = SemanticRetriever(train_index, train_vectors)
    max_k = max(args.ks)
    t0 = time.perf_counter()
    records = []
    for index, (row, qvec) in enumerate(zip(rows, query_vectors, strict=True)):
        sentence, position, char, gold = row
        retrieved = retriever.retrieve(char, qvec, sentence, k=max_k)
        records.append(dict(
            index=index,
            sentence=sentence,
            position=position,
            char=char,
            gold=gold,
            hard=char in hard,
            majority=majority.get(char),
            text_disjoint=sentence not in train_index.sentences,
            example_train_lines=[item.example.line for item in retrieved],
            example_readings=[item.example.label for item in retrieved],
            example_scores=[item.score for item in retrieved],
            example_count=len(retrieved),
        ))
    retrieval_seconds = time.perf_counter() - t0

    summary = dict(
        split=args.split,
        num_queries=len(records),
        model=cache_meta["model"],
        revision=cache_meta["revision"],
        pooling=cache_meta["pooling"],
        mark_target=cache_meta["mark_target"],
        query_instruction=args.query_instruction,
        cache=str(args.cache) if args.cache else None,
        cache_hit=cache_hit,
        ks=list(args.ks),
        metrics=retrieval_metrics(records, ks=args.ks),
        encode_train_seconds=encode_train_seconds,
        encode_query_seconds=encode_query_seconds,
        retrieval_seconds=retrieval_seconds,
    )
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (args.out_dir / "retrieval.jsonl").open("x", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        (args.out_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
