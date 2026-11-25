"""Build and save a normalized CPP train vector cache for frozen semantic retrieval."""
import argparse
import json
from pathlib import Path

from polyphone.cpp_data import load
from polyphone.examples import TrainIndex
from polyphone.retrieval import (
    DEFAULT_RETRIEVER_MODEL,
    POOLING_MODES,
    FrozenEncoder,
    build_cache_metadata,
    save_vector_cache,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("external/g2pM/data"))
    parser.add_argument("--model", default=DEFAULT_RETRIEVER_MODEL)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--pooling", choices=POOLING_MODES, default="target")
    parser.add_argument(
        "--mark-target",
        action="store_true",
        help="Wrap the target character in 【】 before encoding (e.g. for Qwen3-Embedding)",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True, help="Output .npz cache file")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing cache file")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.out.exists() and not args.overwrite:
        parser.error(f"{args.out} already exists (pass --overwrite to replace it)")

    train_rows = load(args.train_dir, "train")
    train_index = TrainIndex.from_rows(train_rows)
    encoder = FrozenEncoder(
        args.model,
        args.revision,
        args.pooling,
        mark_target=args.mark_target,
    )
    try:
        vectors, encode_seconds = encoder.encode_rows(
            train_index.examples, batch_size=args.batch_size, is_query=False
        )
        metadata = build_cache_metadata(
            train_index,
            vectors,
            model=args.model,
            revision=encoder.revision,
            pooling=args.pooling,
            mark_target=args.mark_target,
            encode_seconds=encode_seconds,
        )
    finally:
        encoder.close()
    save_vector_cache(args.out, vectors, metadata)
    report = json.dumps({**metadata, "out": str(args.out)}, ensure_ascii=False, indent=2)
    print(report)


if __name__ == "__main__":
    main()
