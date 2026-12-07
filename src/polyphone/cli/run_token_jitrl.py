"""Run token-level JitRL evaluation or hyperparameter/ablation sweep from a JSON config file."""
import argparse
import json
from pathlib import Path

from polyphone.cli.config import load_json_config
from polyphone.token_jitrl import (
    TokenJitRLConfigFile,
    TokenJitRLSweepConfigFile,
    format_token_sweep_table,
    run_token_jitrl,
    run_token_jitrl_sweep,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True, help="Token-level JitRL settings or sweep grid in JSON")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Interpret --config as a TokenJitRLSweepConfigFile grid search and ablations config",
    )
    args = parser.parse_args(argv)
    schema = TokenJitRLSweepConfigFile if args.sweep else TokenJitRLConfigFile
    try:
        config = load_json_config(args.config, schema)
    except (OSError, ValueError) as exc:
        parser.error(f"{args.config}: {exc}")
    if config.out_dir.exists() and (not config.out_dir.is_dir() or any(config.out_dir.iterdir())):
        parser.error(f"out_dir must be new or empty: {config.out_dir}")
    return config, args.sweep


def main(argv=None):
    config, is_sweep = parse_args(argv)
    if is_sweep:
        summary = run_token_jitrl_sweep(config)
        print(format_token_sweep_table(summary))
        print(f"\nSaved sweep summary to {config.out_dir / 'sweep_summary.json'}")
        if summary.get("best_config_path"):
            print(f"Saved best config to {summary['best_config_path']}")
    else:
        summary = run_token_jitrl(config)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
