"""Train a text-only Qwen LoRA adapter on CPP and select it by dev answer loss."""
import argparse
from pathlib import Path

from polyphone.cli.config import load_json_config
from polyphone.lora import LoraConfigFile, train_lora


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True, help="LoRA training settings in JSON")
    path = parser.parse_args(argv).config
    try:
        config = load_json_config(path, LoraConfigFile)
    except (OSError, ValueError) as exc:
        parser.error(f"{path}: {exc}")
    if config.out_dir.exists() and (not config.out_dir.is_dir() or any(config.out_dir.iterdir())):
        parser.error("out_dir must be new or empty")
    return config


if __name__ == "__main__":
    train_lora(parse_args())
