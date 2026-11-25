"""Load and validate a JSON configuration file."""
from pathlib import Path

from pydantic import BaseModel


def load_json_config[T: BaseModel](path: Path, schema: type[T]) -> T:
    return schema.model_validate_json(path.read_bytes())
