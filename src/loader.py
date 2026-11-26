"""Load and validate the JSON input files."""

import json
from pathlib import Path
from typing import List

from pydantic import ValidationError

from .models import FunctionDef, PrompItem


class LoadError(Exception):
    """Raised when an input file cannot be read or is invalid."""


def _read_json(path: Path) -> object:
    """Read a JSON file and return its parsed content."""
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        raise LoadError(f"file not found: {path}") from None
    except UnicodeDecodeError:
        raise LoadError(f"{path}: file is not valid UTF-8") from None
    except json.JSONDecodeError as err:
        raise LoadError(f"Invalid JSON in {path}: {err}") from None
    except OSError as err:
        raise LoadError(f"cannot read {path}: {err}") from None


def load_functions(path: Path) -> List[FunctionDef]:
    """Load the function definitions."""
    data = _read_json(path)
    if not isinstance(data, list):
        raise LoadError(f"{path}: expected a JSON array")
    try:
        return [FunctionDef.model_validate(item) for item in data]
    except ValidationError as err:
        raise LoadError(f"{path}: invalid definition: {err}") from None


def load_prompts(path: Path) -> List[PrompItem]:
    """Load the natural-language prompts."""
    data = _read_json(path)
    if not isinstance(data, list):
        raise LoadError(f"{path}: expected a JSON array")
    try:
        return [PrompItem.model_validate(item) for item in data]
    except ValidationError as err:
        raise LoadError(f"{path}: invalid prompt: {err}") from None
