"""Load and validate the JSON input files."""

import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from .models import FunctionDef, PrompItem


class LoadError(Exception):
    """Raised when an input file cannot be read or is invalid."""


def read_json(path: Path) -> object:
    """Read a JSON file and return its parsed content."""
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        raise LoadError(f"{path}: file not found") from None
    except UnicodeDecodeError:
        raise LoadError(f"{path}: file is not valid UTF-8") from None
    except json.JSONDecodeError as err:
        raise LoadError(f"{path}: invalid JSON in: {err}") from None
    except OSError as err:
        raise LoadError(f"{path}: cannot read: {err}") from None


def load_functions(path: Path) -> list[FunctionDef]:
    """Load the function definitions."""
    data = read_json(path)
    if not isinstance(data, list):
        raise LoadError(f"{path}: expected a JSON array")
    try:
        functions = [FunctionDef.model_validate(item) for item in data]
    except ValidationError as err:
        raise LoadError(f"{path}: invalid definition: {err}") from None
    if not functions:
        raise LoadError(f"{path}: no functions defined")
    counts = Counter(function.name for function in functions)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise LoadError(
            f"{path}: duplicate function names: {', '.join(duplicates)}"
        )
    return functions


def load_prompts(path: Path) -> list[PrompItem]:
    """Load the natural-language prompts."""
    data = read_json(path)
    if not isinstance(data, list):
        raise LoadError(f"{path}: expected a JSON array")
    try:
        return [PrompItem.model_validate(item) for item in data]
    except ValidationError as err:
        raise LoadError(f"{path}: invalid prompt: {err}") from None
