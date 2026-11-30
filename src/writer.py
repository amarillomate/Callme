"""Write the results file."""

import json
from pathlib import Path

from .models import FunctionCall


class WriteError(Exception):
    """Raised when the output file cannot be written."""


def write_calls(path: Path, calls: list[FunctionCall]) -> None:
    data = [call.model_dump() for call in calls]
    try:
        text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    except ValueError as err:
        raise WriteError(f"{path}: cannot encode results: {err}") from None
    temp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(temp, "w", encoding="utf-8") as file:
            file.write(text + "\n")
        temp.replace(path)
    except OSError as err:
        raise WriteError(f"{path}: cannot write file: {err}") from None
