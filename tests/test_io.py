"""Tests for the command line, the loader, the writer and main."""

import json
from pathlib import Path

import pytest

from src.__main__ import main
from src.cli import DEFAULT_OUTPUT, Settings
from src.loader import LoadError, load_functions, load_prompts
from src.models import FunctionCall
from src.writer import WriteError, write_calls

GREET = {
    "name": "fn_greet",
    "description": "Greet someone.",
    "parameters": {"name": {"type": "string"}},
    "returns": {"type": "string"},
}


def write_json(path: Path, data: object) -> Path:
    """Dump data as JSON to path and return the path."""
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_settings_defaults_and_override() -> None:
    """Missing flags use the defaults; given flags replace them."""
    assert Settings.from_args([]).output_path == DEFAULT_OUTPUT
    settings = Settings.from_args(["--input", "x.json"])
    assert settings.input_path == Path("x.json")


def test_load_valid_files(tmp_path: Path) -> None:
    """Well-formed files load into models."""
    functions = load_functions(write_json(tmp_path / "f.json", [GREET]))
    prompts = load_prompts(write_json(tmp_path / "p.json", [{"prompt": "hi"}]))
    assert functions[0].name == "fn_greet"
    assert prompts[0].prompt == "hi"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "file not found"),
        ("[{", "invalid JSON"),
        ("{}", "expected a JSON array"),
        ("[]", "no functions defined"),
        (json.dumps([GREET, GREET]), "duplicate function names: fn_greet"),
        (json.dumps([{"name": "f"}]), "invalid definition"),
    ],
    ids=["missing", "broken", "not-array", "empty", "duplicate", "invalid"],
)
def test_bad_function_files(
    tmp_path: Path, content: str | None, message: str
) -> None:
    """Every broken functions file becomes a LoadError, never a crash."""
    path = tmp_path / "f.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(LoadError, match=message):
        load_functions(path)


def test_writer_creates_valid_json(tmp_path: Path) -> None:
    """The output is a JSON array with exactly the expected keys."""
    out = tmp_path / "nested" / "dir" / "calls.json"
    call = FunctionCall(prompt="p", name="fn", parameters={"a": 2.0})
    write_calls(out, [call])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == [{"prompt": "p", "name": "fn", "parameters": {"a": 2.0}}]
    assert not out.with_name("calls.json.tmp").exists()


def test_writer_rejects_nan(tmp_path: Path) -> None:
    """NaN is not valid JSON, so it must not reach the file."""
    call = FunctionCall(prompt="p", name="fn", parameters={"a": float("nan")})
    with pytest.raises(WriteError, match="cannot encode"):
        write_calls(tmp_path / "calls.json", [call])


def test_main_returns_1_on_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing input file gives exit code 1 and a clean message."""
    code = main(["--functions_definition", str(tmp_path / "nope.json")])
    assert code == 1
    assert "file not found" in capsys.readouterr().err
