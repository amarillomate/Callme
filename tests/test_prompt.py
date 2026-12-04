"""Tests for the prompt builder."""

from src.models import FunctionDef
from src.prompt import build_prompt, describe_function

ADD = FunctionDef.model_validate(
    {
        "name": "fn_add_numbers",
        "description": "Add two numbers.",
        "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
        "returns": {"type": "number"},
    }
)
GREET = FunctionDef.model_validate(
    {
        "name": "fn_greet",
        "description": "Greet someone.",
        "parameters": {"name": {"type": "string"}},
        "returns": {"type": "string"},
    }
)


def test_describe_function_shows_signature() -> None:
    """Name, typed parameters, return type and description are shown."""
    assert describe_function(ADD) == (
        "- fn_add_numbers(a: number, b: number) -> number: Add two numbers."
    )


def test_prompt_lists_every_function_and_the_request() -> None:
    """Every function and the user request appear in the prompt."""
    prompt = build_prompt([ADD, GREET], "Greet shrek")
    assert "fn_add_numbers(a: number, b: number)" in prompt
    assert "fn_greet(name: string)" in prompt
    assert "<|im_start|>user\nGreet shrek<|im_end|>" in prompt


def test_prompt_ends_ready_for_the_answer() -> None:
    """The prompt ends inside the assistant turn, after an empty think."""
    prompt = build_prompt([ADD], "Add 1 and 2")
    assert prompt.startswith("<|im_start|>system\n")
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
