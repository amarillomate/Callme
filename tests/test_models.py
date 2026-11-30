"""Tests for the pydantic models."""

import pytest
from pydantic import ValidationError

from src.models import FunctionCall, FunctionDef, ParamValue

ADD = FunctionDef.model_validate(
    {
        "name": "fn_add_numbers",
        "description": "Add two numbers.",
        "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
        "returns": {"type": "number"},
    }
)


def make_call(name: str, parameters: dict[str, ParamValue]) -> FunctionCall:
    """Build a call with a dummy prompt."""
    return FunctionCall(prompt="test", name=name, parameters=parameters)


def test_valid_call_is_accepted() -> None:
    """A call with the right name, keys and types passes."""
    ADD.validate_call(make_call("fn_add_numbers", {"a": 2.0, "b": 3.0}))


@pytest.mark.parametrize(
    "parameters",
    [
        {"a": 2, "b": 3.0},
        {"a": True, "b": 3.0},
        {"a": "2", "b": 3.0},
    ],
    ids=["int-for-number", "bool-for-number", "str-for-number"],
)
def test_wrong_type_is_rejected(parameters: dict[str, ParamValue]) -> None:
    """A value whose Python type is not exactly float is rejected."""
    with pytest.raises(ValueError, match="'a' is not a valid number"):
        ADD.validate_call(make_call("fn_add_numbers", parameters))


def test_missing_parameter_is_rejected() -> None:
    """A call without every parameter is rejected."""
    with pytest.raises(ValueError, match="parameter names"):
        ADD.validate_call(make_call("fn_add_numbers", {"a": 2.0}))


def test_wrong_name_is_rejected() -> None:
    """A call for another function is rejected."""
    with pytest.raises(ValueError, match="name mismatch"):
        ADD.validate_call(make_call("fn_greet", {"a": 2.0, "b": 3.0}))


def test_input_models_ignore_extra_keys() -> None:
    """Unknown keys in input definitions do not break loading."""
    func = FunctionDef.model_validate(
        {
            "name": "f",
            "description": "d",
            "parameters": {"x": {"type": "string", "description": "extra"}},
            "returns": {"type": "string"},
            "version": 2,
        }
    )
    assert func.parameters["x"].type == "string"


def test_output_model_forbids_extra_keys() -> None:
    """The output model refuses keys the subject does not allow."""
    with pytest.raises(ValidationError):
        FunctionCall.model_validate(
            {"prompt": "p", "name": "f", "parameters": {}, "extra": 1}
        )
