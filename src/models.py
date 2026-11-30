"""Strict Pydantic models for function definition and results."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
)

ParamType = Literal["number", "integer", "string", "boolean"]
ParamValue = StrictBool | StrictFloat | StrictInt | StrictStr

PYTHON_TYPES: dict[ParamType, type] = {
    "number": float,
    "integer": int,
    "string": str,
    "boolean": bool,
}


class TypeSpec(BaseModel):
    """Type description such as {"type": "number"}."""

    model_config = ConfigDict(strict=True, extra="ignore")

    type: ParamType

    def accepts(self, value: ParamValue) -> bool:
        """Return True if value has exactly the Python type for this spec."""
        return type(value) is PYTHON_TYPES[self.type]


class FunctionCall(BaseModel):
    """One entry of the output file."""

    model_config = ConfigDict(strict=True, extra="forbid")

    prompt: StrictStr
    name: StrictStr
    parameters: dict[StrictStr, ParamValue]


class FunctionDef(BaseModel):
    """A callable function the LLM can choose."""

    model_config = ConfigDict(strict=True, extra="ignore")

    name: StrictStr
    description: StrictStr
    parameters: dict[StrictStr, TypeSpec]
    returns: TypeSpec

    def validate_call(self, call: FunctionCall) -> None:
        """Raise ValueError if the call does not match this function."""
        if call.name != self.name:
            raise ValueError(f"name mismatch: {call.name} != {self.name}")
        if set(call.parameters) != set(self.parameters):
            raise ValueError("parameter names do not match the definition")
        for key, spec in self.parameters.items():
            if not spec.accepts(call.parameters[key]):
                raise ValueError(f"{key!r} is not a valid {spec.type}")


class PrompItem(BaseModel):
    """One natural-language request."""

    model_config = ConfigDict(strict=True, extra="ignore")

    prompt: StrictStr
