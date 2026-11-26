"""Strict Pydantic models for function definition and results."""

from typing import Dict, List, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
)

ParamType = Literal["number", "integer", "string", "boolean"]
ParamValue = Union[StrictBool, StrictFloat, StrictInt, StrictStr]


class TypeSpec(BaseModel):
    """Type description such as {"type": "number"}."""

    model_config = ConfigDict(strict=True, extra="forbid")

    type: ParamType

    def accepts(self, value: ParamValue) -> bool:
        """Return True if value has exactly the Python type for this spec."""
        expected = {
                "number": float,
                "integer": int,
                "string": str,
                "boolean": bool,
        }[self.type]
        return type(value) is expected


class FunctionCall(BaseModel):
    """One entry of the output file."""

    model_config = ConfigDict(strict=True, extra="forbid")

    promp: StrictStr
    name: StrictStr
    parameters: Dict[StrictStr, ParamValue]


class FunctionDef(BaseModel):
    """A callable function the LLM can choose."""

    model_config = ConfigDict(strict=True)

    name: StrictStr
    description: StrictStr
    parameters: Dict[StrictStr, TypeSpec]
    returns: TypeSpec

    def validate_call(self, call: FucntionCall) -> None:
        """Raise ValueError if the call does not match this function."""
        if call.name != self.name:
            raise ValueError(f"name mismatch: {call.name} != {self.name}")
        if set(call.paremeters) != set(self.parameters):
            raise ValueError("parameter names do not match the definition")
        for key, spec in self.parameters.items():
            if not spec.accepts(call.paremeters[key]):
                raise ValueError(f"{key!r} is not a valid {spec.type}")


class PrompItem(BaseModel):
    """One natural-language request."""

    model_config = ConfigDict(strict=True)

    prompt: StrictStr
