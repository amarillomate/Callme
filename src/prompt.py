"""Build the text given to the model for one natural-language request."""

from .models import FunctionDef

SYSTEM_INTRO = (
    "You are a function calling assistant. "
    "Choose the one function that answers the user's request and fill its "
    "parameters with values taken from the request.\n"
    "Available functions:\n"
)
SYSTEM_OUTRO = (
    'Answer only with JSON: {"name": <function name>, '
    '"parameters": {<parameter>: <value>, ...}}'
)


def describe_function(function: FunctionDef) -> str:
    params = ", ".join(
        f"{name}: {spec.type}" for name, spec in function.parameters.items()
    )
    return (
        f"- {function.name}({params}) -> {function.returns.type}: "
        f"{function.description}"
    )


def build_prompt(functions: list[FunctionDef], request: str) -> str:
    lines = "\n".join(describe_function(function) for function in functions)
    system = SYSTEM_INTRO + lines + "\n" + SYSTEM_OUTRO
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
