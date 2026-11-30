"""Entry point: uv run python -m src."""

import sys

from .cli import Settings
from .loader import LoadError, load_functions, load_prompts
from .models import FunctionCall
from .writer import WriteError, write_calls


def run(settings: Settings) -> int:

    functions = load_functions(settings.functions_definition)
    prompt = load_prompts(settings.input_path)
    print(
        f"Loaded {len(functions)} functions and {len(prompt)} prompts",
        file=sys.stderr,
    )
    calls: list[FunctionCall] = []
    write_calls(settings.output_path, calls)
    print(
        f"Wrote {len(calls)} calls to {settings.output_path}",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:

    settings = Settings.from_args(argv)
    try:
        return run(settings)
    except (LoadError, WriteError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as err:
        print(
            f"unexpected error: {type(err).__name__}: {err}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
