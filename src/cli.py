"""Command-line interface of the project."""

import argparse
from pathlib import Path

from pydantic import BaseModel, ConfigDict

DEFAULT_FUNCTIONS = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calls.json")


class Settings(BaseModel):
    """Paths chosen by the user (or the defaults)."""

    model_config = ConfigDict(frozen=True)

    functions_definition: Path
    input_path: Path
    output_path: Path

    @classmethod
    def from_args(cls, argv: list[str] | None = None) -> "Settings":
        """Parse command-line arguments into a Settings object."""
        parser = argparse.ArgumentParser(
            prog="python -m src",
            description=(
                "Translate natural-language prompts into function calls."
            ),
        )
        parser.add_argument(
            "--functions_definition",
            type=Path,
            default=DEFAULT_FUNCTIONS,
            help="JSON file with the available functions",
        )
        parser.add_argument(
            "--input",
            dest="input_path",
            type=Path,
            default=DEFAULT_INPUT,
            help="JSON file with the prompts to process",
        )
        parser.add_argument(
            "--output",
            dest="output_path",
            type=Path,
            default=DEFAULT_OUTPUT,
            help="JSON file where the results will be written",
        )
        args = parser.parse_args(argv)
        return cls(
            functions_definition=args.functions_definition,
            input_path=args.input_path,
            output_path=args.output_path,
        )
