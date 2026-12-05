"""Feed answers to the grammar character by character (no model needed).

Run from the project root with:
    uv run python -m scripts.try_grammar
    uv run python -m scripts.try_grammar '{"name": "fn_greet", ...}'
"""

import sys

from src.cli import DEFAULT_FUNCTIONS
from src.constraints import Grammar
from src.loader import load_functions

EXAMPLES = [
    '{"name": "fn_add_numbers", "parameters": {"a": -2.5, "b": 3}}',
    '{"name": "fn_greet", "parameters": {"name": "shrek"}}',
    '{"name": "fn_substitute_string_with_regex", "parameters": '
    '{"source_string": "a1", "regex": "\\\\d+", "replacement": "N"}}',
    '```json\n{"name": "fn_greet"}',
    '{"name": "fn_sum", "parameters": {}}',
    '{"name": "fn_add_numbers", "parameters": {"a": 01}}',
    '{"name": "fn_substitute_string_with_regex", "parameters": '
    '{"source_string": "a1", "regex": "\\d+"',
]


def check(grammar: Grammar, answer: str, verbose: bool) -> None:
    """Feed one answer and report where (and if) it stops.

    Args:
        grammar: The grammar built from the functions.
        answer: The text to feed.
        verbose: If True, print the state after every character.
    """
    print(f"\n{answer!r}")
    state = grammar.start()
    for position, char in enumerate(answer):
        new_state = grammar.step(state, char)
        if new_state is None:
            print(f"  REJECTED at character {position} ({char!r}) "
                  f"after {answer[:position]!r}")
            return
        state = new_state
        if verbose:
            print(f"  {char!r:6} -> {state}")
    if grammar.is_finished(state):
        print("  ACCEPTED: complete answer")
    else:
        print(f"  VALID START, not finished yet. State: {state}")


def main() -> None:
    """Check the answers given on the command line, or the examples."""
    grammar = Grammar.from_functions(load_functions(DEFAULT_FUNCTIONS))
    answers = sys.argv[1:] or EXAMPLES
    for answer in answers:
        check(grammar, answer, verbose=len(sys.argv) > 1)


if __name__ == "__main__":
    main()
