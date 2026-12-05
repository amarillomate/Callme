"""Character-level grammar of the JSON answer, built from the functions.

The answer always has the shape
    {"name": "<function>", "parameters": {"<p1>": <v1>, "<p2>": <v2>}}
so it is described as a list of pieces: fixed text (LiteralPiece) and
holes the model fills (ChoicePiece, NumberPiece, StringPiece). A Grammar
walks those pieces one character at a time and says whether a character
is allowed at the current point.
"""

import json
import re

from pydantic import BaseModel, ConfigDict

from .models import FunctionDef, TypeSpec


Sub = tuple[str, int]
State = tuple[int, int, Sub]

MAX_NUMBER_CHARS = 24
MAX_STRING_CHARS = 200
NO_FUNCTION = -1

NUMBER_PREFIX = re.compile(r"-?(?:(?:0|[1-9]\d*)(?:\.\d*)?)?")
NUMBER_COMPLETE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?")
INTEGER_PREFIX = re.compile(r"-?(?:0|[1-9]\d*)?")
INTEGER_COMPLETE = re.compile(r"-?(?:0|[1-9]\d*)")
SIMPLE_ESCAPES = '"\\/bfnrt'
HEX_DIGITS = "0123456789abcdefABCDEF"


class Piece(BaseModel):
    """One part of the answer: fixed text or a hole for a value.

    Every piece keeps its progress in a small "sub-state" (a str and an
    int) and never modifies it: step() returns a new sub-state.
    """

    model_config = ConfigDict(frozen=True)

    def start(self) -> Sub:
        """Return the sub-state before any character of this piece."""
        return ("", 0)

    def step(self, sub: Sub, char: str) -> Sub | None:
        """Feed one character.
        Args:
            sub: Current sub-state of this piece.
            char: The next character of the answer.
        Returns:
            The new sub-state, or None if the character is not allowed."""
        raise NotImplementedError

    def done(self, sub: Sub) -> bool:
        """Return True if the piece could end here."""
        raise NotImplementedError

    def must_end(self, sub: Sub) -> bool:
        """Return True if the piece is over and cannot take more input."""
        return self.done(sub)


class LiteralPiece(Piece):
    """Fixed text that must appear exactly, such as ', "parameters": {'."""

    text: str

    def step(self, sub: Sub, char: str) -> Sub | None:
        """Accept the character only if it is the next one of the text."""
        position = sub[1]
        if position < len(self.text) and self.text[position] == char:
            return ("", position + 1)
        return None

    def done(self, sub: Sub) -> bool:
        """The literal is done when all its characters were written."""
        return sub[1] == len(self.text)

    def remaining(self, sub: Sub) -> str:
        """Return the part of the text that is still to be written."""
        return self.text[sub[1]:]


class ChoicePiece(Piece):
    """One option out of a closed list (function names, true/false).

    Options must be prefix-free (no option starts another one), so the
    piece ends as soon as the written text equals an option."""

    options: tuple[str, ...]

    def step(self, sub: Sub, char: str) -> Sub | None:
        """Accept the character if some option still starts that way."""
        written = sub[0] + char
        if any(option.startswith(written) for option in self.options):
            return (written, 0)
        return None

    def done(self, sub: Sub) -> bool:
        """The choice is done when the text is exactly one option."""
        return sub[0] in self.options


class NumberPiece(Piece):
    """A JSON number (or integer) such as -2.5, 0 or 345.

    There is no closing character: the number may end whenever it is
    complete, which is decided by the piece that follows it."""

    integer: bool = False

    def step(self, sub: Sub, char: str) -> Sub | None:
        """Accept the character if the text is still a number prefix."""
        written = sub[0] + char
        prefix = INTEGER_PREFIX if self.integer else NUMBER_PREFIX
        if len(written) > MAX_NUMBER_CHARS:
            return None
        if not prefix.fullmatch(written):
            return None
        if len(written) == MAX_NUMBER_CHARS and not self._complete(written):
            return None
        return (written, 0)

    def done(self, sub: Sub) -> bool:
        """The number may end once it is a complete number."""
        return self._complete(sub[0])

    def must_end(self, sub: Sub) -> bool:
        """A number never forces its own end."""
        return False

    def _complete(self, written: str) -> bool:
        """Return True if the text is a whole number of the right kind."""
        complete = INTEGER_COMPLETE if self.integer else NUMBER_COMPLETE
        return complete.fullmatch(written) is not None


class StringPiece(Piece):
    """A JSON string with its quotes, such as "shrek" or "\\\\d+".

    The sub-state is (mode, length): mode is "open" (before the first
    quote), "body", "esc" (after a backslash), "u1".."u4" (hex digits
    still missing in a \\uXXXX escape) or "closed"; length counts the
    characters of the value, so long strings can be cut."""

    max_chars: int = MAX_STRING_CHARS

    def start(self) -> Sub:
        """A string starts waiting for its opening quote."""
        return ("open", 0)

    def step(self, sub: Sub, char: str) -> Sub | None:
        """Follow the JSON string rules for one character."""
        mode, length = sub
        if mode == "open":
            return ("body", 0) if char == '"' else None
        if mode == "body":
            return self._step_body(length, char)
        if mode == "esc":
            if char in SIMPLE_ESCAPES:
                return ("body", length + 1)
            return ("u4", length) if char == "u" else None
        if mode.startswith("u") and char in HEX_DIGITS:
            missing = int(mode[1:]) - 1
            return ("body", length + 1) if missing == 0 else (
                f"u{missing}", length
            )
        return None

    def done(self, sub: Sub) -> bool:
        """The string is done after its closing quote."""
        return sub[0] == "closed"

    def _step_body(self, length: int, char: str) -> Sub | None:
        """Handle a character inside the quotes."""
        if char == '"':
            return ("closed", length)
        if length >= self.max_chars or ord(char) < 0x20:
            return None
        if char == "\\":
            return ("esc", length)
        return ("body", length + 1)


def value_piece(spec: TypeSpec) -> Piece:
    """Return the hole that matches a parameter type.

    Args:
        spec: The type of the parameter.

    Returns:
        The piece that only accepts values of that type."""
    if spec.type == "number":
        return NumberPiece()
    if spec.type == "integer":
        return NumberPiece(integer=True)
    if spec.type == "boolean":
        return ChoicePiece(options=("true", "false"))
    return StringPiece()


def parameter_pieces(function: FunctionDef) -> list[Piece]:
    """Build the pieces that follow the function name.

    Args:
        function: The chosen function.

    Returns:
        The pieces for ', "parameters": {...}}' with one hole per
        parameter, in definition order."""
    if not function.parameters:
        return [LiteralPiece(text=', "parameters": {}}')]
    pieces: list[Piece] = []
    separator = ', "parameters": {'
    for name, spec in function.parameters.items():
        pieces.append(LiteralPiece(text=f"{separator}{json.dumps(name)}: "))
        pieces.append(value_piece(spec))
        separator = ", "
    pieces.append(LiteralPiece(text="}}"))
    return pieces


class Grammar(BaseModel):
    """All valid answers for a list of functions.

    A state is a tuple (function, piece, sub): the index of the chosen
    function (NO_FUNCTION until the name is written), the index of the
    current piece and that piece's sub-state. States are plain tuples
    and are never modified, so the same state can be tried with many
    different tokens.
    """

    model_config = ConfigDict(frozen=True)

    common: tuple[Piece, ...]
    per_function: tuple[tuple[Piece, ...], ...]

    @classmethod
    def from_functions(cls, functions: list[FunctionDef]) -> "Grammar":
        """Build the grammar of every possible answer.

        Args:
            functions: The functions the model may call.

        Returns:
            The grammar.
        """
        names = tuple(json.dumps(function.name)[1:] for function in functions)
        common = (LiteralPiece(text='{"name": "'), ChoicePiece(options=names))
        per_function = tuple(
            common + tuple(parameter_pieces(function))
            for function in functions
        )
        return cls(common=common, per_function=per_function)

    def start(self) -> State:
        """Return the state before the first character."""
        return (NO_FUNCTION, 0, self.common[0].start())

    def pieces(self, function: int) -> tuple[Piece, ...]:
        """Return the pieces known for a function index."""
        if function == NO_FUNCTION:
            return self.common
        return self.per_function[function]

    def step(self, state: State, char: str) -> State | None:
        """Feed one character to the grammar.

        Args:
            state: The current state.
            char: The next character of the answer.

        Returns:
            The new state, or None if the character is not allowed.
        """
        function, index, sub = state
        pieces = self.pieces(function)
        if index >= len(pieces):
            return None
        piece = pieces[index]
        new_sub = piece.step(sub, char)
        if new_sub is not None:
            if piece.must_end(new_sub):
                return self._next_piece(function, index, new_sub)
            return (function, index, new_sub)
        if piece.done(sub):
            return self.step(self._next_piece(function, index, sub), char)
        return None

    def feed(self, state: State | None, text: str) -> State | None:
        """Feed several characters (for example a whole token).

        Args:
            state: The current state, or None (gives None).
            text: The characters to feed, in order.

        Returns:
            The new state, or None if any character is not allowed.
        """
        for char in text:
            if state is None:
                return None
            state = self.step(state, char)
        return state

    def is_finished(self, state: State) -> bool:
        """Return True if the whole answer has been written."""
        function, index, _ = state
        return function != NO_FUNCTION and index == len(self.pieces(function))

    def pending_literal(self, state: State) -> str | None:
        """Return the fixed text still to write, if inside a literal.

        Args:
            state: The current state.

        Returns:
            The rest of the current literal, or None if the current
            piece is a hole (or the answer is finished).
        """
        function, index, sub = state
        pieces = self.pieces(function)
        if index < len(pieces):
            piece = pieces[index]
            if isinstance(piece, LiteralPiece):
                return piece.remaining(sub)
        return None

    def _next_piece(self, function: int, index: int, sub: Sub) -> State:
        """Move to the piece after `index`, learning the function name."""
        if function == NO_FUNCTION and index == 1:
            choice = self.common[1]
            assert isinstance(choice, ChoicePiece)
            function = choice.options.index(sub[0])
        pieces = self.pieces(function)
        following = index + 1
        if following < len(pieces):
            return (function, following, pieces[following].start())
        return (function, following, ("", 0))
