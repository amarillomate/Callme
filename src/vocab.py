"""Map every token id of the model to the text it represants."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .loader import LoadError, read_json


def build_byte_decoder() -> dict[str, int]:
    printable = (
        list(range(ord("!"), ord("-") + 1))
        + list(range(ord("!"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    byte_values = list(printable)
    code_points = list(printable)
    shift = 0
    for byte in range(256):
        if byte not in printable:
            byte_values.append(byte)
            code_points.append(256 + shift)
            shift += 1
    return {chr(code): byte for byte, code in zip(byte_values, code_points)}


def token_to_text(token: str, byte_decoder: dict[str, int]) -> str | None:

    try:
        raw = bytes(byte_decoder[char] for char in token)
        text = raw.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None
    return text or None


class Vocabulary(BaseModel):

    model_config = ConfigDict(frozen=True)

    texts: tuple[str | None, ...]

    @property
    def size(self) -> int:
        return len(self.texts)

    def text(self, token_id: int) -> str | None:
        if 0 <= token_id < len(self.texts):
            return self.texts[token_id]
        return None

    @classmethod
    def from_file(cls, path: Path, size: int) -> "Vocabulary":
        data = read_json(path)
        if not isinstance(data, dict):
            raise LoadError(f"{path}: expected a JSON object")
        decoder = build_byte_decoder()
        texts: list[str | None] = [None] * size
        for token, token_id in data.items():
            if type(token_id) is not int:
                raise LoadError(f"{path}: invalid id for token {token!r}")
            if 0 <= token_id < size:
                texts[token_id] = token_to_text(token, decoder)
        return cls(texts=tuple(texts))
