"""Explore the real Qwen3 vocabulary (diagnostic, not part of src).

Run from the project root with:
    uv run python -m scripts.explore_vocab
"""

from pathlib import Path

from llm_sdk import Small_LLM_Model  # type: ignore

from src.loader import read_json
from src.vocab import Vocabulary

SAMPLES = [
    "What is the sum of 265 and 345?",
    "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
    '{"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": -3.5}}',
    "<|im_start|>user\nGreet shrek<|im_end|>",
]


def main() -> None:
    """Print the facts the constrained decoder will rely on."""
    model = Small_LLM_Model()
    vocab_path = Path(model.get_path_to_vocab_file())
    raw = read_json(vocab_path)
    entries = len(raw) if isinstance(raw, dict) else -1
    logits = model.get_logits_from_input_ids([0])
    vocab = Vocabulary.from_file(vocab_path, len(logits))
    usable = sum(text is not None for text in vocab.texts)

    print(f"vocab file:        {vocab_path}")
    print(f"entries in file:   {entries}")
    print(f"logits per step:   {len(logits)}")
    print(f"usable tokens:     {usable}")
    print(f"unusable (None):   {vocab.size - usable}")

    for sample in SAMPLES:
        ids: list[int] = model.encode(sample).tolist()[0]
        print(f"\n{sample!r}")
        print(f"  ids:   {ids}")
        print(f"  texts: {[vocab.text(i) for i in ids]}")

    digit_tokens = [
        t for t in vocab.texts if t is not None and t.strip().isdigit()
    ]
    longest = max(digit_tokens, key=len)
    print(f"\ndigit-only tokens: {len(digit_tokens)}, longest {longest!r}")
    quotes = [t for t in vocab.texts if t is not None and '"' in t]
    print(f"tokens with a quote: {len(quotes)}, e.g. {quotes[:12]}")


if __name__ == "__main__":
    main()
