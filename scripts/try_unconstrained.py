"""Let the model answer freely, WITHOUT constraints (experiment, not src).

Shows what goes wrong without constrained decoding and measures how long
one model call takes. Run from the project root with:
    uv run python -m scripts.try_unconstrained
"""

import json
import time

import numpy as np
from llm_sdk import Small_LLM_Model  # type: ignore

from src.cli import DEFAULT_FUNCTIONS, DEFAULT_INPUT
from src.loader import load_functions, load_prompts
from src.prompt import build_prompt

MAX_NEW_TOKENS = 60


def main() -> None:
    """Generate greedily for every test prompt and report the results."""
    functions = load_functions(DEFAULT_FUNCTIONS)
    prompts = load_prompts(DEFAULT_INPUT)
    model = Small_LLM_Model()
    stop_ids = {
        model.encode("<|im_end|>").tolist()[0][0],
        model.encode("<|endoftext|>").tolist()[0][0],
    }
    valid = 0
    total_calls = 0
    total_time = 0.0
    for item in prompts:
        ids: list[int] = model.encode(
            build_prompt(functions, item.prompt)
        ).tolist()[0]
        prompt_length = len(ids)
        generated: list[int] = []
        start = time.perf_counter()
        for _ in range(MAX_NEW_TOKENS):
            logits = np.asarray(model.get_logits_from_input_ids(ids))
            token = int(np.argmax(logits))
            if token in stop_ids:
                break
            ids.append(token)
            generated.append(token)
        elapsed = time.perf_counter() - start
        calls = len(generated) + 1
        total_calls += calls
        total_time += elapsed
        answer = model.decode(generated)
        try:
            json.loads(answer)
            verdict = "valid JSON"
            valid += 1
        except json.JSONDecodeError:
            verdict = "INVALID JSON"
        print(f"\n{item.prompt!r}")
        print(f"  answer : {answer!r}")
        print(f"  {verdict} | prompt {prompt_length} tokens | "
              f"{calls} calls in {elapsed:.1f}s "
              f"({elapsed / calls:.2f}s per call)")
    print(f"\nvalid JSON: {valid}/{len(prompts)} | "
          f"{total_calls} calls in {total_time:.1f}s "
          f"({total_time / total_calls:.2f}s per call)")


if __name__ == "__main__":
    main()
