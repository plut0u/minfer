"""Smoke-test the deployed demo with the official OpenAI client.

    .venv-modal/bin/python deploy/check_demo.py https://<workspace>--minfer-demo.modal.run

Streams one chat completion and prints time to first token and total time. Run it once
against a cold deployment and once warm to see both latencies.
"""

from __future__ import annotations

import sys
import time

from openai import OpenAI


def main(base: str) -> None:
    client = OpenAI(base_url=f"{base.rstrip('/')}/v1", api_key="-", timeout=600)
    model = client.models.list().data[0].id
    print(f"model: {model}")
    start = time.perf_counter()
    first = None
    tokens = 0
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "In one sentence, what is continuous batching?"}],
        max_tokens=120,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            if first is None:
                first = time.perf_counter() - start
                print(f"first token: {first:.2f}s")
            tokens += 1
            print(delta, end="", flush=True)
    total = time.perf_counter() - start
    print(f"\ntotal: {total:.2f}s, ~{tokens} chunks", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
