"""Local, serial, warm Kimi comparison using LLMario2's ordinary streaming chat path."""

import argparse
import json
from pathlib import Path
import statistics
import tempfile
import time
from urllib.request import Request

import desktop

PROMPT = "Count from 1 to 8, separated by commas. Output only the numbers and commas."


class Meter:
    path = True

    def observe(self, prompt, cached, count, first, elapsed, finish):
        self.row = dict(
            prompt_tokens=prompt,
            cached=cached,
            completion_tokens=count,
            first_s=first,
            total_s=elapsed,
            finish=finish,
        )


def run(model, backend, repeats):
    flags = [
        str(model),
        "--backend",
        backend,
        "--context",
        "2048",
        "--device",
        "cpu",
        "--cpu-threads",
        "12",
    ]
    if backend == "llamacpp":
        flags.append("--low-memory")
    args = desktop.arguments().parse_args(flags)
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        with desktop.session(args, Path(tmp)) as (endpoint, info, plan, _, _):
            assert Path(info["path"]).samefile(model)
            assert plan["route"] == "cpu" and plan["context"] == 2048
            assert (
                plan["prompt_batch"] == 8
                and plan["prompt_threads"] == plan["decode_threads"] == 12
            ), plan
            print(
                json.dumps(
                    dict(
                        backend=backend,
                        worker=endpoint.worker.name,
                        load_s=time.perf_counter() - start,
                        model=model.name,
                        bytes=model.stat().st_size,
                        prompt=PROMPT,
                    )
                ),
                flush=True,
            )
            if backend == "llamacpp":
                req = Request(
                    endpoint[0] + "/apply-template",
                    json.dumps(
                        dict(messages=[dict(role="user", content=PROMPT)])
                    ).encode(),
                    {
                        "Content-Type": "application/json",
                        "Authorization": "Bearer " + endpoint[1],
                    },
                )
                with desktop.local.open(req, timeout=10) as r:
                    rendered = json.load(r)
                    expected = (
                        "<|im_user|>user<|im_middle|>"
                        + PROMPT
                        + "<|im_end|><|im_assistant|>assistant<|im_middle|>"
                    )
                    assert rendered["prompt"] == expected, rendered
                    print(json.dumps(rendered), flush=True)
            endpoint.uncached = True
            endpoint.meter = Meter()
            rows = []
            for trial in range(repeats + 1):
                parts = []
                arrivals = []

                def emit(text):
                    arrivals.append(time.perf_counter())
                    parts.append(text)

                desktop.reply(endpoint, [], PROMPT, emit=emit, temperature=0, limit=32)
                row = dict(
                    backend=backend,
                    trial=trial,
                    answer="".join(parts),
                    **endpoint.meter.row,
                )
                # Both engines emit one visible character per SSE text delta.
                # llama.cpp includes EOS in its usage count, Vortex excludes it.
                assert row["answer"] == "1,2,3,4,5,6,7,8" and len(parts) == 15, row
                row["decode_tps"] = 14 / (arrivals[-1] - arrivals[0])
                print(json.dumps(row), flush=True)
                assert (
                    row["prompt_tokens"] == 26
                    and row["cached"] == 0
                    and row["finish"] == "stop"
                )
                if trial:
                    rows.append(row)
            print(
                json.dumps(
                    dict(
                        backend=backend,
                        median={
                            k: statistics.median(r[k] for r in rows)
                            for k in ("first_s", "total_s", "decode_tps")
                        },
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--backend", choices=["vortex", "llamacpp"])
    parser.add_argument("--reverse", action="store_true")
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error("--repeats must be positive")
    engines = ["llamacpp", "vortex"]
    if options.reverse:
        engines.reverse()
    for engine in [options.backend] if options.backend else engines:
        run(options.model, engine, options.repeats)
