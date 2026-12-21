# LLMario2 engine comparison on Apple M4 Max, 64 GB

December 21, 2026 · [Metrics and digit checks](metrics.json) · [Qwen trials](qwen.jsonl) · [Kimi trials](kimi.jsonl)

LLMario2 Native generated **6.5% more visible tokens per second** than upstream llama.cpp on Qwen2.5. Its median reply finished 13.7 ms sooner. On Kimi Linear, the difference was 2.3 ms and the observed times overlapped. Treat the CPU result as a near tie.

| Model and device | Engine | First text (ms) | Full reply (ms) | Full reply range (ms) | Visible tokens/s |
|---|---|---:|---:|---:|---:|
| Qwen2.5 0.5B · Metal | LLMario2 Native | 14.5 | 217.2 | 210–220 | 424.37 |
| | llama.cpp | 15.0 | 230.9 | 221–234 | 398.47 |
| | Vortex (historical) | 30.3 | 309.1 | 291–315 | 308.90 |
| Kimi Linear 48B-A3B · CPU | LLMario2 Native | 205.6 | 416.2 | 400–526 | 72.75 |
| | llama.cpp | 207.9 | 418.5 | 403–611 | 71.83 |
| | Vortex (historical) | 601.9 | 1,093.5 | 1,068–1,157 | 30.95 |

## How to read the results

The table gives medians over ten timed requests per engine and model. All 60 replies matched exactly, ended normally and reported zero cached input tokens. These are short, warmed-up local streaming requests. They do not measure cold starts, long-context performance, Qwen4 35B or general answer quality.

The runs used LLMario2 at `574f353` with the bundled Native fork (`runtime`, based on 756aea708), upstream llama.cpp b13132 (`llama-server`, 756aea708) and Vortex. The harness selected the upstream executable in the same launcher slot as Native. The current Mac picker offers Native and upstream. Vortex figures preserve the earlier comparison. The [earlier two-worker Kimi run](../2026-12-21-apple-m4-max-64gb-llmario2-kimi/SUMMARY.md) is separate.

Each engine used the same GGUF and messages within a workload, 2,048 context, temperature zero and one slot. Workers ran serially with Docker left running and a 2 GiB swap-growth guard. Each pass ran upstream, Native, Vortex, then reversed the order. In the trial files, session identifies a worker launch and trial zero is its excluded warm-up. The files retain timings and outputs with normalized engine names and omit local paths and startup logs.

First text includes prompt processing. Full reply ends at stream completion. Visible tokens/s uses the number of intervals between visible text events divided by the time from the first to last event. Each event carried one visible token. This avoids counting a stop token on workers that include it in usage. Compute each median independently from rows with trial greater than zero, grouped by engine.

## Qwen2.5 on Metal

`qwen2.5-0.5b-instruct-q4_k_m.gguf` · SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`

Each of five passes used one timed request per launch. The system message was “You are a helpful assistant.” The warm-up used “Please follow instructions.” to avoid prefix reuse. Each timed prompt had 117 tokens and produced 86 visible tokens with a 128-token limit. Separate verbose checks confirmed 25/25 layers on GPU for Native and upstream. Vortex reported Metal on Apple M4 Max.

```text
Repeat this sequence exactly, with no spaces or extra words:
1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32
```

## Kimi Linear on CPU

`moonshotai_Kimi-Linear-48B-A3B-Instruct-Q4_K_M.gguf` · SHA-256 `a1a7d865370652221f937163f7e94c99e1f114861335ba4f8666606843f1620f`

One pass used five timed requests per launch, memory-mapped weights, 12 CPU threads for both phases and an eight-token prompt batch. Each request had 26 input tokens and produced 15 visible tokens with a 32-token limit. The [current Kimi harness](../../../LLMario2/benchmark_kimi.py) compares the two selectable engines. Run it twice from LLMario2, once with `--reverse`.

> Count from 1 to 8, separated by commas. Output only the numbers and commas.

## Packaged app checks

After the picker update and digit prompt fix (`0adeb18`), each engine passed six Qwen Metal checks and two Kimi CPU checks. Each fresh chat asked the model to copy 5 and then 7 on separate turns. The check compares each trimmed reply to the requested digit. These 16 checks are separate from the performance trials. The original wording had produced 8 and 4 on Qwen with both workers.
