# Kimi Linear in LLMario2 on Apple M4 Max, 64 GB

On December 21, 2026, LLMario2 Native completed the same short CPU chat request in **56.2% less time** than Vortex. Vortex took 2.28 times as long. All 20 measured requests returned exactly `1,2,3,4,5,6,7,8` and stopped normally.

| Engine | Median first text | Median end to end | Observed end-to-end range | Median visible tokens/s |
|---|---:|---:|---:|---:|
| LLMario2 Native b13132 (756aea708-local) | 249 ms | 487 ms | 422–785 ms | 59.02 |
| Vortex 0.1.0 native CPU | 606 ms | 1,112 ms | 1,076–1,232 ms | 30.66 |

The historical label `llamacpp` in these files identifies the bundled Native fork (`runtime`). See the [later comparison with upstream llama.cpp](../2026-12-21-apple-m4-max-64gb-llmario2/SUMMARY.md) for all three workers.

## Setup

Both workers used the same mapped file, `moonshotai_Kimi-Linear-48B-A3B-Instruct-Q4_K_M.gguf` (30,061,058,720 bytes). The [model revision](https://huggingface.co/bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF/tree/228dbe476e5a02091624a19068f4c962caa8a1c5) has file SHA-256 `a1a7d865370652221f937163f7e94c99e1f114861335ba4f8666606843f1620f`.

> Count from 1 to 8, separated by commas. Output only the numbers and commas.

LLMario2 sent one user message through its local streaming chat path. Both used the Kimi chat template, 26 input tokens, zero cached tokens, temperature zero, a 32-token output limit, 2,048 context, 12 CPU threads for prompt and generation, and an 8-token prompt batch. Docker stayed running with a 2 GiB swap-growth guard on the benchmark.

Each worker ran serially with one excluded warm-up (trial 0) and five timed requests per loaded session. The second pass reversed the engine order. The table pools ten measurements per engine. Startup is excluded because the workers load weights differently. First text includes request handling and prefill. End-to-end time runs through stream completion. Visible throughput uses the 14 intervals between 15 one-character text events. Native counts the stop token in its 16 completion tokens and Vortex reports 15. These figures describe one short prompt on CPU. GPU performance, long-context behavior and general answer quality remain unmeasured.

## Reproduction

From LLMario2 at commit `574f353` with both workers built and KIMI set to the GGUF path, run the following commands.

```sh
python3.13 benchmark_kimi.py "$KIMI" > bench.jsonl
python3.13 benchmark_kimi.py "$KIMI" --reverse > reverse.jsonl
```

The [first pass](bench.jsonl) and [reverse pass](reverse.jsonl) include session metadata, warm-ups, trials and per-session medians. [Combined metrics](metrics.json) use rows where trial is greater than zero.

## Vortex optimization

The [initial scalar implementation](scalar.jsonl) took 3.523 s at the median over three timed requests. The optimized ARM dot-product path took 1.112 s across ten timed requests, an indicative 3.17× speedup within Vortex. The earlier harness used a different decode-rate calculation, so the scalar extract retains latency measurements and omits that rate.
