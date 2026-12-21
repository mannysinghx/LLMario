# Stage 8B.12 · Metal weight residency

Across nine matched rounds, the change in median prefill throughput was
**+7.6%** versus 8B.11. Median prefill latency fell by 306 ms.
8B.12 finished prefill sooner in 8/9 rounds and finished setup plus
prefill sooner in 3/9. Median total time through first prefill
rose by 3.2%. llama.cpp delivered 1.142× the prefill
throughput of 8B.12.

| Configuration | Median setup (s) | Median prefill (s) | Tokens/s | Median setup + prefill (s) |
|---|---:|---:|---:|---:|
| Vortex 8B.11 | 0.110 | 4.321 | 462.9 | 4.524 |
| Vortex 8B.12 | 0.693 | 4.014 | 498.2 | 4.669 |
| llama.cpp b13132 | 6.161 | 3.517 | 568.7 | 9.507 |

Keep early residency opt-in. It moves much of the initial wait to setup
and can hold memory while idle. For a long-lived server, measure several
prompts on one loaded backend before enabling it by default.

## Prefill by round in seconds

| Round | 8B.11 | 8B.12 | llama.cpp |
|---|---:|---:|---:|
| A1 | 2.4953 | 2.0039 | 2.8586 |
| A2 | 3.9551 | 3.9071 | 3.2107 |
| A3 | 2.2857 | 2.0255 | 3.9377 |
| B1 | 5.3040 | 4.5641 | 3.5589 |
| B2 | 4.3207 | 2.0082 | 3.3984 |
| B3 | 4.7200 | 4.0144 | 1.7239 |
| C1 | 3.7043 | 4.7332 | 3.5167 |
| C2 | 13.2453 | 4.0669 | 3.5209 |
| C3 | 4.4228 | 4.1225 | 3.8784 |

The changes in median throughput for series A, B and C were
+23.2%, +17.6% and +7.3%. All timed rounds are included.
The median within-round throughput change was +16.2%.
In C2, 8B.11 took 13.245 s with only 4.150 s of GPU time. The guard
recorded no swap growth that round for 8B.11. As a sensitivity check,
leaving out the entire C2 round would reduce the gain from 7.6% to 4.5%.
8B.12 finished prefill sooner than llama.cpp in
3/9 rounds.
The median reported Vortex GPU durations were
3.599 s and 3.966 s.
The corresponding median differences between wall and GPU times were
379 ms and 53 ms.

Subtracting GPU duration from setup plus prefill leaves medians of
525 ms and 736 ms, respectively.
This includes all setup work. It helps distinguish a change in when
Vortex pays the residency cost from a change in GPU execution time.

For context, [the previous session](LARGE.md) measured llama.cpp at 1.741 s
and Vortex 8B.11 at 2.328 s. The current runs vary considerably even
within a single configuration. Use the fresh comparison for this session
only. Nine rounds on a shared Mac are insufficient to establish a sustained gain.

Both Vortex configurations produced identical top tokens and reported
top log probabilities at all 33 checkpoints in each round. Both differed
from llama.cpp at zero-based steps 4 and 30. These checks cover this forced
sequence only.

## CPU dispatch and synchronization profile

The host timer keeps the normal eight Metal submissions for this prompt.
For each submission it times state preparation, OS row hints, gathers and
index copies, command encoding, commit, then the blocking completion wait.
The wait includes GPU execution. Subtracting Metal's GPU duration estimates
the extra wait. The residual can include scheduling, page residency and
completion notification. It cannot identify those components individually.

Median milliseconds over four instrumented runs per version, with hints on.
Each row is aggregated independently. These traces are separate from the
nine-round benchmark above.

| Host stage | 8B.11 | 8B.12 |
|---|---:|---:|
| State and row indices | 0.39 | 0.64 |
| OS row hints | 23.76 | 24.98 |
| Gather and input copies | 12.40 | 10.77 |
| Pass creation and command encoding | 7.85 | 5.64 |
| End encoding and commit | 0.074 | 0.059 |
| First wait minus GPU duration | 547.12 | 4.10 |
| Remaining seven waits minus GPU durations, summed | 1.61 | 1.86 |

The first wait dominated the measured CPU/GPU gap. One 8B.11 trace had
a 9.07 s first-wait residual. It is included in the trace summary.
System load varied across traces, so the reduction above should not be
interpreted as time saved on every request.

### Implementation

The local llama.cpp Metal backend uses residency sets. Vortex now has an
opt-in path that adds its GPU weight buffers to an MTLResidencySet during
backend construction and calls requestResidency. The request lasts until
backend teardown, when Vortex ends the request and releases the set before
dropping the underlying mappings. The existing buffer ranges exclude
host-only tables. Normal kernel dispatch, synchronization and math are
unchanged. The original path remains available if the OS is older than
macOS 15 or Metal declines to create the set.

Set `VORTEX_RESIDENT_WEIGHTS=1` for scheduler use. The default is off.
This can increase memory pressure by keeping weights resident during idle
periods. The benchmark asserts that creation succeeded on the optimized
path. The timing is for a new process and its first prompt. A server that
already has its buffers resident may see little benefit on later requests.

## Measurement protocol

Apple M4 Max, 64 GB, Docker running. The same two Qwen4-35B-A3B-UD-Q4_K_XL
GGUF shards and [2,000 prompt token IDs](../real-qwen4/ids-dense-2000.txt)
were passed to both engines. Both used FP16 KV, a 2,048 context and chunks
of 512/512/512/464, with each final logits token submitted separately.
llama.cpp b13132 (756aea708) offloaded 42/42 layers. All Vortex switches
through 8B.11 were on. Only the residency request changed. The benchmark
does not include [32 forced follow-up IDs](../real-qwen4/follow-dense-2000.txt)
in the prefill timer and does not measure decode speed.

Setup includes model opening, backend initialization and context preparation.
Vortex starts the setup timer after reading IDs. llama.cpp starts before
backend initialization and reads IDs during setup. Combined time is the
median of per-run setup plus prefill sums. It excludes executable launch,
compilation, follow-up checks and teardown. File caching and memory pressure
can vary. The swap guard stopped the initial exploratory cold profile at
31,573 MiB, up from 23,694 MiB. This incomplete run precedes all measured
series. The guard remained enabled throughout.

### Reproduce

Run from vortex-engine on macOS 15 or newer with a static llama.cpp b13132
build. Use fresh directories.

```sh
export L=/path/to/llama.cpp-b13132
export VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export VORTEX_BENCH_RESIDENCY=1
for i in a b c; do scripts/bench-grouped.sh target/residency-$i; done
python3 -I scripts/summarize-grouped.py target/residency-a target/residency-b target/residency-c
```

For a separate host profile use `VORTEX_HOST_TIMING=1` with the same harness
and leave per-kernel profiling off. For example, run
`VORTEX_HOST_TIMING=1 scripts/bench-grouped.sh target/host`, then
`python3 -I scripts/summarize-host.py target/host/out-base1.txt target/host/out-group1.txt`.

[Host traces](host-traces.json) include per-batch timings in microseconds.
[Full prefill data](residency-runs.json) includes input hashes, predictions,
setup and prompt times, and guard records. Base means 8B.11 and group
means 8B.12. Round zero is warmup.
