# P60 native worker builds

Start with a private llama.cpp 756aea708 source export under engine. The inherited [patch](native.patch) adds the guarded direct sampler and configurable Metal scheduling. Apply it once with `cd engine && patch -p1 < ../native/native.patch && patch -p1 < ../native/handoff.patch` inside a subshell. Apply [p31.patch](p31.patch) with `patch -p1 < ../native/p31.patch` from inside engine. Then apply [p32.patch](p32.patch) there using `patch -p1 < ../native/p32.patch`. Apply [p33.patch](p33.patch) with `patch -p1 < ../native/p33.patch`. Keep the P39 binaries as bin/p39 and linux/p39. Apply [p42.patch](p42.patch) using `patch -p1 < ../native/p42.patch` inside engine. Save P42 as bin/p42 and linux/p42, then apply [p45.patch](p45.patch) using `patch -p1 < ../native/p45.patch`. For P48 save bin/runtime as bin/p45 and linux/server as linux/p45 before the final rebuild. Apply [p48.patch](p48.patch) inside engine with `patch -p1 < ../native/p48.patch`. Only Metal changed, so Linux uses the P45 worker. The build scripts replace the original header with [the block implementation](p19-max.h). The namespace and file name retain the original integration points. Source remains MIT licensed under [the upstream license](../LICENSE-llama.cpp).

Run `bash engine.sh` on Apple Silicon and `bash build-cpu.sh` for the local Linux ARM64 lab. Keep the P31 and P32 workers under bin/p31, bin/p32, linux/p31 and linux/p32 for comparisons. Both builds require a local CMake installation. The CPU script expects CMake under linux/py. Existing distribution binaries are replaced in this lab when building.

The first pass tracks a winning 256-score block and a cross-block tie flag. The second pass revisits at most one block to identify the index or a local tie. The scalar tail can supersede any previous maximum. A later higher maximum clears a previous tie. Every vector participates in a finite-value check even when its block is skipped. Ties and nonfinite values always return the reference sentinel. Constraints, stochastic sampling and requested log probabilities use the original engine paths.

Run `bash kernel.sh` for the differential tests and timing distributions. The scalar path handles arbitrary tails. ARM64 NEON and x86 SSE2 use separate vector reductions. Only the ARM64 workers are packaged here.

[Prompt handoff](handoff.patch) adds a per-worker, mutex-protected, one-use slot. Both original paths call tokenize_mixed with the same special-token flags for strings. Media and token arrays bypass reuse. The slot compares full rendered strings after chat templating. It never stores generated answers. Live tests check hits, misses, replacement and consumption.

## P31 native dispatch

The Metal change preserves existing function constants, kernel formulas, quantized data layout and library ownership. FA vector dispatch consults the original override before any reuse. The eight-byte key contains Apple GPU family, storage type, key and value dimensions, and the original KV and query buckets. The last decision resides on the current thread. Short contexts use the baseline. Keys that cannot represent their dimensions are never cached.

For common non-split matrix-vector calls with a float32 right side and unit broadcast ratios, the library reuses a formatted key per left-side type and thread. A different SIMD group count forces reformatting. Other shapes follow the full naming logic. The pipeline table owns its strings in a deque so string views stay valid as the table grows. No cross-library pipeline references are retained. The normal library lock still protects lookup and compilation.

Run `bash dispatch31.sh` after building on the Mac. It reverses the patch in a temporary copy under tmp, extracts both versions of the native matrix selection function, and compares names and parameters with an intercepted lookup. Two threads test repeated and changed Flash Attention keys against the original selector. Tests also cover override priority, the short-context branch, table growth and misses. The benchmark times repeated selection with a fixed shape, excluding GPU execution. This is a best case for the caches.

Run `python3.13 -B trace31.py` with the local models available. Its opt-in worker flag splits the first three eligible Metal graphs at fusion boundaries and records buffer GPU timestamps. This has high overhead. No profiling flag is set for ordinary application use or comparison timings.

## P32 single-request context guard

The private launcher sets LLMARIO_INLINE_BUDGET for supported bundled workers. After template expansion and tokenization the server checks the actual slot capacity before submitting any task. It leaves room for the smaller of 128 tokens and the requested positive output limit. The application translates only a matching budget refusal to an editable prompt error. Use guard32.py to exercise refusal and recovery on each bundled target. This feature requires a rebuilt worker. Distribute the matched launcher and worker together.

## P33 checkpoint selection

The guarded launcher enables LLMARIO_ADAPT_CHECKPOINTS for eligible workers. The native change further restricts existing checkpoint writes to a single text slot without a draft context. It preserves native tokenization, split points, attention and common-prefix validation. The final four-token boundary supports continuations. A second point is eligible at four plus the microbatch width when a request contributes at least 1,024 new tokens. Native eligibility checks still apply. The edit and rewind benchmarks verify cache use through actual responses.


## P43–P45

LLMARIO_SHORT_TAIL moves the earlier of two end checkpoints to 68 tokens before the end on eligible single-slot recurrent prompts with at least 256 tokens. The 4-token point is still eligible. The app bounds checkpoint memory, requests 48 tokens of minimum separation, and keeps the prompt batch width. Existing prefix checks invalidate snapshots beyond changed text. Changes that reach further back than the window can cost a full prefill.

LLMARIO_EARLY_METAL submits the first group after 32 graph nodes on large graphs when using the single extra command buffer path. Existing fusion boundaries, synchronization and profiler behavior remain intact. Streams without stop strings skip the temporary copy used for stop matching. The worker still checks UTF-8 boundaries.

## P46–P48

The Metal experiment uses [screen48.patch](screen48.patch) instead of p48.patch on a P45 tree. That patch has additional row variants and is excluded from the release. Run screen48.py with the experimental binary before rebuilding the distribution from the P45 source plus p48.patch. The release changes only the threadgroup count for compatible K-quantized matrix-vector dispatch. One or four SIMD groups use the existing function constant, pipeline key and launch geometry. The reduction order inside each row, data types and weight format stay unchanged.

## P49–P51

From the P48 export apply [p51.patch](p51.patch) inside engine with `patch -p1 < ../native/p51.patch`. Build the Mac runtime with engine.sh. Linux uses the unchanged ARM64 CPU worker. Keep the previous binaries at bin/p48 and linux/p48 for comparison.

A local generation trial can set LLMARIO_FIXED_K for dense Q4_K by F32 single-vector dispatch. Input widths of 4096 and 12288 select separate Metal entry points with 16 or 48 blocks. They share the same row calculation, stride handling and accumulation code. Their distinct pipeline names bypass the generic name cache. All other shapes, indexed operations and split dispatches follow the original path. The app clears the inherited switch and only sets it for the eligible trial or a locally qualified choice.

## P52–P54

Save the P51 worker as bin/p51 and linux/server as linux/p51. Apply [p54.patch](p54.patch) inside the P51 engine tree with `patch -p1 < ../native/p54.patch` and rebuild with engine.sh. The CPU binary remains unchanged. The new _pack entry point uses packed four-element unsigned short loads with scalar alignment. Its suffix isolates the pipeline cache. The existing dispatch still determines row counts and threads. Only dense single-vector Q4_K by F32 operations with complete 256-element blocks and row counts divisible by 16 are eligible. Indexed and split operations retain the normal path. The desktop launcher clears inherited LLMARIO_PACKED_K and sets it only for the Metal trial or a locally qualified profile.

## P55–P57

Reuse the P54 native binaries unchanged. Save copies as bin/p54 and linux/p54 for the serial controls. The paired client explicitly configures two slots and two complete contexts on the existing worker. It makes no changes to stock llama.cpp or Ollama.

## P58–P60

Save the P57 workers as bin/p57 and linux/p57. Inside the P57 source tree apply [p60.patch](p60.patch) with `patch -p1 < ../native/p60.patch`. Return to the lab and run `bash engine.sh` for Metal. Keep the CPU worker unchanged.

The Metal backend reads scheduling options at initialization and caches formatted gated delta network pipeline keys per thread. The specialized loop requires one step, one sequence and no replay. Set `LLMARIO_GDN_GENERIC=1` before launching the worker to exercise the generic loop with the same host changes.

## P61–P63

Start with a copy of the P60 engine and save its worker as bin/p60.
Apply `patch -p1 < ../native/p63.patch` from engine, then run
`source lab.sh && bash engine.sh` at the project root. The CPU build is unchanged.

P61 adds one-row and four-row Q4_K Metal kernels sharing the original
per-row reduction. The host selects the matching grid and distinct pipeline
names only for dense unsplit single-vector work with complete groups.
The four-row option is a lab control. Only a qualified local profile can
activate one-row dispatch in the desktop app. Run screen63.py for raw
worker comparisons. Its stock-layout label means the bundled worker
without a SIMD grouping override.

## P64–P66

Copy the P63 fork and preserve bin/runtime as bin/p63. In the new engine directory run `patch -p1 < ../native/p66.patch`. From the lab root run `source lab.sh && bash engine.sh`. Linux reuses the existing CPU binary.

The Metal specialization uses packed float4 loads for activations and packed ushort4 loads for weights with the original per-lane summation order. An isolated suffix selects a distinct pipeline. Only dense single-vector Q4_K by F32 work with complete groups and no split can take this path. The desktop clears inherited switches before applying a trial or a verified setting.

For single-slot recurrent text, the desktop enables joined prefill only on admitted bundled Metal workers with adaptive short-tail checkpoints. The server skips user boundaries not retained by that checkpoint policy. A fully new prompt up to 128 tokens fitting one microbatch can omit the final four-token split. Later edits may replay a short prompt. Cached continuations retain tail checkpoints. Multi-slot, media, draft, independent batch and fallback paths retain the original behavior.

## P67–P69

Copy the P66 fork into a new lab. Save the old Mac and Linux workers as bin/p66 and linux/p66. In engine run `patch -p1 < ../native/p69.patch`. From the lab root run `source lab.sh && bash engine.sh && bash build-cpu.sh`. The Linux build requires the offline Docker image and local CMake.

P67 reads one contiguous F32 output row after Metal synchronization only for CPU-visible shared storage. Unsupported tensor types, offsets, views with incompatible lengths and other storage modes retain the existing transfer. The desktop clears the inherited switch and requires a specific trial or verified local profile. P68 computes owned chat deltas before moving the updated message. Partial callers can borrow the result until the next update. Final response objects retain their own copy.

## P70–P72

Start with P66 native sources in engine. Keep bin/runtime as bin/p66 and the P66 ARM64 Linux worker as linux/server. Inside engine run `patch -p1 < ../native/p72.patch`. Return to the lab root and run `source lab.sh && bash engine.sh`. The [patch](p72.patch) applies directly to P66. The P69 transfer and streaming experiments are absent.

P70 groups the immutable fusion patterns by first operation and checks the second operation before comparing the rest. Buckets preserve the original order and addresses. Empty or single-operation patterns could never beat the existing minimum length of one. The structural scan can skip lookahead when no pattern begins with the current operation.

P71 retains one fully validated match per encoder, including unsuccessful matches. It shares the result between the hazard check and dispatch for that same index. It never shares matches between encoders, tokens or devices. The concurrency check still tests every additional node. Index storage follows the chunk size. Only the parallel submission path calculates the thread boundaries it consumes. Graph capture and abort callbacks retain their original boundary logic.

## Current Metal experiment

Use the most recent encoder source from ../p72/engine in a new copy. Apply `patch -p1 < ../native/paired-load.patch` from the engine directory, then run `source lab.sh && bash engine.sh` at the lab root. Linux retains the previous bundled CPU worker.

The paired-load shader reads both Q4_K rows with the actual row stride before reducing the input. The original float summation order and lane layout are preserved. Only dense, unsplit F32 single-vector inputs, complete quantization blocks and full two-row groups are eligible. A dedicated pipeline suffix separates this code from standard dispatch. Encoder selection is logged once for diagnostics. The launcher removes inherited flags and requires an explicit tuning trial or a locally verified profile. The initial screen did not qualify this path for general use.

## Q6_K byte unpacking

Apply `patch -p1 < ../native/q6-bytes.patch` inside the source containing the paired-load experiment. Run `source lab.sh && bash engine.sh` from the lab. The experimental entry point selects only single-vector dense Q6_K by F32 work with no split, whole blocks and complete SIMD row groups. Byte-packed loads accommodate the 210-byte Q6_K block stride. Four packed low nibbles and the corresponding two-bit high fields are unpacked together, then accumulated in the original per-lane order. The pipeline has its own suffix. The Linux worker is unchanged.

The desktop inspects the projection descriptor for explicit generation tuning or profile lookup. The file's general quantization label alone cannot identify a mixed Q4_K model with a Q6_K output projection. A separate output tensor takes precedence over tied token embeddings. Profiles require both observed dispatch and the existing output and timing gates.

## Growing Metal command buffers

Apply `patch -p1 < ../native/growing-chunks.patch` to the source containing the Q6_K byte experiment and run `source lab.sh && bash engine.sh` from the lab. The unchanged Linux binary has no Metal path. For a large single-row output graph the trial starts with 64 nodes per submission, doubles the target to a maximum of 1,024 and finishes whole fusion groups. The worker logs the first activation. Tuning rejects a missing or unexpected activation. The standard setting keeps its original chunk size.

## Q4_K byte lanes

Apply `patch -p1 < ../native/byte-lanes.patch` after the growing command buffer patch and rebuild with `source lab.sh && bash engine.sh`. The Metal shader reads the two adjacent quantized bytes separately. This removes the 256 multiplier and reciprocal on odd positions while keeping the four-term dot products and their reduction order. The upper nibbles retain their factor of 16. A separate pipeline suffix restricts selection to unsplit Q4_K by F32 single vectors with whole blocks and full two-row SIMD groups. Explicit tuning must verify dispatch and output equivalence. The Linux CPU binary is unchanged.

## Qwen4 Metal

Apply `patch -p1 < ../native/qwen4-metal.patch` inside the engine tree after the byte-lane change, then rebuild with `bash engine.sh`. Run `python3.13 -B -m unittest discover` from the project root.

The bundled single-slot Metal launch sets three switches for qwen4exp. LLMARIO_QWEN_GREEDY admits the model's top-k 20 under the existing greedy checks. The direct path requires a unique finite maximum. LLMARIO_Q8_SHORT skips empty SIMD groups for 256- and 512-wide dense Q8_0 rows. LLMARIO_SINGLE_REWIND avoids the extra early split with a single retained checkpoint. The worker keeps the four-token boundary. A compact launch increases the microbatch from 256 to 512 only with a full context, at least 512 MiB of unallocated budget after reserve, and the expected mapped launch parameters.

For profiling, use LLMARIO_PROFILE on the worker to observe P19_SAMPLE. The final field indicates direct selection. The short-row kernel logs once per process when dispatched. Timing should be collected without profiling or graph tracing.

## 2.5.0 chat limits

Apply `patch -p1 < ../native/chat-limits.patch` last, inside the same engine tree, then rebuild with `bash engine.sh`. Only the Mac worker changes. The Linux and Windows workers never draft in Auto chat or combine the chat cache with idle sleep, so 2.5.0 ships the same ones as 2.4.0.

Accepted draft tokens join the slot's prompt before their text is sent. The context check counted all of them at the first one and dropped the rest. It now counts only the tokens before the one being sent. A 0.8B model filled a 512-token context 24 times: 22 drafted replies were shorter than the undrafted ones before, none after. The worker also frees the chat cache when it goes to sleep, since waking starts a new one. In the same test the sleeping footprint fell from 408 MB to 88 MB.
