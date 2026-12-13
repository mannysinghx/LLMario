# Qwen4 (`qwen4exp`) support: the plan

Written 2026-12-12 (owner: "Start Qwen4 support"). No engine code has been changed for it yet.
This is finding 22 of [PROGRESS.md](PROGRESS.md) turned into stages; the owner approves each
stage before it starts.

## Sources

- **The model:** `/Volumes/ARGUS5/AIPROJECTS/LLMario-models/qwen4-35b-a3b-gguf-ud-q4_k_xl/`,
  Unsloth UD-Q4_K_XL, in two parts:
  - part 1: 24.7 GB, 911 tensors and all the metadata;
  - part 2: 11.5 GB, one tensor, `per_layer_token_embd.weight`.

  The header was read with a reader written for this purpose. It reads no tensor data, and the
  script is not kept in the repository. Its output is summarised below.
- **The reference:** llama.cpp b13132 at `/Volumes/ARGUS5/AIPROJECTS/llama.cpp-b13132`. The
  architecture is in `src/models/qwen4exp.cpp` (1,518 lines, read in full for this plan). The
  build at `build/bin` has `llama-cli`, `llama-completion`, `llama-tokenize` and
  `llama-perplexity`. As before, llama.cpp is the check, not a dependency.

## What the model is (from the file's header and `qwen4exp.cpp`)

| | |
|---|---|
| Layers | 40 in the trunk, plus layer 40, a next-token-prediction (MTP) block used only for drafting |
| Width | 2,048; vocabulary 248,320; no BOS token; end of sequence 248,046 |
| Token mixers | 30 linear-attention layers (a gated delta net, as in Qwen3-Next). Every fourth layer (3, 7, …, 39) is full attention |
| Full attention | 16 query heads and 2 KV heads of 256. The query projection packs a sigmoid output gate per head. Q and K are RMS-normed. Rotary: IMRoPE on 64 of the 256 dimensions, base 1e7 |
| Sparse attention (QSA) | Each attention layer also has an indexer: 4 heads of 128, keys pooled in blocks of 4. Attention is restricted to the top 2,048 cells plus the incomplete tail |
| Linear attention | 16 key heads and 32 value heads of 128; a causal convolution of width 4 over 8,192 channels; a 128×128 state per value head; an RMS norm gated by a sigmoid |
| Feed-forward | MoE in every layer: 256 experts of width 512, top 8, softmax router, weights renormalised. One shared expert of width 512 with a sigmoid gate |
| Hyper-connections | 4 residual streams. Before each mixer and each MoE: a grouped RMS norm, a rank-256 gate, the mean over the streams, and a per-stream scatter weight `2·sigmoid(inject)`. A final mixer is the output norm |
| PLE (layer 1 only) | Hashed bigram and trigram embeddings: 16 heads, each gathering one 128-wide row of a 160,003,584-row table. Then a key/query gate and a dilated causal convolution of width 4 over 8,192 channels |
| Formats | F32 (335), Q8_0 (412), Q5_K (65), Q4_K (48), Q6_K (25), BF16 (24), F16 (1), IQ4_NL (2: the token embedding and the PLE table) |
| Tokenizer | GGUF `gpt2` vocabulary, pre-tokenizer `qwen4`. llama.cpp maps it to its Qwen3.5 rules with `ignore_merges`. There is no `tokenizer.json` for Qwen4 on the drive. The chat template is Jinja, 11 KB |

### What it costs

- **Per sequence, outside the KV cache.** Recurrent state is fixed in size, whatever the
  context length:
  - delta-net states: 30 × 32 × 128 × 128 × 4 B = 60 MiB;
  - convolution tails: 30 × 3 × 8,192 × 4 B = 2.9 MiB;
  - the PLE convolution tail: 9 × 8,192 × 4 B = 288 KiB.

  That is about 63 MiB a sequence, so 8 sequences take about 0.5 GiB.
- **KV cache.** Only the 10 attention layers keep one: 10 × 2 × 2 × 256 × 2 B = 20 KiB a token
  in half floats. The indexer keys add to that (stage 4).
- **Weights.** The experts are about 19.5 GB of the 36.2 GB, and the PLE table is 11.5 GB.
  - A token reads 8 of the 256 experts in each layer, and 16 rows of 72 B from the PLE table.
  - So, mapped, the resident set depends on which experts the text touches, not on the file
    size.
  - The ≤16 GB memory goal therefore depends on keeping experts resident selectively
    (stage 6), not on the format.

## How it differs from what the engine does today

1. **Loader** (`engine-weights`).
   - A split GGUF set is refused (`gguf.rs:333`).
   - Q5_K and IQ4_NL are named in `dtype.rs`, but `dequant.rs` does not decode them (F32, F16,
     BF16, Q4_0, Q5_0, Q8_0, Q4_K and Q6_K are decoded today).
2. **Configuration** (`engine-core/arch.rs`). It accepts only `llama` and `qwen2`.
3. **Forward pass** (`engine-backend`). It assumes every layer has the same shape:
   - attention, then a dense SwiGLU, with one residual stream;
   - a paged KV entry in every layer.

   Qwen4 has two kinds of layer, MoE in all of them, four residual streams and per-sequence
   recurrent state.
4. **Scheduler** (`engine-scheduler`).
   - **Prefix sharing.** It reuses cached KV blocks for a shared prompt. A recurrent layer
     cannot resume from the middle of a prompt without a saved state, so for this model,
     prefix reuse is unsound unless states are saved at block boundaries.
   - **N-gram speculation.** It rolls back rejected tokens by truncating the KV. A recurrent
     state cannot be truncated.
5. **Tokenizer** (`engine-core/tokenizer.rs`). It reads a Hugging Face `tokenizer.json`; Qwen4
   has only the GGUF vocabulary.
6. **Server.** It has two built-in chat templates and no Jinja engine.

## Stages

Each stage is committed locally with its tests, `cargo fmt`, `cargo clippy -D warnings` and
`cargo test --workspace`. The engine CI script runs before any push, and the push is proposed
once, for approval.

### Stage 1: read the file

- **Split sets.** `engine-weights` opens split GGUF sets: part 1's metadata, with the tensors
  of every part. Parts are found by the `-0000N-of-0000M` name and checked against
  `split.count` and `split.tensors.count`. A missing or mismatched part is an error that names
  it.
- **New formats.** `dequant.rs` decodes Q5_K and IQ4_NL. Tests use hand-built blocks, as
  for Q4_K and Q6_K, plus a check against llama.cpp's own dequantisation through a GGUF that
  llama.cpp writes (`llama-quantize`).
- **Configuration.** `engine-core` gains the `qwen4exp` configuration and checks it, with
  llama.cpp's limits: hyper-connection count above 1, a shared compress ratio that divides
  top-k, and PLE on a linear layer.
- **Done when:**
  - `vortex` can open the real model and print its configuration and tensor table without
    touching tensor data;
  - running it still says, in an explicit error, that the architecture's forward pass is
    missing.

### Stage 2: CPU reference forward pass

- **Structure.** `engine-backend` gains a `Qwen4Weights` description, with one enum variant
  per layer kind, and a CPU forward pass for one sequence:
  - hyper-connections, PLE, the gated delta net, gated full attention, MoE with a shared
    expert, and the final mixer;
  - the delta net computed token by token, which is exact and slow; a chunked form for long
    prefills comes later;
  - the MTP block is not run.
- **Attention range.** QSA is identical to dense causal attention while a context fits the
  budget: at most 512 complete pools of 4 cells, plus the tail, selects every visible cell.
  This is my reading of `build_qsa_sel` and is **unverified**; the parity test below checks
  it. Until stage 4, longer contexts are refused with an explicit error, not attended
  densely.
- **Parity harness.** Write a tiny `qwen4exp` GGUF with random weights:
  - every tensor kind, in Q8_0, Q5_K, Q4_K and F32;
  - 4 layers: linear, PLE, linear, attention.

  Compare logits at every prefill and decode step with llama.cpp b13132 on the same file. The
  bar is `1e-4` in `f32`, the bar the CPU reference already meets.
- **Done when:** that test passes, along with unit tests of each block against
  straightforward scalar code.

### Stage 3: serve it

- **Scheduler.**
  - Each running sequence gets a recurrent-state slot (the 63 MiB above), allocated once at
    start-up for `max_running` sequences. Allocation happens at start-up, not per token.
  - The paged KV covers the 10 attention layers only.
  - For this model, prefix sharing and n-gram speculation are switched off with a
    `tracing::warn!` and shown in `/metrics`. Neither is silently degraded.
- **Tokenizer.** `engine-core` builds the tokenizer from the GGUF vocabulary with Qwen4's
  pre-tokenizer rules. It is checked against `llama-tokenize` on a fixed text set that
  includes code, CJK, emoji and the special tokens.
- **Chat template.** Qwen4's chat template is added as a built-in template, written from the
  file's Jinja text and checked against llama.cpp's rendering of the same messages.
- **The real model, on the CPU.** Greedy output is compared with `llama-completion` for a few
  fixed prompts. The tokens should be the same; logits are compared within the half-float
  bar.
  - This loads 36 GB mapped on the 64 GB Mac. I ask before each such run and check memory
    and swap first.
- **Done when:** `vortex serve` answers chat requests with this model.

### Stage 4: sparse attention past 2,048 tokens

- **Indexer.** Indexer keys are cached per cell, alongside the KV: the raw key and the pooled
  key. Pooled keys are normed and rotated to their first member. Then come the 4-head
  rectified score, the top blocks plus the tail, and attention restricted to them.
- **Parity.** The parity harness is rerun at contexts of 2,000, 2,100 and 8,000 tokens.

### Stage 5: Metal, then Vulkan

- **New kernels:** the delta-net step, and the chunked prefill form; hyper-connection mix and
  combine; expert-indexed matrix products; the PLE gather; and Q5_K, IQ4_NL and BF16 in the
  matrix kernels (whichever of them the GPU kernels lack).
- **Parity.** Against the CPU reference, at the Gate 3 bar.

### Stage 6: memory and speed

- **Memory.** Experts are kept resident by use, with NVMe reads for the rest, toward the
  ≤16 GB goal.
- **Speed.** Chunked delta-net prefill; prefix reuse with saved recurrent states at block
  boundaries; speculation with the model's own MTP head in place of n-grams; benchmarks
  against llama.cpp on the same machine.

## Open decisions for the owner

1. **Approve stage 1**, the only work proposed now.
2. **Stage 3 runs.** Each of them loads the 36 GB model; I ask before each one.
3. **Stage 6 order.** Memory first (≤16 GB) or speed first. This need not be decided before
   stage 3.
