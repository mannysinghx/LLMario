# Model support: building blocks, with Qwen4 first

- **2026-12-12.** The plan was first written as Qwen4 support (owner: "Start Qwen4 support").
- **2026-12-13.** Rewritten around shared building blocks (owner: "Yes, rewrite it"), so that
  the work done for Qwen4 serves other model families too.
- **2026-12-13.** Capability targets against Ollama and Unsloth added, with stage 10 (owner:
  "Yes, add it").

**Status (2026-12-15):** stages 1 to 7 A-E are built and pushed; stage 8 is in progress. The
current status of every stage is in [PROGRESS.md](PROGRESS.md), "Start here" §3. The paragraphs
and the "Have it?" table just below describe the engine as it was before stage 1 (two recipes);
the stage sections further down record what each stage built. The owner approves each stage
before it starts. Finding 22 of [PROGRESS.md](PROGRESS.md) is where this began.

## The idea

A model file holds weights, and the name of a *recipe*: `general.architecture`, such as
`llama`, `qwen2` or `qwen4exp`. The recipe itself is the order of operations that turns
weights and words into the next word. It is not in the file. Every engine carries recipes in
code: llama.cpp b13132 has 193 files under `src/models/`.

vortex-engine has two recipes today: `llama` and `qwen2` (`engine-core/src/arch.rs`).

- **Shared by every model already:** reading files, weight formats, the paged KV cache, the
  scheduler and the server.
- **Fixed to one model shape:**
  - the forward pass assumes every layer is attention followed by a dense SwiGLU, with one
    residual stream (`LayerWeights` in `engine-backend/src/model.rs`);
  - each backend (CPU, Metal, Vulkan) hard-codes that shape.

The plan changes that:

- a model becomes a **list of layers built from blocks**;
- each block is written once per backend and tested once;
- a recipe becomes a short piece of code that reads the configuration and tensor names and
  says which blocks each layer uses.

Qwen4 is the first model built this way. It is the hardest one in sight and needs most of the
blocks, so once it runs, several other families are mostly a matter of writing their recipe.

## The building blocks

The "Used by" column is taken from llama.cpp b13132's recipe files (`src/models/*.cpp`).

| Block | Have it? | Used by (llama.cpp recipe files) |
|---|---|---|
| RMS norm, rotary embedding (adjacent or half-split pairs), grouped-query attention, dense SwiGLU, optional biases | Yes | `llama`, `qwen2`, and most others |
| Partial rotation (only some dimensions of a head rotated); IMRoPE | No | `qwen4exp` (64 of 256 dimensions) and the Qwen3.5/VL family |
| Query and key RMS norms | No | `qwen3`, `qwen3moe`, `qwen3next`, `qwen35moe`, `gemma3`, `qwen4exp` |
| Attention with a sigmoid output gate | No | `qwen3next`, `qwen4exp` |
| Mixture of experts: router, top-k, renormalised weights | No (the loader only indexes expert slices) | `llama` (Mixtral-style files), `qwen3moe`, `qwen3next`, `qwen35moe`, `qwen4exp` |
| Shared expert with a sigmoid gate | No | `qwen3next`, `qwen35moe`, `qwen4exp` |
| Gated delta net (linear attention with a per-sequence state and a short causal convolution) | No | `qwen3next`, `qwen35moe`, `qwen4exp` |
| Hyper-connections (several residual streams, mixed and recombined) | No | `qwen4exp` (and DeepSeek-V4, per llama.cpp's comments) |
| Hashed n-gram embeddings (PLE) | No | `qwen4exp` |
| Sparse attention indexer (top-k cells) | No | `qwen4exp` |
| GELU feed-forward, norms after attention and feed-forward, sliding-window attention | No | `gemma3` |

Pieces that are not blocks but are shared all the same:

| Shared piece | Have it? | Serves |
|---|---|---|
| Split GGUF sets | No (refused, `engine-weights/src/gguf.rs:333`) | Any large download; big GGUFs are usually split |
| Formats Q5_K, IQ4_NL | Named, not decoded (`engine-backend/src/dequant.rs` decodes F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K) | Most "K-quant" and Unsloth files |
| Tokenizer built from the GGUF vocabulary | No (reads only a Hugging Face `tokenizer.json`) | Nearly every GGUF; most come with no `tokenizer.json` |
| Chat templates | Two built in, no template engine | Every model has its own Jinja template |
| Per-sequence recurrent state slots | No | Every model with delta-net (or other recurrent) layers |
| Parity harness against llama.cpp | For `llama` and `qwen2`, on real files | A tiny random model of *any* recipe, compared with llama.cpp |

## Qwen4 (`qwen4exp`), the first model

**The file.** `/Volumes/ARGUS5/AIPROJECTS/LLMario-models/qwen4-35b-a3b-gguf-ud-q4_k_xl/`
holds Unsloth's UD-Q4_K_XL, in two parts:

- part 1: 24.7 GB, 911 tensors and all the metadata;
- part 2: 11.5 GB, one tensor, `per_layer_token_embd.weight`.

The header was read with a reader written for this purpose. It reads no tensor data and is not
kept in the repository.

**The reference.** llama.cpp b13132's `src/models/qwen4exp.cpp` (1,518 lines, read in full).
Its build at `/Volumes/ARGUS5/AIPROJECTS/llama.cpp-b13132/build/bin` has `llama-completion`,
`llama-tokenize` and `llama-perplexity`. As before, llama.cpp is the check, not a dependency.

| | |
|---|---|
| Layers | 40 in the trunk. Layer 40 is a next-token-prediction (MTP) block, used only for drafting |
| Width | 2,048. Vocabulary 248,320. No BOS token; end of sequence is 248,046 |
| Token mixers | 30 gated-delta-net layers. Every fourth layer (3, 7, …, 39) is full attention: 16 query heads and 2 KV heads of 256, a sigmoid output gate, query and key norms, and IMRoPE on 64 dimensions with base 1e7 |
| Sparse attention | Each attention layer has an indexer: 4 heads of 128, keys pooled in blocks of 4. Attention is restricted to the top 2,048 cells plus the tail |
| Delta net | 16 key heads and 32 value heads of 128. A causal convolution of width 4 over 8,192 channels; a 128×128 state per value head; an output norm gated by a sigmoid |
| Feed-forward | MoE in every layer: 256 experts of width 512, top 8, softmax router, weights renormalised. Plus one shared expert of width 512 |
| Residual | 4 hyper-connection streams. A final mixer acts as the output norm |
| PLE (layer 1) | 16 hashed bigram and trigram heads into a 160,003,584-row table, then a gate and a dilated convolution |
| Formats | F32 (335), Q8_0 (412), Q5_K (65), Q4_K (48), Q6_K (25), BF16 (24), F16 (1), IQ4_NL (2) |
| Tokenizer | GGUF `gpt2` vocabulary, pre-tokenizer `qwen4`; llama.cpp applies its Qwen3.5 rules with `ignore_merges`. The chat template is Jinja, 11 KB |

**Costs.**

- **Recurrent state:** about 63 MiB per sequence, fixed whatever the context length:
  - delta-net states: 60 MiB;
  - convolution tails: 2.9 MiB;
  - the PLE tail: 288 KiB.
- **KV cache:** 20 KiB a token in half floats, because only the 10 attention layers keep one.
- **Weights:** the experts are about 19.5 GB and the PLE table 11.5 GB. A token reads 8 of 256
  experts per layer, and 16 small rows of the table. So the ≤16 GB goal depends on which
  experts stay resident (stage 8), not on the file size.

**One consequence for the scheduler.** Two features become unsound for any model with
recurrent layers, not only Qwen4:

- **Prefix sharing:** reusing cached KV blocks of a shared prompt. A recurrent state cannot
  resume mid-prompt unless it was saved there.
- **N-gram speculation:** its rollback truncates the KV, and a recurrent state cannot be
  truncated.

For such models both features are switched off, with a `tracing::warn!` and a line in
`/metrics`, until stage 8 saves states at block boundaries.

## Capability targets: more capable than Ollama and Unsloth

The owner's bar (2026-12-13): "this should be more capable then unsloth or ollama".

### What the comparison is with

These descriptions come from the projects' own pages, read on 2026-12-13. They are not
measured here.

- **Ollama** wraps llama.cpp and, on Apple Silicon, MLX (MLX by default since v0.30, May
  2026). It can run parallel requests on one loaded model (`OLLAMA_NUM_PARALLEL`). It is
  installed on this Mac (`/usr/local/bin/ollama`, `Ollama.app`).
- **Unsloth** is mainly a training library, and the source of the quantised files used here.
  Unsloth Studio, its local app, chats with GGUF and safetensors models and, by its docs, is
  powered by llama.cpp. It is not installed here.

For speed and memory, the engine to beat is therefore llama.cpp. On every target that can be
measured, Ollama is compared with directly as well.

### What vortex-engine has today, for comparison

- **API:** `POST /v1/chat/completions` (streamed or not), `GET /v1/models`, `/health`,
  `/metrics` (`engine-server/src/lib.rs`).
- **CLI:** `vortex serve` and `vortex bench`.
- **Model families:** two, `llama` and `qwen2`.
- **Not present:**
  - tool calls, JSON-constrained output, embeddings, image input, model download;
  - LoRA adapters: only the cache key reserves a `lora_id` (`engine-kv/src/hash.rs`).

### The targets

Each target is checked by a measurement, not asserted. The rules for measuring:

- **Same conditions:** the same Mac, the same GGUF file, the same prompts and greedy
  sampling. The machine is checked free first (compute scaling, swap and memory pressure).
- **Memory:** footprints are measured with `/usr/bin/footprint`.
- **Records:** results go into PROGRESS.md with the commands that produced them.
- **Tools:** `scripts/bench-llamacpp.py` is extended into one comparison script covering
  llama.cpp and Ollama.

| # | Target | Bar | Comes from |
|---|---|---|---|
| T1 | **One user** | Time to first token and decode speed at least those of llama.cpp and of Ollama, on the same model and file | Stages 7 and 8, measured at the end of each stage from stage 5 on |
| T2 | **Many users and agents** | Total tokens a second for 8 concurrent streams sharing a 4,000-token system prompt, above both, with the margin reported | The Phase 4 design (batching, paged KV, prefix sharing); stage 8 restores prefix sharing for recurrent models |
| T3 | **Big models in small memory** | Qwen4-35B (a 36.2 GB file) answering within a 16 GB footprint, with its speed reported next to llama.cpp and Ollama run on the same machine | Stage 8 (experts resident by use, the rest read from NVMe) |
| T4 | **Long conversations** | A 128,000-token conversation completes, with spill to NVMe, where llama.cpp and Ollama are given the same memory | Stage 6 and the Phase 2 NVMe tier |
| T5 | **Breadth** | Each family on the list passes the parity harness on a tiny model and a check on one real file: `llama`, `qwen2` (today), `qwen3`, `qwen3moe`, Mixtral-style `llama`, `qwen3next`, `qwen35moe`, `qwen4exp`, `gemma3`, then families the owner adds | Stages 2 to 9 |
| T6 | **Features for apps and agents** | OpenAI-compatible tool calls; structured output enforced while decoding, by masking tokens a JSON schema forbids rather than asking in the prompt; per-request LoRA adapters; an embeddings endpoint; `vortex pull` and `vortex run`; image input | Stage 10 |

### Out of scope, on purpose

- **Training and fine-tuning,** Unsloth's main work. An inference engine serves models;
  serving the adapters Unsloth trains is in scope (T6).
- **A desktop app or GUI.** This repository's LLMario app is the user interface; vortex-engine
  is the engine underneath.

## Stages

Every stage ends with:

- its tests;
- `cargo fmt`, `cargo clippy -D warnings` and `cargo test --workspace`;
- a local commit.

The engine CI script runs before any push, and the push is proposed once, for approval.

### Stage 1: read more files (general)

- **Split sets.** `engine-weights` opens split GGUF sets: the metadata from part 1, the
  tensors from every part. Parts are found by the `-0000N-of-0000M` name and checked against
  `split.count` and `split.tensors.count`. An error names any missing or mismatched part.
- **New formats.** `dequant.rs` decodes Q5_K and IQ4_NL, tested on hand-built blocks and
  against llama.cpp's own decoding.
- **Qwen4 configuration.** `engine-core` reads the `qwen4exp` configuration and checks it with
  llama.cpp's limits.
- **Done when:**
  - `vortex` can open the Qwen4 file and print its configuration and tensor table without
    touching tensor data;
  - it still refuses to run the model, with an error naming the missing recipe.

### Stage 2: the forward pass as a list of blocks, with no change in output

- **The new description.** `model.rs` describes a model as a list of layers, each a token
  mixer, a feed-forward and a residual style.
- **The two old recipes.** `llama` and `qwen2` are rewritten as recipes over the blocks the
  engine already has.
- **The backends.** CPU, Metal and Vulkan loop over that list instead of a fixed shape.
- **Done when:**
  - every existing test passes, with **bit-identical** logits before and after on the CPU
    and on each GPU backend;
  - the speed benchmarks of "After Phase 4: speed" show no regression.

  This is the stage that makes everything after it general. It changes no model's output.
- **Done 2026-12-13** (owner: "Yes, start stage 2", then "Yes, go ahead" to the outline).
  `model.rs` has `Layer { mixer: Mixer, ffn: FeedForward }`, with `Mixer::Attention` and
  `FeedForward::SwiGlu`. Each attention block names its KV-cache layer (`kv_layer`), so layers
  without keys and values can follow. `recipe.rs` holds the `dense` recipe of `llama` and
  `qwen2`. One change from the wording above: the residual style is set once for the model
  (`ModelWeights::residual`), not per layer, because Qwen4's hyper-connections cover the whole
  model. Proof: `tests/logits_record.rs` recorded 160 cases (60.1 million logits) on 56e960c,
  covering both CPU paths, Metal, Vulkan, every tiny model and Qwen2.5-0.5B. The restructured
  code matches every value bit for bit; a 1e-4 change to the CPU's attention scale made all 80
  CPU cases fail. Speed: paired runs of the old and new binaries gave Metal 0.995, Vulkan 0.987
  and CPU 0.996. Two identical binaries spread 0.979 to 1.025, so all three are within noise.

### Stage 3: new blocks on the CPU, and a parity harness for any recipe

- **The parity harness.** It writes a tiny GGUF with random weights for *any* recipe and
  compares logits, at every prefill and decode step, with llama.cpp b13132 on the same file.
  The bar is `1e-4` in `f32`.
- **New CPU blocks, each with a unit test against plain scalar code:**
  - query and key norms;
  - partial rotation and IMRoPE;
  - gated attention;
  - mixture of experts with a shared expert;
  - the gated delta net (token by token: exact, not yet fast);
  - hyper-connections;
  - PLE.
- **First proof that the blocks are general.** Two recipes that need nothing beyond these
  blocks:
  - `qwen3`: dense, with query and key norms;
  - `qwen3moe`: experts as well.

  Both pass the parity harness on tiny random models. No real files are needed for them.
- **Part A done 2026-12-13** (owner: "Yes, start stage 3", then "create another branch to
  start the next part"; branch `claude/vortex-stage3-blocks`). Done in two parts; part A is
  the harness, the norm moved out of the blocks, query and key norms, mixtures of experts,
  and the `qwen3` and `qwen3moe` recipes. Part B (partial rotation and IMRoPE, gated
  attention, the delta net, hyper-connections, PLE) is next, only when asked.
  - **Harness:** `scripts/llamacpp-logits.c` (built by hand against llama.cpp b13132, which
    runs on its CPU with keys and values in `f32`) and `tests/llamacpp_parity.rs` (ignored;
    `VORTEX_LLAMACPP_LOGITS=<tool>`). It writes tiny f32 GGUFs with `tokenizer.ggml.model =
    no_vocab`, runs one schedule (two prompts together, a prompt beside decode rows, a draft
    of three, decode steps of three sequences) and compares all 24 decode rows. Largest
    differences on both CPU paths: llama 3.6e-6, qwen2 2.9e-6, qwen3 3.3e-6, qwen3moe 3.1e-6.
    It fails when the code is wrong: a wrong rotary pairing for qwen2 gave 2.8; no query norm,
    no key norm, no renormalising, the smallest experts chosen, one expert too few, or the
    experts shifted by one each gave 0.67 to 3.7, in the affected families only.
  - **Model types:** the RMS norm before each block moved out of the blocks into
    `Layer { mixer_in: Connect, mixer, ffn_in: Connect, ffn }`, with `Connect::Norm` and a
    model `Head::Norm`, so that Qwen4's hyper-connections can take their place
    (`Connect::Hyper`, part B). `AttentionBlock` gained `q_norm`/`k_norm`; `FeedForward::Moe`
    holds a router and the experts as slices of the 3-D expert tensors. `ModelConfig` gained
    `head_dim` (from `attention.key_length`), `qk_norm` and `moe: Option<MoeConfig>`.
    The `dense` recipe became `transformer`, covering all four families.
  - **Changed from the outline:** the shared expert is left out. No recipe of this part has
    one, so no test could reach it; it comes with Qwen4's recipe in stage 4, where the harness
    checks it. `qwen3` and `qwen3moe` are read from GGUF files only (config.json is refused by
    name).
  - **GPU backends:** Metal and Vulkan refuse a model with any of these blocks, naming it and
    stage 7 (`ModelWeights::cpu_only`). The CPU runs them.
  - **Proof the old families are unchanged:** all 160 cases of `tests/logits_record.rs`
    (60.1 million logits, CPU, Metal, Vulkan, Qwen2.5-0.5B) match the stage 2 recording bit
    for bit, after the norm move and again after the new blocks. Speed against the stage 2
    binary (Qwen2.5-0.5B, 12 alternating pairs, same output digest): CPU 1.014 (two identical
    binaries spread 0.897 to 1.072 on the busy machine), Metal 0.998, Vulkan 1.002.

- **Part B done 2026-12-13** (owner: "start next", outline approved with "Yes, build it";
  branch `claude/vortex-stage3-part-b`). Qwen4's blocks as CPU functions of one token, each
  tested against plain `f64` code written from llama.cpp b13132's graph and ggml's CPU kernels:
  - **Rotation:** `rope::imrope_text_table` (IMRoPE for text: llama.cpp gives a text token the
    positions `[p, p, p, 0]`, so pairs on the extra axis do not turn) and `rotate_partial`
    (only the first `rope_dims` of a head turn, half-split). With Qwen4-35B-A3B's sections
    [11, 11, 10, 0] on 64 of 256 dimensions it is exactly plain rotation; tested against
    ggml's loop for four section layouts.
  - **Gated attention** (`cpu/gated_attention.rs`): the packed `[q_h | gate_h]` query split,
    and the output times `sigmoid(gate)`.
  - **Gated delta net** (`cpu/delta_net.rs`): convolution step with history, `silu`, L2 norms,
    `sigmoid` beta, `softplus(a + dt) * A` decay, the delta rule on a transposed state,
    `1/sqrt(head_dim)`, the gated RMS norm (`sigmoid`, not `silu`). Value head `h` reads key
    head `h % num_k_heads`, as ggml does. Chunked runs equal one-shot runs bit for bit.
  - **Hyper-connections** (`cpu/hyper.rs`): grouped norm, down (with the combined or the
    separate inject matrix: same result), up, the gated stream mean, `2 * sigmoid` combine,
    and the copies of the embedding the streams start from. The head mix is the final norm.
  - **PLE** (`cpu/ple.rs`): the n-gram hash (hand-worked values for each EOS rule; 64-bit
    wrapping), the gate `sigmoid(sign(d) sqrt(max(|d|, 1e-6)))`, the dilated causal
    convolution with history, and the residual add.
  - **Changed from the outline, with the owner's OK:** `Connect::Hyper`/`Head::Hyper` and the
    wiring into the forward pass move to stage 4 (nothing would reach them before), and no
    separate llama.cpp check of single blocks: stage 4's parity test on a tiny `qwen4exp` is
    the independent check. **Changed without asking (small):** the matrix products stay with
    the caller, so the functions take projection outputs; the IMRoPE table sits in `rope.rs`
    beside `rope_table` (the GPU backends will upload it), not in a `cpu/rotary.rs`.
  - **Not tested, on purpose:** the delta net's `1/sqrt(head_dim)` output scale, because the
    RMS norm right after it cancels it (up to its epsilon); it is kept to match llama.cpp.
  - **Proofs:** 23 new unit tests (each module allocates nothing, measured by a per-thread
    counting allocator in the crate's unit tests); 18 new mutations (252 to 269) all caught;
    the 160-case logits recording matches stage 2 bit for bit (nothing on the forward pass
    changed).

### Stage 4: the Qwen4 recipe

- **The recipe.** `qwen4exp` is put together from the stage 3 blocks. The MTP block is not run.
- **Sparse attention up to 2,048 tokens.** Up to that length, sparse attention should select
  every visible cell, which would make it the same as dense causal attention. That is my
  reading of `build_qsa_sel`, **unverified**; the parity test checks it. Longer contexts are
  refused with an explicit error until stage 6.
- **Done when:** a tiny random `qwen4exp` with 4 layers (linear, PLE, linear, attention) passes
  the parity harness.
- **Done (2026-12-14, branch `claude/vortex-stage4-qwen4`), on the owner's "Yes, build it"
  to an outline that pulled two parts of stage 5 forward:**
  - **Configuration.** `ModelConfig::qwen4` carries the `qwen4exp` settings; a Qwen4 GGUF now
    opens (`ModelConfig::for_qwen4`). `ModelConfig::kv_layers()` counts the attention layers
    only, and the KV layout uses it (pulled forward from stage 5: the paged KV covers only the
    layers that attend; 10 of the real model's 40).
  - **State slots** (pulled forward from stage 5). `ExecutionBatch::state_slots` (one per row,
    or none; an addition to CLAUDE.md §5.2), `push_row_with_state`, and
    `BackendOptions::state_slots`. The CPU keeps each slot's delta-net and n-gram state and
    window. A row at position 0 starts its slot afresh; any other row must continue exactly
    where its slot stopped (a recurrent state cannot be wound back, so a rejected draft is the
    scheduler's to avoid, stage 5); a batch that breaks a rule is refused before it changes
    anything, and a batch that fails part-way leaves its slots unusable until restarted.
  - **The recipe** (`recipe::qwen4`) reads both layouts the converters write: combined
    (`hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) or separate tensors, flat or 2-D
    norms, an optional table scale. The MTP layers are skipped. Refused by name: safetensors,
    and the merged `ffn_gate_up_exps` (not read yet).
  - **The CPU forward pass** wires the stage 3 blocks: hyper-connected streams around every
    block and as the head, PLE, delta nets, gated attention with partial IMRoPE and the file's
    attention scale, experts with the shared expert (`sigmoid(gate . x)` times a SwiGLU).
    Metal and Vulkan refuse the model by name ("hyper-connections"), as before for stage 7.
  - **Sparse attention.** Contexts up to the indexer's budget (`top_k`, 2,048 cells in the real
    model) run as dense attention; a backend built for a longer context is refused, naming
    stage 6. The reading above is now checked at small scale: llama.cpp ran its indexed path on
    the tiny model (budget 128, keys pooled by 4) and matched dense attention up to 34
    positions. Not checked at 2,048.
  - **Changed from the outline, without asking (small):** the recurrent blocks run token after
    token in batch order, not rows of different slots in parallel (a speed item for stage 8);
    Qwen4 layers without experts are not built, because llama.cpp requires experts in every
    layer of this architecture.
  - **Not tested:** that a batch failing part-way leaves its slots unusable (no failure after
    the checks can be caused in a test); the scheduler passes no state slots yet, so it gets
    the backend's refusal (stage 5 hands slots out).
  - **Proofs.** The llama.cpp harness (`llamacpp_parity.rs`, `qwen4_on_the_cpu_matches_llama_cpp`)
    passes for both tiny layouts (4 layers: delta net, delta net with PLE, delta net, indexed
    attention; 8 experts and a shared expert; 4 streams), three sequences in their own slots
    with a draft row and the PLE end-of-sequence token, both kernel sets: largest difference
    3.6e-6. The earlier models still pass. Because that test needs llama.cpp, its logits for a
    fixed schedule are committed (`tests/fixtures/qwen4-llamacpp.f32`, 10 KB, written by
    `record_the_qwen4_fixture`, which also checks llama.cpp still gives them bit for bit) and
    `tests/qwen4.rs` checks the engine against them on every run, with chunked prefill,
    1 and 4 threads, slot isolation, the slot rules and the refusals. The decode loop allocates
    nothing (`zero_alloc.rs`, 1 and 4 threads). 15 new mutations (270 to 284) all caught. The
    160-case logits recording matches stage 2 bit for bit, and speed on Qwen2.5 is unchanged
    (paired runs, stage 4 over stage 2 median time: CPU 1.002, Metal 0.998).
- **Found for stage 5:** the real file's 65 Q5_K and 2 IQ4_NL tensors are
  decoded since stage 1 but are not matrix formats on the CPU (`SUPPORTED_WEIGHT_DTYPES` in
  `dequant.rs`; `vortex inspect` says "no backend runs it as a matrix"). Stage 5's real-model
  run needs them in the CPU matrix kernels; the plan lists them for the GPUs only (stage 7).
  The Q5_K tensors (9.4 GB) are multiplied: attention, shared expert, hyper-connection
  matrices and all experts of 17 layers. The IQ4_NL tensors (11.8 GB) are the two embedding
  tables (`token_embd`, `per_layer_token_embd`), which are only looked up, never multiplied.
  **Decided (owner, 2026-12-14, "Yes, option 1"):** both are added to the CPU in stage 5 (see
  "CPU formats" there; the stage 5 outline corrects how much work that is). Rejected: waiting for stage 7 (no real-model run until then),
  converting Q5_K at load (about 5 GB more resident memory, against the ≤16 GB goal), and a
  different download of the model.

### Stage 5: serve it (most of this is general)

- **Recurrent-state slots.** One slot per running sequence, allocated at start-up for
  `max_running` sequences, for any recurrent model.
- **KV cache.** The paged KV covers only the layers that attend.
- **Switch-offs.** Prefix sharing and speculation are switched off for recurrent models, as
  described above.
- **Tokenizer.** It is built from the GGUF vocabulary and pre-tokenizer name, for any GGUF.
  It is checked against `llama-tokenize` on a fixed text set: code, CJK, emoji and special
  tokens.
- **Chat template.** Qwen4's is added as a built-in template (see decision 3).
- **CPU formats (owner's decision, end of stage 4).** Q5_K joins the CPU's matrix formats
  (no new kernel is needed: see finding 1 of the outline below).
  Tables that are only looked up (`token_embd`, `per_layer_token_embd`) accept any format
  `dequantize_row` decodes, IQ4_NL included, instead of the matrix check. The format check
  becomes per backend: Metal and Vulkan keep refusing Q5_K by name until stage 7.
- **The real Qwen4, on the CPU.** Greedy output is compared with `llama-completion` on a few
  fixed prompts. This maps 36 GB on the 64 GB Mac, so I ask before each run and check memory
  and swap first.
- **Done when:** `vortex serve` answers chat requests with Qwen4.

#### Stage 5 outline (2026-12-14, for the owner's approval; no code yet)

Owner: "Yes, write outline". Branch `claude/vortex-stage5-serve`, made from 3bf7d51.

**What is general and what is Qwen4's own.** Parts A, B and D serve every model; part C is
Qwen4's alone; part E is the check on the real file.

**Two findings from reading the code for this outline.**

1. **The CPU needs no new multiply kernels for Q5_K.** The "CPU formats" bullet above (and
   my answer to the owner) said Q5_K needs scalar, NEON and AVX kernels. That is wrong.
   `matmul` in `cpu/mod.rs` decodes each weight row to f32 with `dequantize_row`, then takes
   dot products, and `dequantize_row` has decoded Q5_K and IQ4_NL since stage 1. The CPU
   also has no AVX path at all (scalar and NEON only). Part A is therefore a change to the
   format check, plus tests.
2. **Qwen4's chat template would be misread today.** It contains `<|im_start|>`, so
   `ChatTemplate::detect` takes it for plain ChatML. Its own template, read from the file's
   header, also writes a system line `Reasoning effort is set to high.` and opens the reply
   with `<think>`. ChatML writes neither, so the prompt would be wrong with no error. Part C
   fixes this.

**A. Formats (general: every model file with Q5_K matrices or IQ4_NL tables).**

- `engine-backend/src/dequant.rs`: `SUPPORTED_WEIGHT_DTYPES` (formats every backend
  multiplies) is replaced by `DECODED_DTYPES` (what `dequantize_row` decodes: the eight of
  today plus Q5_K and IQ4_NL).
- `model.rs`: `matrix()` and `matrices()` accept any decoded format. Each backend then
  checks the formats it multiplies:
  - the CPU multiplies every decoded format;
  - Metal and Vulkan already choose a kernel per format (`gemv_kernel`) and refuse others by
    name. I check that they do so when the backend is built, for every matrix, and not at
    the first batch, and fix it if not.
- Embedding tables are looked up row by row with `dequantize_row` on every backend, so
  IQ4_NL tables need no kernel anywhere.
- `vortex inspect` stops saying "no backend runs it as a matrix" for these two formats, and
  says "CPU only".
- **Tests:**
  - a tiny model whose matrices are Q5_K and whose embedding is IQ4_NL passes the llama.cpp
    harness. The tensor bytes are random blocks with sensible scales, and llama.cpp reads
    the same bytes;
  - Metal and Vulkan refuse that model, naming Q5_K.

**B. A tokenizer from the GGUF's own vocabulary (general: every BPE GGUF with a known
pre-tokenizer).**

- `engine-weights`: read `tokenizer.ggml.model`, `pre`, `tokens`, `token_type`, `merges`,
  `eos_token_id` and `add_bos_token` (the GGUF reader already reads string arrays).
- `engine-core/src/tokenizer.rs`: `Tokenizer::from_gguf(...)`, built with the `tokenizers`
  crate already in use:
  - a byte-level BPE model from the tokens and merges;
  - a split by the pre-tokenizer's pattern, then byte-level mapping;
  - control and user-defined tokens (`token_type` 3 and 4) as special tokens;
  - `ignore_merges` where llama.cpp sets it.
- **Pre-tokenizers:** `qwen2`, `qwen35` and `qwen4` first, with their patterns copied from
  llama.cpp b13132 `src/llama-vocab.cpp` (MIT). Any other name is refused by name.
  SentencePiece vocabularies (`tokenizer.ggml.model = llama`) are refused too.
- `engine-cli/src/setup.rs`: the tokenizer comes from `--tokenizer`, else a `tokenizer.json`
  beside the model (as today), else the GGUF's vocabulary. `vortex serve` prints which one.
- **Tests:**
  - unit tests on a tiny vocabulary;
  - Qwen2.5-0.5B's GGUF vocabulary gives the same ids as its `tokenizer.json`, on a fixed
    set of texts (code, CJK, emoji, special tokens, runs of spaces and newlines);
  - the real Qwen4 file gives the same ids as `llama-tokenize`, on the same texts. That tool
    loads the vocabulary only (`vocab_only`), so this reads no weights and needs no 36 GB
    load.

**C. Qwen4's chat template (Qwen4 only).**

- `engine-server/src/template.rs` gains `ChatTemplate::Qwen4`, detected by its system line
  and checked before ChatML. It renders as the file's template does for text messages:
  - the system line `Reasoning effort is set to high.` (the template's default);
  - each system, developer (as system) and user message;
  - earlier assistant messages as `<think></think>` plus their content;
  - `<|im_start|>assistant\n<think>` to start the reply.

  Tool messages are refused with an error; tools are stage 10.
- **The reply** contains the model's reasoning, then `</think>`, then the answer. Stage 5
  returns it as it is. Splitting it into a separate reasoning field is stage 10 work, with
  tool calls.
- **Decision 3 stays open.** This is the built-in route. A Jinja engine (`minijinja`) would
  render any model's own template, and needs the owner's word.
- **Tests:** the rendered prompt equals what llama.cpp renders from the file's own template
  for the same messages.

**D. Serving recurrent models (general: Qwen4 now, and `qwen3next` and `qwen35moe` later).**

- `engine-core`: `ModelConfig::recurrent_state_bytes()`, which is 0 for a model with no
  recurrent state.
- `engine-scheduler/src/launch.rs`:
  - `state_slots = max_running` for a recurrent model. The state memory (about 63 MiB a
    sequence for Qwen4, so 1 GiB at the default of 16) is printed at start-up;
  - a Qwen4 `max_context` above 2,048 is refused at launch, naming stage 6, rather than
    batch by batch.
- `engine-scheduler/src/scheduler.rs`:
  - **State slots.** A sequence takes a free slot when it starts to run, and returns it when
    it finishes, is preempted, is cancelled or restarts after a failed read-back. Its rows go
    in with `push_row_with_state`.
  - **Restarts.** A preempted or restarted sequence starts again from position 0, which
    resets its slot (the stage 4 rule). Its state is recomputed rather than resumed.
  - **Prefix sharing is off** for recurrent models: no cached prefix is matched at
    admission, and no request waits for another's prefix.
  - **Speculation is off** for recurrent models.

  Each switch-off is logged once with `tracing::warn!` at start-up and shown in `/metrics`
  (invariant 5). Stage 8 brings both back.
- **Tests** on the tiny Qwen4 (scheduler rig, then the server end to end):
  - output equals a direct backend run;
  - 8 concurrent streams stay apart;
  - preemption and cancellation give the same tokens;
  - slots are reused, and none leaks;
  - prefix sharing and speculation are refused with their warnings;
  - `zero_alloc` covers the scheduler's slot handling.

**E. The real Qwen4, on the CPU.**

- **Greedy output** from `vortex` and from `llama-completion` (b13132, same file), on 3
  fixed prompts, 32 tokens each, compared token by token. A difference is investigated
  before anything else, and a near-tie in the logits is reported with its values.
- **Then one chat request** through `vortex serve`.
- **Before each run:** each run maps 36 GB on the 64 GB Mac. I ask the owner first, and
  check memory and swap.
- **Speed is not a goal of this stage.** Every row is decoded for every batch and the
  delta-net steps run token by token. It is measured and reported with llama.cpp's on the
  same prompts, for stage 8.

**Not in stage 5:**

- the GPUs (stage 7);
- contexts over 2,048 tokens (stage 6);
- speed, prefix sharing and speculation for recurrent models (stage 8);
- the MTP block (stage 8);
- tools, reasoning as a separate field, and other templates (stage 10 / decision 3).

**Order of work.** Each part ends with fmt, clippy, the workspace tests and a local commit:

1. A, then B, then C (independent of each other, and small first);
2. D;
3. the mutation check on the new code and the stage 2 logits recording (no change for the
   earlier models);
4. E, run only on the owner's word.

#### Stage 5 parts A to D: done (2026-12-14, local commits, not pushed)

Owner: "Yes, build it". Branch `claude/vortex-stage5-serve`: 5a9e489 (A), 7809280 (B),
a03c34e (C), 4f1e0c4 (D), then the check record. Part E waits for the owner (see below).

- **A. Q5_K and IQ4_NL on the CPU.** `DECODED_WEIGHT_DTYPES` (10 formats) is what the CPU
  multiplies; `SUPPORTED_WEIGHT_DTYPES` (8) is what every backend multiplies. Metal and
  Vulkan refuse the two new formats by name when they are built, as they already checked.
  `vortex inspect` names them "matrices on the CPU backend only".
  - The oracle agrees on both formats for all four architectures (≤ 2e-4).
  - **Changed from the outline.** The llama.cpp parity bar for quantised models is now 1e-1,
    not 1e-4. llama.cpp rounds the activations to 8 bits before a quantised matrix (ggml's
    `vec_dot_type`: Q8_K for K-quants, Q8_0 for IQ4_NL); the engine multiplies in f32.
    - The same gap shows on the formats that were already supported: Q4_K 2.9e-2, Q8_0
      3.4e-2, Q6_K 2.2e-2. The two new ones give Q5_K 4.3e-2 and IQ4_NL 3.3e-2.
    - The decoders themselves were checked bit-identical to ggml in stage 1.
    - A broken Q5_K high bit gives 4.6, which the bar catches. F32 models still pass at 3.3e-6.
- **B. A tokenizer from the GGUF's own vocabulary.** It is used when no `tokenizer.json` is
  named or lies beside the model: BPE with the file's merges, control and user-defined
  tokens, its pre-tokenizer (`qwen2`, `qwen35`, `qwen4`; `qwen4` takes a whole word that is
  a token before merging), and its first token if the file asks for one. Anything else is
  refused by name. `vortex serve` prints where its tokenizer came from.
  - The Qwen2.5 GGUF tokenizes 15 texts (282 tokens) exactly as its `tokenizer.json` does.
  - `llama-tokenize` (b13132, vocabulary only) agrees on Qwen2.5 (294 tokens) and on the
    real Qwen4 file (276 tokens).
- **C. Qwen4's chat format.** `ChatTemplate::Qwen4`, recognised by its effort line before
  ChatML.
  - Its rendering equals what llama.cpp's own Jinja engine renders from the real file's
    template for the same messages. That was checked through `llama-server --jinja
    --chat-template-file` and `/apply-template`, with the 0.5B model loaded and the Qwen4
    weights not.
  - An ignored test checks that the real file's template is recognised as `qwen4`.
  - Tool messages were already refused by the API.
- **D. Serving models with recurrent state.**
  - `launch` gives the backend one state slot per running sequence and describes their
    memory.
  - The scheduler gives a sequence a free slot when it starts to run, takes it back when the
    sequence ends, is preempted, is cancelled or starts again, and pushes its rows with
    `push_row_with_state`.
  - Prefix sharing and speculation are off for such a model. Each switch-off logs a
    `tracing::warn!` and shows as `vortex_feature_off` on `/metrics`, beside
    `vortex_state_slots` and `vortex_state_slots_used`.
  - A context over the indexer's top_k is refused by the backend, naming stage 6, as before.
  - **Changed from the outline.** Identical blocks that a second sequence computes are still
    merged when they are sealed (the cache's dedup at seal). That saves memory and changes no
    output: the tests compare every token.
- **Checks.**
  - fmt and clippy `-D warnings` are clean; `cargo test --workspace` gives 399 passed,
    0 failed, 42 ignored.
  - Tests with the tiny Qwen4, each matched token for token against the model run alone:
    - the stepped scheduler: 7 requests on 3 slots, a shared prompt, preemption,
      cancellation, speculation asked for;
    - the threaded engine: 8 streams from 8 threads, greedy and sampled;
    - `launch`;
    - a zero-allocation check of its own.
  - Mutations, each caught:
    - 7 of the new scheduler logic;
    - 3 of the template;
    - for A and B: the Q5_K high bit, the `qwen2` pattern used for `qwen4`, and
      `ignore_merges` off.
    - The sources were restored and compared byte for byte.
  - The stage 2 logits recording matches in all 160 cases (60,104,576 logits; CPU, Metal and
    Vulkan; with the Qwen2.5-0.5B model).
- **Found: part E could not run.** The real Qwen4 is a split GGUF set of two files.
  - Part 2 (11.5 GB) holds only `per_layer_token_embd.weight`, in IQ4_NL.
  - `ModelWeights::from_gguf` refused split sets, because every backend addressed a matrix by
    its offset in one mapped file.
  - The owner chose "Read split models" (2026-12-14) over merging the files or deferring E.

#### Split GGUF sets on the CPU: done (2026-12-14, ad974b6, local)

- **What changed.**
  - `Matrix::part` names the file of the set that holds a matrix; `matrix_bytes` and
    `row_bytes` read from that file's mapping. The loader no longer refuses split sets.
  - Metal wraps, and Vulkan uploads, weights from the first file only. So a matrix in a
    later file is one of the things `cpu_only` names, and both GPUs refuse such a model by
    name (stage 7). A set whose later files hold only vectors still runs on them.
- **Checks.**
  - A test-kit splitter cuts any GGUF into a set laid out as `llama-gguf-split` does.
  - Tiny Qwen2.5 models (Q8_0, Q4_K, F16) spread over three files give logits bit-identical
    to one file, with the best SIMD level and scalar.
  - The tiny Qwen4 does the same, laid out as the real file is (its n-gram table alone in
    file 2) or spread over three.
  - Sets cut by llama.cpp's own `llama-gguf-split` (b13132) open (4 and 15 files), and
    every matrix holds the one file's bytes. That test is ignored by default; it needs
    `VORTEX_GGUF_SPLIT`.
  - 6 mutations (reading the first file, forgetting a matrix's or an expert's file, the GPU
    refusal off or too narrow) are each caught.
  - `cargo test --workspace`: 401 passed, 0 failed, 43 ignored. fmt and clippy are clean.
- **Not done yet.** Opening the real file: it reads its vector tensors as well as the header,
  so it waits for the owner's word with part E.

#### Stage 5 part E: the real Qwen4 on the CPU (2026-12-14, owner: "Yes, run part E")

- **How it was run.** Each run had the owner's word and was preceded by a memory and swap
  check; every run is in docs/OPS_LOG.md.
  - Vortex: `crates/engine-server/tests/real_qwen4.rs` (ignored) runs the real split set
    through `launch` on the CPU: the scheduler with its state slots, the GGUF tokenizer and the
    Qwen4 template. It takes 3 prompts (two chats, one plain text) and 32 greedy tokens each.
  - llama.cpp: `llama-server` b13132 on the CPU only (`--device none -ngl 0`), fed the same
    prompt ids through `/completion`, greedy, with its top 2 log-probabilities.
  - **Changed from the outline:** `llama-server` instead of `llama-completion`, so that it
    takes token ids and reports probabilities.
- **Result.**
  - `chat-capital`: 23 of 23 tokens the same, both ending at the model's own stop ("…</think>The
    capital of France is Paris.").
  - `chat-haiku`: 32 of 32 the same.
  - `text-colours`: 22 of 32 the same, then a near-tie:
    - llama.cpp takes " forms" (log-probability −0.986) over " is" (−1.241);
    - vortex takes " is" (−0.886) over " forms" (−1.285).
    - Vortex's per-step log-probabilities (`crates/engine-backend/tests/real_logits.rs`,
      ignored) agree with the engine run at all 22 steps. Vortex had closer calls at steps 7
      and 8 (gap 0.30) where both engines chose alike.
    - **Not yet established:** whether a swing of about 0.65 between the two engines is the
      expected drift or a fault. llama.cpp rounds activations to 8 bits before every quantised
      matrix, and the engine does not (part A). llama.cpp's per-step values for this prompt
      were not kept, so the drift at the other steps is unknown.
- **One chat request through `vortex serve`** (`--backend cpu --context 2048 --parallel 2`).
  - It answered correctly: 43 prompt tokens, 126 reply tokens, ending at its own stop, in 27 s.
  - The server chose the `qwen4` template and the file's own vocabulary by itself. `/metrics`
    showed 2 state slots, none held after the request, and prefix sharing off.
  - **Found:** the reply's `</think>` is a special token and is dropped when the reply is
    decoded. The reasoning runs straight into the answer with nothing between them. Returning
    the reasoning separately is stage 10; until then the boundary is lost.
  - **Fixed:** `vortex serve`'s description put its new state line inside the KV cache line.
    It now follows it, with a unit test.
- **Speed** (not a goal of this stage; for stage 8). Decode on the CPU:
  - vortex: 3.6, 4.8 and 4.0 tokens a second;
  - llama.cpp: 7.1, 10.5 and 12.7.
  - Vortex's first run of the session took 9.3 s to its first token, while the model's pages
    came from the drive.
- **Found: the llama.cpp run filled swap.**
  - While `llama-server` loaded the model (08:09:30 to 08:10:04), macOS created 23 swap
    files of 1 GB. Swap went from 14.9 to 36.3 GB used, and the internal disk's VM volume was
    left with 6.7 GB free.
  - The likely cause, not confirmed from its log, is that llama.cpp's CPU backend repacks
    weights into anonymous memory.
  - Vortex's runs map the file and allocated at most 42 MB. The swap did not grow during them
    after that.
- **Settled (owner: "Yes, rerun it").** llama.cpp was run again with `--no-repack`, so its
  weights stay mapped from the file.
  - It was ready in 6 s, and swap did not grow. That backs up repacking as the cause of the
    earlier jump.
  - It now chooses the same 23 tokens as vortex on `text-colours`, " is" included (−0.992,
    ahead by 0.36; vortex −0.886, ahead by 0.40).
  - Per-step log-probabilities of the chosen tokens differ by 0.052 on average and 0.292 at
    most (step 11). The gaps between the top two choices track each other, including the
    close calls at steps 7 and 8.
  - llama.cpp's own repacked and unrepacked kernels disagree by more than that: " forms" is
    −0.986 in one and −1.446 in the other. The split at step 22 came from llama.cpp's
    repacked arithmetic, not from a fault in vortex.
  - The comparison scripts are `scripts/compare-real-qwen4.py` and
    `scripts/steps-real-qwen4.py`.

### Stage 6: sparse attention past 2,048 tokens

- **Indexer cache.** Indexer keys are cached per cell, raw and pooled, alongside the KV.
- **Selection.** Each token's top blocks plus the tail are selected, and attention is
  restricted to them.
- **Parity.** The harness is rerun at contexts of 2,000, 2,100 and 8,000 tokens.

#### Stage 6 outline (2026-12-14, for the owner's approval; no code yet)

Owner: "Write the stage 6 outline". Branch `claude/vortex-stage6-sparse`, made from 17e2eaf.

**What is general and what is Qwen4's own.** The selection itself is Qwen4's (llama.cpp calls it
QSA). It is written so that another model with a pooled-key indexer (llama.cpp's glm5-next and
hy-v4-flash use the same k-pool scheme) needs only its recipe. The KV layout change is general:
any model can carry extra per-token data in its blocks.

**The rule, as llama.cpp b13132 applies it** (`src/models/qwen4exp.cpp` `build_qsa_sel`,
`src/llama-memory-hybrid-idx.cpp` `set_input_kpool`, read for this outline). Each indexed
attention layer has its own indexer; for a token at position `p` of its sequence:

1. **Keys.** Every token writes a raw indexer key: `index_k_proj · x`, 128 values, with no norm
   and no rotation. llama.cpp stores it in the KV cache's element type (f16 by default).
2. **Pools.** Cells are grouped in fours by position (0–3, 4–7, …). When a group is complete,
   its pooled key is the mean of its four raw keys, RMS-normed with `index_k_norm`, then rotated
   to the position of the group's first cell. It is computed once and kept.
3. **Query.** `index_q_proj · x` gives 4 heads of 128, each RMS-normed with `index_q_norm` and
   rotated to `p`.
4. **Scores.** A pool's score is the sum over the 4 heads of `max(q_h · k_pool, 0)`, times
   `1/sqrt(128)`. The token can see a pool only if all four of its cells are at or before `p`
   (`(p + 1) / 4` pools).
5. **Selection.** The token attends to the cells of its top `min(visible, top_k / 4)` pools
   (512 in the real model), plus the cells of its own incomplete group: `(p + 1) % 4` cells,
   itself included. Attention over the chosen cells is the plain softmax of stage 4; all
   heads of the token share one selection.

**Three findings from reading the code for this outline.**

1. **Dense attention holds up to 2,051 tokens, not 2,048.** Every cell is chosen while
   `(p + 1) / 4 ≤ 512`. The stage 4 check refuses contexts above 2,048, which is safe; stage 6
   removes it.
2. **A token can drop its own cell.** When `p` completes a group, that group is a pool like any
   other and competes in the top 512; there is no tail. Past the budget, a token's own key is
   used only if its pool scores high enough. This is copied as it is, not "fixed".
3. **llama.cpp breaks ties arbitrarily.** Its CPU `top_k` uses `std::partial_sort`, which does
   not say which of two equal scores wins. Scores tie at exactly 0 whenever all four heads are
   negative for two pools at the boundary. Vortex takes the pool that comes first in position,
   and the parity checks below report any tie at a boundary instead of hiding it.

**A. Indexer keys in the KV blocks (general layout, Qwen4 data).**

- `engine-backend/src/kv.rs`: `KvLayout` gains `index_layers` and `index_dim` (0 for every
  model without an indexer, so their blocks are byte-for-byte as today). Each block then also
  holds, for each indexed layer, a raw key per token and a pooled key per group of four.
  Offsets: `index_raw_offset(layer, token)` and `index_pool_offset(layer, group)`.
  - **Cost on the real model:** (128 + 32) half-floats per token per layer, 10 layers: 3.1 KiB
    per token on top of today's 20 KiB (+16%). `vortex inspect` and `vortex serve` say so.
  - The keys move with their block through every tier, the cache file included, with no new
    code. Prefix sharing stays off for Qwen4 (stage 5), so no hashing changes.
  - **Refused by name:** a pool size that does not divide the block size (16 or 32).
- **Why in the blocks, not a buffer per state slot:** a buffer per slot would be simpler, but
  it would be sized for the longest context in every slot. In the blocks, memory grows with
  the tokens actually held, the memory ledger counts it, and stage 7's GPUs read one pool.
- `recipe.rs`: reads `indexer.{q_proj,k_proj,q_norm,k_norm}` of each indexed layer (named
  errors if missing). The next-token-prediction layer's indexer stays unread.

**B. Selection and sparse attention on the CPU (Qwen4).**

- `engine-backend/src/cpu/sparse.rs` (new), with unit tests:
  - `pool_keys`: for each group this batch completes (an earlier chunk may hold the rest), read
    the four raw keys back from the cache (so they carry its rounding, as llama.cpp's do), then
    mean, norm and rotate, and write the pooled key.
  - `score_and_select`: the scores of rule 4, then the top pools in place with
    `select_nth_unstable_by` (ties to the earlier pool), then sorted by position, then the tail.
    The output is a list of cells in position order.
- `cpu/mod.rs` `attention()`: for an indexed layer, the order is: write the batch's keys,
  values and raw indexer keys; pool the completed groups; select per token (one pass over
  the batch's tokens); attend over the selected cells. That keeps the order of llama.cpp's
  graph, so a token sees the groups that earlier tokens of the same batch completed. Dense
  layers are unchanged.
- **The same bits below the budget.** Cells are visited in position order. When every cell is
  chosen, the selected list is `0..=p` and the sums are taken in today's order, so outputs
  below 2,052 tokens stay bit for bit what they are today. A test checks this against
  today's dense path.
- **No allocation per token.** Every buffer is sized when the backend is built: per thread,
  scores for `max_context / 4` pools; per batch token, up to `top_k + 3` chosen cells. The
  attention scratch shrinks from `max_context` to `top_k + 3` scores per head for indexed
  layers. The zero-allocation tests cover a run past the budget.
- `qwen4.rs` `check_context`: the refusal above `top_k` is removed. Contexts up to the file's
  trained length (1,048,576) are accepted; the memory for them is the KV budget's concern, as
  for any model.
- **Unverified, to confirm in llama.cpp's `build_rope` before the code:** that the indexer's
  queries and pooled keys use the same rotation as attention (IMRoPE on 64 of their
  dimensions, base 1e7). Part C would catch it, but I check it first.

**C. Parity with llama.cpp at small scale (no real model).**

- A second tiny Qwen4 fixture with `top_k` 16 and pools of 4, so selection starts at 20
  tokens. llama.cpp runs it with `scripts/llamacpp-logits.c`, as for stage 4, and its logits
  are committed (`tests/fixtures/qwen4-sparse-llamacpp.f32`) so CI needs no llama.cpp.
- The schedule covers:
  - prompts of 19, 20, 21 and 200 tokens (the edges, and well past them);
  - the same 200 tokens prefilled in one batch, in chunks of 7 and of 64, and token by token;
  - two sequences in one batch.
- **Done when:**
  - every logit is within the tolerance stage 4 used;
  - the harness reports no tie at a selection boundary, and the fixture's seed is chosen so
    that there is none (a tie would make llama.cpp's choice, not ours, the question);
  - the existing tiny fixture (`top_k` 128) and the 160-case logits recording still match bit
    for bit.
- **Mutations** (the usual script): the tail length, the visibility of the token's own pool,
  the ReLU, the scale, the pool's rotation position, the tie rule, and the norm before the mean.
  Each must fail a test.

**D. Serving long contexts (general, small).**

- `vortex serve` with Qwen4 accepts `--context` above 2,048. Its default of 4,096 now works
  without `--context 2048`.
- A scheduler test runs a recurrent-state model past the budget through preemption and
  recompute. A preempted sequence restarts from position 0, so its pools are rebuilt.
- `/metrics` and `vortex serve`'s description show the indexer bytes in the KV figures.

**E. The real Qwen4 on the CPU, past the budget (needs the owner's word, as in stage 5).**

- llama.cpp with `--no-repack` (stage 5 part E found that repacking filled swap) and vortex,
  greedy, on prompts of about 2,000 tokens (dense, the control), 2,100 (just past the budget)
  and 8,000 tokens. The text is the repository's own docs, so nothing outside it is needed.
- **Per-step log-probabilities**, compared as in stage 5 (`scripts/steps-real-qwen4.py`): the
  token chosen and the drift at each step. The 8,000-token prompt also hides one fact near
  its start and asks for it at the end, to show that selection finds it.
- **Cost:** a memory and swap check before each run. Prefill speed on the CPU at these lengths
  has not been measured; I time the 2,000-token prompt first and report before the longer
  runs.

**Out of scope.** The GPUs (stage 7, refusing Qwen4 by name as now); speed beyond not
regressing dense models (stage 8); the dropped `</think>` (stage 10).

**Order and gates.** A, then B with C's fixture built alongside, then D. Each part ends with
fmt, clippy and the workspace tests; B and C also with the logits recording and the mutation
script. Then E, only on the owner's word. Nothing is pushed without both local CI scripts and
the owner's word.

#### Stage 6 parts A to D: done (2026-12-14, local commits, not pushed; owner: "Yes, build A–D")

- **Commits** on `claude/vortex-stage6-sparse`:

  | Commit | What |
  |---|---|
  | de6bee2 | A: indexer keys in the KV blocks |
  | e8adf1f | B and C: sparse attention on the CPU, checked against llama.cpp |
  | 268a90a | D: serving long contexts |

- **Checked first, as the outline said:** the indexer's queries and pooled keys are turned by
  `llm_graph_context::build_rope` with the layer's own settings, the same rotation as
  attention's.
- **A.**
  - `KvLayout` gains `index_layers`, `index_dim` and `index_pool`, and the offsets
    `index_raw_offset` and `index_pool_offset`. Other models' blocks are byte for byte as
    before; a unit test checks that the regions tile the block.
  - The recipe reads each indexed layer's indexer into `IndexerBlock` and names a missing
    tensor.
  - `vortex inspect` shows the indexer bytes per token: 3.1 KiB on the real model (a unit
    test of the configuration checks 3,200 bytes).
- **B.** `cpu/sparse.rs` follows the outline's rules.
  - `CpuBackend::sparse_choices()` counts the choices that scored groups, and those a tie of
    scores decided.
  - When every attention layer is indexed, the attention scratch is `top_k + 3` positions per
    head instead of `max_context`.
  - The refusal of contexts past the budget is gone.
- **C.**
  - The fixture model: a tiny Qwen4 with a budget of 16, so attention is sparse from position
    19 on. llama.cpp's logits are committed in `tests/fixtures/qwen4-sparse-llamacpp.f32`
    (276 rows): every position of prompts of 19, 20, 21 and 200 tokens, all in one llama.cpp
    batch, then 4 decodes each.
  - **Against that fixture:** vortex, one token per sequence per batch with all four
    sequences together, is within 1e-4 on both kernel sets and on 1 or 4 threads. It makes
    exactly 200 choices, none of them decided by a tie.
  - **Other checks:**
    - below the budget, the logits equal those of the same weights with dense attention, to
      the bit;
    - past the budget, chunks of 64, 7, 13 and 1 tokens and 1 or 4 threads give the same bits;
    - the zero-allocation test covers the sparse path;
    - the 160-case logits recording still matches (60,104,576 logits, 0 mismatched);
    - llama.cpp reproduces both Qwen4 fixtures to the bit.
  - **Mutations:** ten are added or rewritten (283 and 285 to 293), and all are caught. The
    old mutation 283 tested the refusal and is rewritten to choose the lowest-scoring groups.
- **D.**
  - `vortex serve` now runs Qwen4 at its default context of 4,096 tokens. Its description
    has an indexer line: the budget, the group size and the indexer bytes per token.
  - A scheduler test runs the sparse tiny model past its budget through preemption and
    recompute; every request gives what the model gives alone.
  - The launch test starts Qwen4 past the budget, where it used to check the refusal.
- **Changed from the outline:**
  - **The tiny sparse model has 8 indexer heads, not 2.** With 2 heads a group scores exactly
    0 a quarter of the time. In the first fixture, three positions of the 21-token prompt
    were decided by such ties, and llama.cpp chose differently there (0.10 apart in the
    logits). With 8 heads, no seed from 47 to 58 has a tie. The real model has 4 heads.
  - **No mutation of the score's scale.** Multiplying every score by the same number cannot
    change which groups win, so no test could catch it.
  - **`/metrics` is unchanged.** It counts KV slots, not bytes, and each slot now holds the
    indexer keys.
- **Workspace:** 414 passed, 0 failed, 46 ignored. fmt and clippy are clean.
- **Not done: part E** (the real Qwen4 past 2,048 tokens). It needs the owner's word.

#### Stage 6 part E: the real Qwen4 past 2,048 tokens (2026-12-14, owner: "Yes, run part E")

- **How it was run.** Each run was preceded by a memory and swap check and is in
  docs/OPS_LOG.md. Swap stayed at about 17.9 GB used through every run, llama.cpp's included.
  - **Prompts:** `scripts/long-prompts-qwen4.py` makes them from MODEL_SUPPORT_PLAN.md at
    ce19dee:
    - 2,000 tokens of plain text (dense, the control);
    - 2,100 tokens (sparse from position 2,052 on);
    - a chat of 7,957 tokens: one fact ("the access code for the north gate is 4719"), 7,900
      tokens of the document, then the question.
  - **Vortex, the engine:** `real_qwen4.rs` now takes these prompts (`VORTEX_REAL_PROMPTS`) and
    a context (`VORTEX_REAL_CONTEXT`, 8,192 here). It runs through `launch` on the CPU, greedy.
  - **llama.cpp:** `llama-server` b13132, CPU only, `--no-repack`, `-c 8192`, fed the same ids
    by `scripts/compare-long-qwen4.py llama`, greedy for as many tokens, with its top five
    log-probabilities.
  - **Vortex, step by step:** `real_logits.rs` follows llama.cpp's tokens, so both are
    compared on the same text at every step (`compare-long-qwen4.py steps`). It now takes
    long prompts from a file (`@<file>`) and the context, and feeds the prompt in chunks of
    256.
- **Results:**

  | Prompt | Greedy tokens the same | Top choice the same, following llama.cpp | Chosen token's log-probability, mean / max difference | Sparse choices (decided by ties) |
  |---|---|---|---|---|
  | 2,000 (dense) | 32 of 32 | 32 of 32 | 0.031 / 0.237 | 0 |
  | 2,100 | 23 of 32 | 31 of 32 | 0.066 / 0.207 | 810 (1) |
  | 7,957 (the fact) | 23 of 38 | 36 of 38 | 0.019 / 0.216 | 59,440 (4) |

  - The sparse choice counts are as expected: 49 positions past the budget × 10 layers = 490
    during the 2,100-token prompt, then 10 per decode step.
  - **2,100, step 23:** a near-tie in both engines. llama.cpp has " \n" ahead of " per" by
    0.097; vortex has " per" ahead of " \n" by 0.014.
  - **7,957, the fact:** vortex's thinking ends after 38 tokens and it answers "4719", then
    stops on its own. llama.cpp was given the same 38 tokens; after the split it was still
    thinking, so it had not answered.
  - **7,957, step 23 (open):** llama.cpp has " past" −0.882, " asked" −1.446, " ask" −1.590.
    Vortex has " ask" −0.870, " asked" −1.341, and " past" below that. Two candidates move by
    about 0.5 to 0.7. That is more than at any matched step (at most 0.216), and close to the
    swing between llama.cpp's own repacked and unrepacked kernels in stage 5 (0.46).
  - **7,957, step 28:** llama.cpp has " and" −1.109 just ahead of "." −1.214; vortex has "."
    at −0.672.
  - **Settled (owner: "Yes, settle step 23"): not a fault of selection.**
    - A test-only switch, `CpuBackend::with_dense_attention`, attends to every position and
      does not run the indexer. On the tiny model it gives the dense twin's logits to the
      bit, past the budget too (`dense_attention_by_request_is_the_dense_twin`; mutation 294
      is caught). `real_logits.rs` uses it when `VORTEX_REAL_DENSE=1`.
    - With attention dense, vortex still chooses " ask" at step 23 (−1.005, ahead of " asked"
      −1.372) and "." at step 28. The split with llama.cpp does not come from the positions
      vortex chose.
    - **Sparse vortex is the closer to llama.cpp.**
      - Sparse: 36 of 38 top choices the same, mean difference 0.019.
      - Dense: 35 of 38, mean 0.039, max 0.644. It also splits at step 6, where llama.cpp's
        top two are 0.003 apart.
      - So vortex's selection moves it toward llama.cpp's, which is also sparse.
    - Sparse and dense vortex agree with each other at 38 of 39 steps (mean 0.034, max 0.687).
      The split at step 23 is drift between the engines' arithmetic, as at step 22 of stage 5.
      The dense run took 290 s for the prompt on every thread.
- **Speed** (for stage 8):

  | Prompt | Vortex, time to first token | llama.cpp, prompt |
  |---|---|---|
  | 2,000 | 74.0 s | 15.9 s |
  | 2,100 | 54.4 s | 12.5 s |
  | 7,957 | 215.1 s | 60.4 s |

- **Found and fixed:** `real_logits.rs` ran on one thread (`with_simd`). The 7,957-token
  prompt took 1,754 s there against 215 s through the engine. It now uses every thread, as
  `launch` does. Threads change no bit, so the numbers above stand.

### Stage 7: the new blocks on Metal, then Vulkan

- **One kernel set per block,** for every block above that the GPUs lack, and Q5_K and IQ4_NL
  in the matrix kernels.
- **Recipes come along for free.** Each recipe runs on a GPU as soon as its blocks do.
- **Parity.** Against the CPU reference, at the Gate 3 bar.

#### Stage 7 outline (2026-12-14, for the owner's approval; no code yet)

Owner: "Write the stage 7 outline". Branch `claude/vortex-stage7-gpu`, made from f25907a (the
stage 6 push record).

**Where the GPUs stand.**
- `ModelWeights::cpu_only` (`model.rs`) refuses, by name, on both Metal and Vulkan:
  - matrices in a later file of a split set;
  - hyper-connections, PLE, gated delta-net layers;
  - gated attention, partial rotation, query and key head norms;
  - a query width other than the hidden size;
  - mixtures of experts.
- Today the GPUs run `llama` and `qwen2` only. Their kernels are:
  - norm, the matrix products (gemv for up to 24 tokens, gemm for more), rotation, KV store,
    paged attention (in segments, then combined) and SwiGLU;
  - for Q4_0, Q5_0, Q8_0, Q4_K, Q6_K, F16 and F32.
- **Both backends promise that a token's logits do not depend, in any bit, on the rest of the
  batch.** Every new kernel must keep that promise.

**What the real Qwen4 needs** (read from the file with `vortex inspect --tensors`, header only):
- **Q5_K matrices:** 65 tensors, 9.4 GB. These are the attention projections, the shared
  expert, the hyper-connection matrices, and the experts of 17 of the 41 layers. Today only
  the CPU reads Q5_K.
- **IQ4_NL:** 2 tensors, 11.8 GB, both of them tables that are looked up, not multiplied:
  `token_embd` and the PLE table `per_layer_token_embd`. Both backends already look up
  embeddings on the host, so the GPUs need no IQ4_NL kernel for this file.
- **Everything else** is Q4_K, Q6_K, Q8_0, F32, F16 or BF16. BF16 covers 24 small tensors and
  needs checking in part A.
- **Metal can map the whole file.** This Mac's M4 Max allows a single buffer of 41.7 GB
  (`maxBufferLength`), and the larger of the two files is 24.7 GB. So each file of the set
  can be shared with the GPU as it is, with no copy, as the first file is today.
- **Vulkan copies every weight into device memory.** For this model that means 36 GB of
  memory the program allocates, on a 64 GB Mac. That is the same kind of load that filled
  swap when llama.cpp repacked the model in stage 5.

**Recommended order: Metal first, through the real model; then Vulkan on tiny models.**
Metal shares the model file and is the GPU this Mac has. Each part below is written in MSL,
then the same kernels in GLSL in part F.

**A. Weight formats (general).**
- Q5_K in the gemv and gemm kernels: Metal now, Vulkan in part F.
- IQ4_NL in the matrix kernels too. This file does not need it, but other GGUF files use it
  for matrices; it is cheap next to Q5_K. **The owner decides** whether it comes now or later.
- BF16, if any of the 24 tensors is a matrix the GPU multiplies; to be confirmed when the
  recipe is read.
- **Tests:**
  - each format's decoder against the CPU's `dequantize_row`, bit for bit, on random blocks;
  - gemv and gemm against the CPU within the Gate 3 bar;
  - the two kernel families give the same bits as each other;
  - a `qwen2` tiny model stored in the new format, GPU against CPU.

**B. Attention blocks (general: `qwen3`, and Qwen4's attention layers).**
- Query and key head norms: one RMS norm per head, before rotation.
- Partial rotation, and IMRoPE from the table the CPU builds (`rope::imrope_text_table`,
  uploaded once).
- Gated attention: the packed `[q_h | gate_h]` split, and the output times `sigmoid(gate)`.
- A query width other than the hidden size: only the buffer sizes change.
- **Done when:** the tiny `qwen3` runs on Metal within the Gate 3 bar of the CPU, at every
  prefill and decode step of the parity schedule, and is bit-identical whatever the batch.

**C. Mixtures of experts (general: `qwen3moe`, and Qwen4's experts).**
- **Routing:** the router's product, then the softmax and the top-k on the GPU, so the GPU
  never waits on the host in the middle of a layer.
  - The CPU's tie rule is kept.
  - Rows are grouped by expert in a fixed order, so the grouping depends on the batch but a
    token's sums do not.
- **Expert products:** from slices of the 3-D expert tensors, read in place.
- **Combining:** each token adds its experts in the order the router chose them.
- **The shared expert,** with its `sigmoid` gate.
- **Done when:** the tiny `qwen3moe` runs on Metal within the Gate 3 bar, every row of a batch
  equals that row run alone, and nothing is allocated per batch.

**D. Qwen4's own blocks on Metal.**
- **Gated delta net:**
  - the convolution step with its history;
  - the norms, beta and decay;
  - the delta rule on the state;
  - the gated norm.
  The state slots (63.1 MiB each on the real model) are buffers shared with the host, with the
  CPU's rules for when a slot is cleared. One kernel walks a sequence's tokens in order; a
  chunked prefill equals a one-shot prefill bit for bit, as on the CPU.
- **Hyper-connections:** a stream buffer of 4 × hidden per token, with the grouped norm, down,
  up and combine kernels, and the head mix.
- **PLE:** the table is looked up on the host, as embeddings are, into a buffer shared with
  the GPU. The gate, the dilated convolution and the residual add run as kernels.
- **Sparse attention:**
  - raw and pooled indexer keys written into the KV blocks (stage 6's layout);
  - a scoring kernel over the visible groups;
  - a selection kernel that takes the top groups with the earlier group winning ties, and
    counts the ties as the CPU does;
  - paged attention over the chosen cells, reusing the segment kernels with a list of cells.
- **Split sets:** each file of the set is shared with the GPU whole, and every matrix is read
  from its own file. The `cpu_only` refusal of later files goes for Metal.
- **Done when:**
  - every tiny Qwen4 fixture runs on Metal within the Gate 3 bar of the CPU: the joined and
    split layouts, and stage 6's sparse model past its budget, with no tie;
  - chunks and batch make no difference to a token's bits;
  - the scheduler tests for recurrent models also pass on Metal.

**E. The real Qwen4 on Metal (needs the owner's word, as in stages 5 and 6).**
- **Prompts:** stage 5's three short prompts, and stage 6's of 2,000, 2,100 and 7,957 tokens.
- **Compared with:**
  - vortex on the CPU, per step (the CPU is the reference);
  - llama.cpp b13132 on Metal. Its build has Metal on, and kernels for the gated delta net
    and top-k. Whether it runs `qwen4exp` end to end is **unverified**; if it does not, the
    comparison is with the CPU only.
- **Reported:** the memory footprint (`/usr/bin/footprint`, with the weights mapped), time to
  first token and decode speed against llama.cpp. These are measured for T1 but are not a
  goal of this stage.
- **Cost:** a memory and swap check before each run. Nothing is copied, so swap should not
  move; if it does, the run stops.

**F. The same kernels on Vulkan.**
- The GLSL kernels for parts A to D, built to SPIR-V by `scripts/build-shaders.sh`, under
  Vulkan's rules: no subgroup operations, `precise` where a fused multiply-add is not exact.
- **Done when** every tiny fixture above runs on Vulkan (MoltenVK here) within the Gate 3 bar
  of the CPU. The engine CI's Linux leg runs them too.
- **The real file on Vulkan is not run on this Mac.** It would copy 36 GB into memory the
  program allocates. I recommend it waits for stage 8, where experts stay resident by use, or
  for a Linux machine with a GPU. `cpu_only` keeps refusing split sets on Vulkan until then,
  by name. **The owner decides.**

**Checks for every part:**
- fmt, clippy (with CI's Rust, 1.100.1) and the workspace tests;
- the 160-case logits recording, bit for bit on CPU, Metal and Vulkan, so the old families
  are untouched;
- the zero-allocation tests, extended to the GPU paths the new blocks take;
- mutations for each new kernel (a wrong tie rule, a norm left out, a wrong rotation width, a
  state not carried, the earlier group losing a tie);
- the speed of Qwen2.5-0.5B on Metal and Vulkan against the stage 6 binary, to show nothing
  regressed, as in stage 3.

**Out of scope:**
- speed work on the new kernels beyond not regressing (stage 8);
- prefix sharing for recurrent models (stage 8);
- the next-token-prediction layer (speculation, later);
- the dropped `</think>` (stage 10).

**Order and approval.** This is the largest stage so far. I suggest approving it in three
steps:
1. A to D on Metal, ending with the tiny fixtures (local commits);
2. E, the real model on Metal, on its own word;
3. F, Vulkan.

Nothing is pushed without both local CI scripts and the owner's word.

#### Stage 7 parts A to D: done (2026-12-14, local commits, not pushed; owner: "Yes, build A–D")

Branch `claude/vortex-stage7-gpu`: 55b8349 (A), e4bc83d (B), 7c75e4b (C), 36a2453 (D1, Qwen4's
blocks), e5ea040 (D2, split sets), c475fbe (D3, sparse attention), and the record commit after
them (tie tests, zero-allocation and scheduler tests on Metal, mutations, this record).

**What Metal runs now.** `ModelWeights::cpu_only` became `gpu_refusal(metal)`: Vulkan still
refuses every block below by name (part F); Metal refuses none of them.
- **A. Q5_K** in the gemv and gemm kernels (`deq_q5_k`): 4.1e-6 from the CPU on tiny llama and
  qwen2 models, through both kernel families. **IQ4_NL was not built** (left for the owner's
  word; the real Qwen4 uses it only for the two tables looked up on the host, read from its
  header). **BF16 needed nothing:** the 24 BF16 tensors of the real file are matrices (the PLE
  key and value, the indexers' query and key), and BF16 was already a format every GPU
  multiplies.
- **B. Attention blocks:** query and key head norms (the norm kernel per head), partial and
  IMRoPE rotation from the CPU's table (`rope_dims`), gated attention (`split_query_gate`,
  `output_gate`), queries wider than the hidden size. Tiny `qwen3`: 2.8e-6 from the CPU (f32
  KV).
- **C. Mixtures of experts:** routing on the GPU (`moe_route`: softmax, top-k with the CPU's
  tie rule, normalisation), expert products read in place from the 3-D tensors (the gemv
  kernels' indirect mode), combining in the router's order, the shared expert and its gate.
  Tiny `qwen3moe`: 2.6e-6.
- **D1. Qwen4's blocks** (`qwen4.metal`): hyper-connections (grouped norm, down, mix, combine,
  head mix), the gated delta net (convolution with history, L2 norms, the delta rule, the
  gated norm), PLE (the table looked up on the host; gate, dilated convolution and residual as
  kernels). The state slots' rules moved out of the CPU backend into `state_slots.rs`
  (`SlotBook`), which both backends use. Tiny Qwen4: 1.6e-6 (joined) and 1.9e-6 (split) from
  llama.cpp's fixture.
- **D2. Split sets:** each file of the set is shared with the GPU whole; every matrix is read
  from its own file. A split set's logits are its one-file twin's, bit for bit.
- **D3. Sparse attention** (`sparse.metal`): raw and pooled indexer keys into the KV blocks,
  the indexer's queries, the scores, the selection (earlier group wins a tie; ties counted,
  `MetalBackend::sparse_choices`), and paged attention over each token's chosen positions.
  Stage 6's sparse fixture: 4.2e-6 from llama.cpp and 2.3e-6 from the CPU (f32 keys), 1.5e-5
  from the CPU (f16 keys); 200 choices, none decided by a tie, as on the CPU. Within the
  budget the dense path runs, which is the same attention to the bit.

**Checks** (on the record commit):
- fmt and clippy with CI's Rust 1.100.1 clean; `cargo test --workspace --release`: 430 passed,
  0 failed, 46 ignored.
- The 160-case logits recording (CPU, Metal, Vulkan, Qwen2.5-0.5B) matches bit for bit at D3.
- A token's bits do not depend on the batch or the chunking: Qwen4 dense and sparse, prompts in
  chunks of 64, 13, 7 and 1.
- **Ties, found by the mutations:** the first run left two mutations uncaught, both a tie rule
  that no test reached (random weights never score two experts or two groups the same). Two
  tests now force them: `equal_router_scores_choose_the_earlier_experts` (every router row
  the same) and `metal_equal_group_scores_choose_the_earlier_groups` (indexer keys zero, all
  200 choices ties).
- **Mutations:** 23 new (M295 to M317), and M37 rewritten for part B's attention scale. All
  24 caught.
- **Zero allocations** in the decode loop on Metal (release build): Q5_K, qwen3, qwen3moe, Qwen4
  dense and sparse.
- **Scheduler:** the 8 recurrent-model scheduler tests run on Metal as well as the CPU; 17 of
  17 pass.
- **Speed,** Qwen2.5-0.5B on Metal (`vortex bench`, 8 requests, a 4,000-token system prompt),
  stage 7 c475fbe against stage 6 f25907a, alternating pairs, the same output digest:
  - two rounds of 12 pairs: medians 0.992 (spread 0.985 to 1.003) and 0.996 (0.973 to 1.031);
  - the stage 6 binary against itself: 0.999 (0.987 to 1.006).
  So within noise. The Mac was not idle (load 5 to 8, swap 16 GB in use, 52% memory free).

**Not done:**
- part E (the real Qwen4 on Metal): started, stopped, see below;
- part F (Vulkan);
- IQ4_NL matrices.

#### Stage 7 part E: the real Qwen4 on Metal (2026-12-14, owner: "Yes, run part E"); done

- **How it is run.** `real_qwen4.rs` and `real_logits.rs` take `VORTEX_REAL_BACKEND=metal`
  (default `cpu`), so Metal runs the same prompts the same way as the CPU did in stages 5
  and 6. `scripts/swap-guard.sh` runs a command and stops it if swap grows by 2 GB.
- **First try: refused at once.** "The Metal backend has no kernel for weight format
  iq4_nl": the check that Metal multiplies every matrix counted `token_embd`, which is a
  table read on the host. **Fixed:** the check skips the token embeddings when the output
  projection is a matrix of its own (the real file's is Q6_K), as it skipped the PLE table.
  Tied to the output, which the GPU multiplies, they are still refused.
  `embeddings_read_on_the_host_may_be_in_any_format` covers both, and fails without the fix.
- **Second try: stopped by the guard.** The backend was built in 0.1 s (the files are wrapped
  without a copy, `newBufferWithBytesNoCopy`). Within 10 s swap went from 15.7 GB to 25.5 GB
  used, and the guard stopped the test before the first token. The swap volume went from
  24 GB free to 15 GB.
- **Likely cause (unverified):** a GPU cannot fault pages in during a kernel, so before a
  command buffer runs, macOS makes every buffer it binds resident and wired: here both files,
  36 GB. With about 37 GB free, other programs' memory went to swap. It is not a copy by the
  engine. llama.cpp's Metal backend wraps the file the same way, so it would pay the same.
  Stage 8's "experts resident by use" is the fix for this; until then the real file on Metal
  needs 36 GB of free memory.
- **On hold (owner, 2026-12-14 17:29: "Hold the run").** After the owner freed memory, the
  check found 14.5 GB free or reclaimable and swap at 14.8 of 16 GB; Docker's virtual machine
  had grown to 15.6 GB. The run needs about 40 GB free. Nothing was run.
- **Third try: done (owner, 20:12: "go ahead and stop the docker for now and do the thing").**
  Docker Desktop was stopped (logged in OPS_LOG with how to undo it). At 20:20, 34.9 GB was
  free or reclaimable, the compressor held 3.2 GB and swap 5.2 GB. Every run below was under
  the 2 GB guard, and swap did not move in any of them (5,151 to 5,155 MB at start, end and
  peak). So the second try's stop came from memory held by other programs, Docker above all.
- **The three short prompts** (stage 5's): Metal's tokens are the CPU's in all three, id for
  id (23, 32 and 32 tokens), and the same again on a second run.
- **The long prompts** (stage 6's, context 8,192):
  - 2,100 tokens: 32 of 32 the CPU's; 7,957 tokens: 38 of 38, and the answer "4719";
  - 2,000 tokens: 30 of 32, then a near-tie. `real_logits` on Metal, following the CPU's
    tokens: at step 30 three tokens are within 0.3 of each other on both backends (the
    CPU's top is at −1.13, Metal's at −1.10; Metal's first choice, 6891, is third on the
    CPU). Over the 32 steps, the chosen token's log-probability differs from the CPU's by
    0.016 on average and 0.19 at most (at that step). For scale, the CPU and llama.cpp
    differed by 0.02 to 0.07 on average and 0.24 at most in stage 6. Not a fault.
- **Speed and memory on Metal** (one run each; warm, after a first run paged the file in):

  | | vortex | llama.cpp b13132 |
  |---|---:|---:|
  | Prefill, 2,000 tokens | 62 t/s (32.2 s to the first token) | 1,216 t/s (`llama-bench pp2000`) |
  | Decode | 14.5 to 15.3 t/s (short prompts) | 73.7 t/s (`tg32`) |
  | Footprint at peak (`/usr/bin/footprint`, 2 s samples, mapped weights not counted) | 878 MB | 482 MB |

  Vortex's prefill is about 20 times slower and its decode about 5 times slower; vortex's
  numbers include tokenizing and sampling, llama-bench's do not, so the decode gap is a
  little smaller than shown. The first, cold run decoded at about 7 t/s while the file was
  paged in. Against the CPU (stage 5 and 6 runs), Metal is 2.3 times faster at prefill and
  3 times faster at decode. Closing the gap with llama.cpp is stage 8's work.

### Stage 8: memory and speed

- **Memory.** Experts are kept resident by use, with the rest read from NVMe, toward the
  ≤16 GB goal. This serves every MoE model.
- **Prefill.** A chunked delta-net prefill.
- **Prefix reuse.** Recurrent states are saved at block boundaries, so prefix sharing comes
  back for recurrent models.
- **Speculation.** Speculation with Qwen4's own MTP head.
- **Benchmarks.** Against llama.cpp on the same machine.

#### Stage 8 outline (2026-12-15, for the owner's approval; no code yet)

Owner: "Write the stage 8 outline". It would go on a new branch, `claude/vortex-stage8`, made
from the commit that records this outline.

**Where it stands** (stage 7 part E, the real Qwen4 on this M4 Max, both engines on Metal):

| | vortex | llama.cpp b13132 |
|---|---:|---:|
| Prefill, 2,000 tokens | 62 t/s | 1,216 t/s |
| Decode | about 15 t/s | 74 t/s |
| Memory the run needs free | about 36 GB (the whole file) | not measured |

**What the real file holds** (from `vortex inspect --tensors`, header only):
- **Routed experts: 21.4 GB.** 40 layers of 256 experts. One expert (gate, up and down) is
  1.9 to 2.3 MB. A token uses 8 per layer, about 0.7 GB of expert weights a token.
- **The two lookup tables: 11.8 GB** (`token_embd` and the PLE table, IQ4_NL). Each token
  reads a few rows on the host.
- **Everything else the GPU multiplies: 2.4 GB** (attention, delta net, shared experts,
  hyper-connections, norms, and the 0.4 GB output matrix).
- **Layer 40, the MTP block: 0.6 GB,** never run today.

**What the code does today** (read from `metal/mod.rs`, `metal/gpu.rs`,
`shaders/metal/qwen4.metal`):
- **One command buffer per batch** and one wait. The time is in the kernels, not in round
  trips to the host.
- **Experts are multiplied one (token, choice) row at a time.** `gemv_experts` runs a
  matrix-vector product for each of the batch's `tokens × 8` rows. Each row reads its
  expert's weights again, so a 512-token chunk reads about 4,096 expert slices
  (about 8.6 GB) per layer, where grouping rows by expert would read each slice it uses once.
  This is the likely main cost of prefill (unverified until part A measures it).
- **The delta rule runs one threadgroup per value head,** a thread per row of the head's
  state, and walks the tokens one after another. Each token reads and writes the whole state
  in device memory, twice. Neighbouring threads touch addresses a row apart (128 floats), so
  their loads are not combined. Likely a large cost in both prefill and decode (unverified).
- **Each file of the set is one GPU buffer,** tables and all. Stage 7 part E's stop suggests
  macOS keeps a bound buffer resident in full (unverified). If so, the 11.8 GB of tables and
  the 0.6 GB MTP layer are held in memory for no kernel.
- **Kernels run one after another.** The encoder is serial, and a decode token is about
  1,000 small kernel calls.

**A. Measure first (no change in output).**
- **A kernel profile.** A test-only mode runs every kernel call in its own command buffer
  and adds the GPU time up by kernel kind. It runs on Qwen2.5-0.5B and on the tiny Qwen4,
  then on the real file for one short and one 2,000-token prompt.
- **What memory a run holds.** Wired and resident memory (`vm_stat`, `/usr/bin/footprint`)
  before and during a run, for vortex and for llama.cpp.
- **Settle the residency question:** a test that binds a large buffer no kernel reads, and
  checks whether wired memory grows by its size.
- **Done when** a table says where a prefill and a decode step spend their time, and
  whether bound buffers are held whole. The rest of this outline is re-ordered by that table.

**B. Prefill speed.**
- **Experts grouped by expert.** The router's picks are counted and sorted by expert on the
  GPU, in a fixed order. Then one tiled matrix product per expert runs over its tokens,
  reading the expert's weights once per tile.
  - A token's sums keep their order, so its bits do not depend on the batch. The gemv and
    gemm families already give the same bits (stage 7 part A).
- **A faster delta rule that keeps the bits:**
  - the state laid out so neighbouring threads read neighbouring floats;
  - each row held in registers across the batch's tokens, read once and written once;
  - the gated norm moved to its own kernel, so a head's rows can be split over several
    threadgroups.
- **A chunked delta rule (the stage 8 note).** This is the form fast prefill usually takes.
  But it adds in a different order from the one-token rule used at decode, so a token
  prefilled and the same token decoded would differ in their last bits. Today they are
  equal. **The owner decides** whether that is acceptable within the Gate 3 bar. I recommend
  trying the bit-keeping kernel first and measuring.
- **Matrix tiles on Apple's SIMD-group matrix instructions** (part of the Metal language), if
  part A shows the dense matrices matter.

**C. Decode speed.**
- **Fewer, larger kernel calls:**
  - gate and up read in one kernel;
  - SwiGLU and the residual add done at the end of the product that feeds them;
  - norms fused where they feed one product.
- **Independent calls run side by side.** A concurrent encoder with explicit barriers, for
  example the query, key and value products, or the shared and routed experts.
- **The delta rule from B,** which decode uses once per token per layer.

**D. Memory: weights resident by use, toward ≤16 GB.**
1. **Bind only what kernels read.** GPU buffers cover the ranges the matrices are in, not the
   host-read tables or the MTP layer. If part A shows bound buffers are held whole, this
   alone takes the run from 36 GB to about 24 GB, with no change in output.
   **Corrected by part A (2026-12-15):** the file's second part (the 11.5 GB PLE table)
   holds no matrix, so no kernel ever reads its buffer and it was never wired. The run
   wired the first part whole, 24.7 GB. On this file D1 saves about 0.9 GB; on a one-file
   copy of the same model it would save about 12 GB. See "Stage 8 parts A and D1".
2. **An expert cache.**
   - **Slots:** a fixed GPU buffer of expert slots, its size set by an option (for example
     `--expert-cache-gb`). Everything else stays resident: about 2.4 GB plus the KV pool and
     the state slots.
   - **Per MoE layer:**
     - the router runs on the GPU, and the command buffer ends there;
     - the host reads the picks and loads the missing experts into free slots, through
       engine-kv's `F_NOCACHE` read pool (4 KiB-aligned reads), evicting the least recently
       used and never a slot the batch uses;
     - the next command buffer multiplies through a table of slots.
   - **The price:** 40 waits per batch instead of one, and SSD reads on misses. A token that
     missed every expert would read about 0.7 GB, about 0.1 s at 6 GB/s. The hit rate decides
     the speed, so part D reports it.
   - **Not silent:** a cache too small for one batch's experts is an error that names the
     size it needs, not a slow fallback.
   - **The CPU backend** maps the file. Its pages are clean and macOS can drop them, so it
     may need no cache. Part A's memory measure says whether it does.
3. **Done when** the real Qwen4 runs on Metal with at most 16 GB resident in all, with the
   same tokens as today. Its speed and hit rate are reported at several cache sizes.

**E. Prefix reuse for recurrent models.** Today prefix sharing is off for Qwen4: its
delta-net state cannot be resumed from cached KV blocks.
- **Snapshots** of the state are stored at chosen boundaries and kept in the KV tiers.
- **The cost:** a snapshot is 63 MiB, so one per 16-token block is too many. I suggest one at
  the end of each shared prefix the scheduler sees, as with a system prompt. **The owner
  decides** the rule.
- **Done when** Gate 4's test (8 streams sharing a 4k system prompt) passes on the tiny Qwen4,
  with prefix hits, and outputs equal to runs without sharing.

**F. Speculation with the MTP layer.**
- **Layer 40 drafts tokens.** The n-gram speculation's rollback already exists for KV.
- **Recurrent state cannot be rolled back,** so a draft step keeps a copy of the state to
  return to.
- This is the largest risk to the bits rule, so it comes last.

**G. Benchmarks.**
- **Same machine, two engines:** vortex against llama.cpp b13132, on CPU and Metal, with
  Qwen2.5-0.5B and the real Qwen4.
- **What is measured:**
  - prefill at 512, 2,000 and 8,000 tokens;
  - decode;
  - footprint and wired memory;
  - 8 concurrent streams (the engine's multi-agent mission).
- A check of the Mac before each run, as before. The real file needs Docker stopped, on the
  owner's word each time.

**Checks for every part:**
- fmt, clippy (Rust 1.100.1) and the workspace tests;
- the 160-case logits recording, bit for bit;
- a token's bits independent of its batch, on every new kernel;
- the zero-allocation tests (the expert cache allocates only at start);
- mutations for each new kernel;
- the stage 7 real-file runs repeated (three short and three long prompts), with the same
  tokens as stage 7 part E;
- Qwen2.5-0.5B's speed against the stage 7 binary, so nothing regresses.

**Out of scope:** Vulkan (stage 7 part F); new families (stage 9); features (stage 10).

**Proposed order:** A, then D1 (cheap, and it may halve the memory), then B and C (the
largest gap), then D2, G, E and F. Approval in steps, as in stage 7:
1. A and D1;
2. B and C;
3. D2 and G;
4. E and F.

Each real-file run needs Docker stopped and the owner's word. Nothing is pushed without
both local CI scripts and the owner's word.

**Decisions for the owner:**
1. The order: the one above, or memory (D) before speed (B, C).
2. Whether a chunked delta rule may make a prefilled token differ in its last bits from the
   same token decoded (B).
3. Speed targets. I suggest, on the real Qwen4 on Metal, prefill within 2 times and decode
   within 1.5 times of llama.cpp.
4. The snapshot rule for prefix reuse (E).

#### Stage 8 parts A and D1 (2026-12-15, owner: "Yes, start A and D1"): done

Branch `claude/vortex-stage8`, made from 56a38c0.

**A1, the profile mode** (`metal/gpu.rs`, `metal/mod.rs`):
- `MetalBackend::set_profile(on)` runs every kernel call in a command buffer of its own and
  adds its GPU time to its kernel. `profile()` lists the kernels by time; `gpu_seconds()`
  is the GPU time of the batches with the mode off.
- The kernels and their order are unchanged, so the bits are too:
  `the_profile_mode_gives_the_same_bits_and_a_time_per_kernel`. Off, a call costs one
  flag check.
- `real_logits.rs` prints both, for the prompt and the steps after it, with
  `VORTEX_REAL_PROFILE=1`. `VORTEX_REAL_CHUNK` sets the prompt's chunk (the server's is 512).
  A model without recurrent state (Qwen2.5) now runs there too.

**A2, what macOS holds for a GPU buffer over a mapped file**
(`residency_of_a_bound_file_buffer` in `metal/gpu.rs`, ignored; 2 GiB files written uncached
on the build image, removed after):

| A command buffer that binds the 2 GiB buffer and | file in memory | wired memory |
|---|---:|---:|
| reads none of it | 0 | +0 |
| reads its first 64 MiB, 200 times | 2,048 MiB | +2,225 MiB |
| reads its first 1 GiB, 200 times | 2,048 MiB | +2,219 MiB |

- Once a kernel reads any of such a buffer, macOS reads in and wires all of it. It stays
  wired while the buffer lives, and is released within 2 s of the buffer being dropped.
- **So for the real Qwen4:** its first file (24.7 GB) is wired whole once the first kernel
  runs. Its second file, the 11.5 GB PLE table, is read on the host only, so it is never
  wired. Stage 7 part E's stop was 24.7 GB being wired while other programs (Docker's
  15.6 GB virtual machine above all) held the rest. The real-file runs below agree: wired
  memory rose by about 23 GiB, not 34.
- **For part D2:** wiring goes by buffer, not by page read, and ends when the buffer is
  dropped. An expert cache can therefore hold its budget in buffers of its own; experts
  shared from the file in one large buffer would all be wired.

**D1, only the ranges kernels read are shared** (`metal/mod.rs`, `weight_spans`):
- The matrices the kernels read are merged into ranges across gaps of at most 1 MiB and
  widened to whole pages; each range is one buffer. Host-read tables and unused layers lie
  outside them. A matrix call passes its offset within its range.
- A layer's experts must lie in one range (they are read at a stride from the first); a
  file where they do not is refused by name.
- On the real file (from its header): two ranges, 23.8 GB, against the 24.7 GB of its first
  file wired today. Not yet run on it.
- Tests: `weight_spans_cover_the_matrices_in_whole_pages_and_skip_wide_gaps` (unit), and
  `a_table_read_on_the_host_is_not_shared_with_the_gpu`, where the fixture now writes a
  2 MiB host-read table between the matrices.

**Review.** An adversarial review (four reviewers, each checked by a verifier) found six
real issues, all fixed: `real_logits` asked a model without state for a state slot;
`memory-sample.py` could match itself; the D1 test's table lay at the start of the file;
the clamp to the mapped length had no test (mutation M321 survived); the residency
experiment's unread case read past a 16-byte buffer; and the profile mode's behaviour when
a batch fails part-way was not documented. Two further findings were refuted.

**Checks** (after the fixes): fmt and clippy (Rust 1.100.1) clean; workspace 434 passed, 0
failed, 47 ignored; the 160-case logits recording bit for bit (CPU, Metal, Vulkan through
MoltenVK, Qwen2.5-0.5B); zero allocations; mutations M312 (rewritten for the ranges) and
M318 to M322, all caught.

**Qwen2.5-0.5B on Metal** (2,000-token prompt in chunks of 512, then 32 steps):
- Prompt 0.6 s, of which the GPU 0.41 s. By kernel: Q5_0 tiles 47%, attention 22%, Q6_K
  and Q4_K tiles 11% and 10%.
- A step 3.75 ms, of which the GPU 2.9 ms, in 362 kernel calls. Matrix-vector products
  73%, attention 14%, norms 5%.

**The real Qwen4 on Metal** (2026-12-15 06:04 to 06:06, owner: "Yes, run them"; Docker
stopped, swap flat at 4,023 MB in every run; `memory-sample.py` beside each):

- **D1 on the real file:** the 2,000-token prompt of stage 7 part E (chunks of 256), then its
  32 steps. All 33 step lines are identical to part E's Metal run. Prompt 31.2 s (GPU
  19.3 s); 32 steps 2.15 s (GPU 2.03 s), about 15 tokens a second, as before.
- **Memory:**

  | Run | Wired memory, rise at peak | Footprint at peak |
  |---|---:|---:|
  | vortex, 2,000 tokens, profile off | 23,213 MiB | 544 MiB |
  | vortex, 2,000 tokens, profile on | 23,407 MiB | 725 MiB |
  | vortex, 32 tokens, profile on | 23,819 MiB | 724 MiB |
  | llama.cpp b13132, `llama-bench -p 2000 -n 32 -r 1` | 23,433 MiB | 482 MiB |

  - The rise is the machine's wired memory, so other programs move it by a few hundred MiB;
    the runs are alike within that. The model's ranges are 22,726 MiB; the rest is the KV
    cache, the state and the scratch buffers.
  - vortex now wires what llama.cpp wires. The run before D1 was not sampled, so D1's
    saving here (the ranges against the whole first file, about 0.8 GiB) is from the
    header, not measured.
  - llama.cpp on this run: 1,211 tokens a second for the prompt, 73.6 for the steps.
- **Where the GPU time goes** (profile mode, chunks of 512):

  | 2,000-token prompt, 18.6 s of GPU time | share | | a step after it, 79 ms | share |
  |---|---:|---|---|---:|
  | experts' matrix-vector, Q4_K | 35.5% | | `moe_route` | 40.4% |
  | experts' matrix-vector, Q5_K | 32.0% | | matrix-vector, Q8_0 (412 a step) | 22.9% |
  | experts' matrix-vector, Q6_K | 11.1% | | matrix-vector, Q6_K | 8.3% |
  | `delta_rule` | 9.8% | | `moe_shared_gate` | 7.7% |
  | tiles, Q8_0 | 7.4% | | matrix-vector, Q4_K and Q5_K | 11.8% |
  | everything else | 4.2% | | everything else | 8.9% |

  - **The prompt:** the experts are multiplied one (token, choice) row at a time, so each
    expert's weights are read once per token that chose it: 79% of the time. Grouping the
    tokens by expert and using tiles (part B) is the first change.
  - **A step:** `moe_route` takes 0.8 ms a call, 32 ms of each 63 ms step on the GPU. It
    runs one thread per token, which walks the 256 experts once for the softmax and then
    again for each of the k choices, checking the earlier choices each time. A routing
    kernel that uses a threadgroup per token is the first change; the outline did not name
    it, and it belongs in part C; `moe_shared_gate`
    (0.15 ms a call) is the same shape.
  - The 32-token prompt's steps give the same table within 1%.
  - Profile mode adds a command buffer per call: its totals are 25% above the GPU time of a
    normal step and 4% below a normal prompt's (chunks of 256 there). The shares, not the
    sums, are the result.
- **Inputs:** the prompt and its steps are the ids of stage 7 part E
  (`scripts/long-prompts-qwen4.py`, the dense 2,000-token prompt); the 32-token prompt is
  its first 32 ids.

#### Stage 8: a faster `moe_route` (2026-12-15, owner: "Yes, moe_route first")

Part A found that `moe_route` took 40% of a step's GPU time on the real Qwen4: 0.8 ms a call.

- **The kernel** (`shaders/metal/moe.metal`) now runs one SIMD group per token instead of
  one thread:
  - each lane holds every 32nd expert;
  - the largest score is `simd_max` of each lane's `fmax`;
  - the softmax's sum is still added in increasing expert order, every lane adding all the
    values through `simd_shuffle`;
  - each of the k picks is a `simd_max` and `simd_min` over the lanes, with the old rule
    kept: the first untaken expert if its probability is a NaN, otherwise the largest that
    is not, ties to the lower index. The values come from the lanes that hold them, so they
    keep their bits.
  - A lane marks its taken experts in a 64-bit mask, so a model may have at most 64 × 32 =
    2,048 experts. More is refused by name when the backend loads (`route_fits`). The
    real Qwen4 has 256.
- **The same bits as before:** `the_simd_group_route_gives_the_bits_of_the_one_thread_route`
  compiles the old kernel (kept as `metal/moe_route_serial.metal`, used only by this test) in
  its place. Over 108 cases (1 to 2,048 experts, k from 1 to 64, with ties, NaNs,
  infinities, zeros of both signs and probabilities that come out as 0), the probabilities,
  picks and weights are the same bits.
- **Speed** (256 experts, k = 8, GPU time a call in profile mode):

  | Tokens | One thread a token | One SIMD group a token |
  |---:|---:|---:|
  | 1 (a step) | 996 µs | 25 µs |
  | 512 (a prompt chunk) | 696 µs | 34 µs |

- **On the real Qwen4** (2026-12-15 06:53 to 06:55, owner: "Yes, run it"; Docker stopped,
  swap flat at 3,815 MB): the 2,000-token prompt of stage 7 part E, then its 32 steps.
  - All 33 step lines are identical to part E's Metal run, with profile mode off and on.
  - Steps: 2.15 s → 1.34 s for 32 (about 15 → 24 tokens a second); their GPU time 2.03 s →
    1.23 s. The prompt is unchanged (31.3 s, GPU 19.1 s). Wired memory rose 23,477 MiB;
    footprint 544 MiB.
  - Profiled, `moe_route` fell from 1.026 s to 0.035 s over the 32 steps (40.4% → 2.2%).
    A step's GPU time now goes to Q8_0 matrix-vector products 36.8%, Q6_K 15.5%,
    `moe_shared_gate` 12.3%, Q4_K and Q5_K 19.0%.
  - llama.cpp on this file gives 73.6 tokens a second.
- **Checks:**
  - fmt and clippy (Rust 1.100.1) clean;
  - workspace 436 passed, 0 failed, 47 ignored;
  - the 160-case logits recording bit for bit, and zero allocations (neither has an MoE
    model; the Metal MoE parity tests do);
  - mutations M323 to M330, all caught.
- **Review:** three reviewers (exact results, Metal execution, Rust and tests), each checked
  by a verifier. One confirmed finding, in the test: a case said to give probabilities below
  the smallest normal float did not. It now spans that boundary. A measurement showed this
  GPU gives 0 below it, and the test's comment says so.
- `moe_shared_gate` (7.7% of a step) has the same one-thread shape. It was not changed.

#### Stage 8: a faster `moe_shared_gate` (2026-12-15, owner: "Yes, do it")

After the new `moe_route`, `moe_shared_gate` took 12.3% of a step on the real Qwen4: 151 µs
a call. It computes sigmoid(gate · x) per token as one fma chain in column order.

- **The bits forbid a parallel sum:** a chain of fmas has no reordering that gives the same
  bits. So the chain stays serial and only the reading changes.
  - One SIMD group per token copies up to 1,024 columns of x and of the gate vector into
    threadgroup memory, side by side.
  - Lane 0 then runs the same chain, reading 16 columns into registers before their 16
    steps, so no step waits on a read.
- **Steps tried** (GPU time a call for 2,048 columns, in profile mode):

  | Kernel | 1 token | 512 tokens |
  |---|---:|---:|
  | one thread a token (before) | 151 µs | 131 µs |
  | a SIMD group, values passed by `simd_shuffle` | 199 µs | 176 µs |
  | a SIMD group, threadgroup memory, one column a step | 112 µs | 218 µs |
  | the same, 8 columns read ahead | 35 µs | 62 µs |
  | the same, 16 columns read ahead (kept) | 29 µs | 52 µs |

  - The one-thread kernel's time for one token was 520 µs in the first, cold measurement
    and 151 µs after; 151 µs is what the real Qwen4's profile showed.
- **The same bits as before:**
  - `the_simd_group_shared_gate_gives_the_bits_of_the_one_thread_gate` compiles the old
    kernel (kept as `metal/moe_shared_gate_serial.metal`, test only) in its place and
    compares the gates bit for bit. It covers 10 widths from 1 to 4,101 columns (a block of
    16, a SIMD group and a chunk, each with and without a remainder) and a gate vector away
    from the start of its buffer.
  - Most of its tokens give gates that the order of the sum changes, which the test checks
    on the host: spread values, products that cancel, and spread values mixed with
    subnormals or zeros of both signs. The rest check a NaN, an infinity, any bit pattern
    and a saturated gate.
- **Checks:**
  - fmt and clippy (Rust 1.100.1) clean;
  - workspace 437 passed, 0 failed, 47 ignored;
  - zero allocations;
  - mutations M331 to M336, all caught.
- **Review:** three reviewers, each checked by a verifier. Two confirmed findings, both in
  the test, both fixed:
  - its "cancelling", subnormal and zero inputs gave gates of exactly 0, 0.5 or 1, so they
    could not tell one order of the sum from another;
  - one assertion could not fail.
- **On the real Qwen4** (2026-12-15 08:12 to 08:13, owner: "Yes, run it"; Docker stopped,
  swap flat at 3,807 MB): the 2,000-token prompt of stage 7 part E, then its 32 steps.
  - All 33 step lines are identical to part E's Metal run, with profile mode off and on.
  - Steps: 1.34 s → 1.23 s for 32 (about 24 → 26 tokens a second); their GPU time 1.23 s →
    1.11 s. The prompt is unchanged (31.8 s, GPU 18.9 s). Footprint 544 MiB.
  - Profiled, `moe_shared_gate` fell from 0.193 s to 0.047 s over the 32 steps (12.3% →
    3.5%), 37 µs a call.
  - A step's GPU time now goes to the matrix-vector products: Q8_0 41.3%, Q6_K 15.9%, Q4_K
    10.7%, Q5_K 10.5%.
  - Since part A, decode went from 2.15 s to 1.23 s for 32 steps: about 15 → 26 tokens a
    second. llama.cpp gives 73.6 on this file.

#### Stage 8: why the Q8_0 matrix-vector kernel takes 41% of a step (2026-12-15, owner: "Yes, profile Q8_0"); measured, no code changed

**The calls:** the real Qwen4 has 412 Q8_0 matrices (1.86 GB), each read once per step:
- 16 shapes: the hyper-connection matrices, the shared expert, the delta-net and attention
  projections, and the output's hyper-connection pair;
- the largest is `attn_qkv_gate`, 12,288 × 2,048, 26.7 MB, 30 of them.

**The cause: every threadgroup reserves 16 KiB of threadgroup memory.**
- The small-batch kernels (`fused_dequant_gemv.metal`) declare `part[GEMV_PARTS]`: 4,096
  floats, 16 KiB, so that rows of up to 262,144 columns fit.
- `gemv_shape` gives most shapes one row and 32 to 128 threads per threadgroup. That needs
  32 to 128 floats, but each threadgroup still holds 16 KiB.
- So few threadgroups fit on a GPU core at once, and too few reads are in flight to use the
  memory's bandwidth.

**Evidence** (Apple M4 Max; the GPU warmed first; best of 3 command buffers of 100 calls;
temporary tests, removed after):

1. **The same kernel, compiled with a smaller `part`:** nothing else changed, and every shape
   measured needs at most 128 floats.

   | Q8_0 shape | ×/step | 16 KiB (today) | 1 KiB |
   |---|---:|---:|---:|
   | `attn_qkv_gate` 12,288 × 2,048 | 30 | 181 µs, 147 GB/s | 54 µs, 495 GB/s |
   | `attn_q` 8,192 × 2,048 | 10 | 123 µs, 146 GB/s | 37 µs, 479 GB/s |
   | `ssm_out`, `attn_output` 2,048 × 4,096 | 40 | 54–58 µs, 154–165 GB/s | 22 µs, 398–401 GB/s |
   | hyper-connection up 8,192 × 256 | 80 | 9.1 µs, 243 GB/s | 5.3 µs, 421 GB/s |
   | hyper-connection down 260 × 8,192 | 80 | 18.3 µs, 124 GB/s | 14.1 µs, 161 GB/s |
   | shared expert 512 × 2,048 | 80 | 9.9 µs, 112 GB/s | 5.7 µs, 197 GB/s |
   | **all 412 calls of a step** | | **12.5 ms, 149 GB/s** | **5.3 ms, 349 GB/s** |

2. **A sweep of the size:**
   - `attn_qkv_gate` takes 182 µs at 16 KiB, 107 µs at 8 KiB, 70 µs at 4 KiB, 56 µs at
     2 KiB and 56 µs at 1 KiB.
   - The outputs are the same bits at every size.

3. **A control:** the 1 KiB kernel plus a second threadgroup array that the kernel reads.
   - With 15 KiB more (16 KiB in all), it is as slow as today: 186 µs.
   - With 7 KiB more (8 KiB in all), it matches the 8 KiB build: 106 µs.
   - So the time follows the memory reserved, not the code.
   - (A first control whose array was never read was removed by the compiler and stayed
     fast.)

4. **The experts' products** (the same kernel family, `indirect`, the real Qwen4's
   shapes):

   | Expert product | 16 KiB | 1 KiB |
   |---|---:|---:|
   | Q4_K gate/up, 8 picks (a step) | 70 µs | 23 µs |
   | Q4_K gate/up, 4,096 picks (a 512-token chunk) | 37.3 ms | 10.8 ms |
   | Q5_K gate/up, 8 picks / 4,096 picks | 73 µs / 38.0 ms | 25 µs / 11.9 ms |
   | Q6_K down, 8 picks / 4,096 picks | 42 µs / 22.0 ms | 24 µs / 9.9 ms |

   These products are 79% of a prompt's GPU time and about a third of a step's.

**An independent check** (three readers, each checked by a verifier, reading only) agreed:
- The size of `part` cannot change a bit. A chunk's sum is one thread's, in column order;
  the chunks are added in order. The array only holds them.
- The plain and the experts' products share the kernel and the limit.
- The shader's `GEMV_PARTS` and the host's are separate numbers. Shrinking only the shader's
  would let `gemv_shape` write past the array: 4,864 columns ask for 608 floats.
- Lowering both to 256 would refuse rows wider than 16,384 columns (262,144 today).

**The fix (made 2026-12-15, owner: "Yes, implement it"):** each dispatch reserves only
what it uses.
- The kernel takes `part` as a `threadgroup(0)` argument (`fused_dequant_gemv.metal`).
- `Grid::Shared(threads, bytes, x, y, z)` in `Pass::run` sets the length per call with
  `setThreadgroupMemoryLength`, rounded up to 16 bytes. `gemv` and `gemv_experts` pass
  `gemv_shared_bytes(group_rows, cols)`: `group_rows × chunks × 4`.
- `threadgroup_memory` panics if a grid sets memory for a kernel that takes none, or sets
  none for one of the nine that take it, or asks for more than the device allows less what
  the kernel declares (stored per pipeline when it is built).
- `GEMV_PARTS` (4,096) stays the most a call may ask for, so the 262,144-column limit
  stays. A device giving a threadgroup less than 16 KiB is refused when the backend is made.
- Checks:
  - the bits: new tests sum rows of 1 to 262,144 columns (4,096 chunks) and compare them
    bit for bit with the documented order on the host; the 160-case logits recording has
    0 mismatches; the Qwen2.5 Metal run gives the same 33 steps;
  - the workspace's 443 tests pass, clippy 1.100.1 is clean, zero_alloc passes;
  - 8 mutations (M110, M337–M343) are all caught;
  - `mutation-check.py` missed every failing `should_panic` test (its pattern did not
    allow " - should panic"); fixed;
  - an independent review (three readers, each checked by a verifier) found no defect.
    Its confirmed nits were fixed, except one left open: no mutation changes the
    `setThreadgroupMemoryLength` call itself, since too little memory is undefined
    behaviour that a test cannot reliably catch.
- **Measured, the kernel alone** (alternating with the 1 KiB build in one process, GPU
  warmed): the same speed within about 1%. `attn_qkv_gate` takes 56 µs (480 GB/s, 182 µs
  before), `attn_q` 39–40 µs, `ssm_out` 22 µs, hyper-connection up 5.3 µs.
- **The real Qwen4** (2026-12-15 10:02, owner: "Yes, run it"; Docker stopped; 2,000-token
  prompt in 512-token chunks, then 32 steps; under the swap guard). Both runs gave the 33
  steps of stage 7 part E exactly, and swap stayed at 3,799 MB.

  | | Before (08:12) | Now |
  |---|---:|---:|
  | Prompt, wall clock | 31.8 s | 20.7 s |
  | Prompt, GPU | 18.9 s | 8.5 s |
  | 32 steps, wall clock | 1.23 s (26 tokens/s) | 0.69 s (46 tokens/s) |
  | 32 steps, GPU | 1.11 s (34.8 ms a step) | 0.59 s (18.3 ms a step) |
  | Wired memory rise | 23,201 MiB | 23,252 MiB |

  - The profile (one command buffer per call, so small calls weigh more than in a plain
    run):
    - prompt: the expert products Q4_K 6.58 → 1.93 s, Q5_K 5.94 → 1.91 s, Q6_K 2.06 →
      0.91 s;
    - steps: Q8_0 551 → 302 ms, Q6_K 212 → 101, Q4_K 143 → 59, Q5_K 140 → 60.
  - Now the most of a prompt: the expert products (56%), `delta_rule` (22%) and the
    Q8_0 tile kernel (16%). The most of a step: the Q8_0 products (36%) and Q6_K (12%).
  - About 12 s of the prompt's wall clock is outside the GPU, as before (31.8 s against
    18.9 s of GPU). Not investigated.
  - Peak footprint was 726 MiB. Runs of the same code earlier the same day gave 544 or
    725–727 MiB, so the difference is not this change; the cause was not looked into.
  - llama.cpp on the same machine (stage 8 part D1): 1,211 prompt tokens/s and 73.6
    tokens/s generated; vortex is now at about 97 and 46 by wall clock.

**Other findings, not checked further:**
- The new `moe_shared_gate` holds 8 KiB of threadgroup memory the same way (3.5% of a
  step).
- The Vulkan small-batch shader has the same 16 KiB array.
- Every (row, chunk) unit reads its activations again.
- The tile kernel's threadgroup reads may conflict on banks (Apple does not document its
  banking).

#### Stage 8: where a step's time goes (2026-12-15, owner: "Profile step time"); measured, no code changed

**The starting point:**
- The real Qwen4 after the threadgroup-memory change: 18.3 ms of GPU time a step, 21.6 ms
  by wall clock (46 tokens/s). That is one plain run, not repeated.
- A step is one command buffer of 1,343 kernel calls, all on one serial encoder.
- The tests and raw output are in `docs/STAGE8_STEP_MEASUREMENTS.md`.
- An independent check (three readers, each checked by a verifier) corrected the first
  draft; its corrections are in what follows.

**The GPU's 18.3 ms.** These are estimates from two methods that do not fully agree:
- *Kernel alone:* synthetic weights, one buffer reused. It gives a lower bound, because a
  buffer of a few MB may stay in the GPU's caches, while a real step reads about 3.1 GB of
  distinct weights once.
- *Real weights, profiled:* one command buffer per call. Its extra cost per call is not
  constant: 5.8 µs on average, at most about 3.2 µs for the smallest calls. So subtracting
  it is only approximate.

| Part of a step | Calls | Kernel alone | From the real profile |
|---|---:|---:|---:|
| Q8_0 products (attention, delta net, shared expert, hyper-connections) | 412 | 5.3 ms | up to 7.0 ms |
| Expert products (Q4_K, Q5_K, Q6_K; 8 picks each) | 120 | about 3.1 ms | about 4.7 ms |
| Output head (Q6_K, 248,320 × 2,048, 417 MB) | 1 | 1.46 ms (285 GB/s) | 1.46 ms |
| `moe_shared_gate`, `delta_rule`, `moe_route`, `delta_l2` | 140 | | 4.6–5.0 ms together |
| Router (f32), paged attention, PLE (bf16) | 62 | | about 1.4 ms |
| Small element-wise calls (norms, hyper-connection mixing, swiglu, …) | 618 | about 0.7 ms at 1.1 µs a call | |

**What each part is bound by:**
- **The output head:**
  - nothing overlaps it, since the next step needs its logits;
  - at 285 GB/s it is well below the 480–570 GB/s the largest Q8_0 matrices reach;
  - at about 500 GB/s it would take about 0.83 ms, a saving of about 0.6 ms (an estimate;
    not measured for Q6_K);
  - a wider threadgroup shape, (16 rows, 512 threads), measured 1,464 → 1,295 µs, in
    either order.
- **`moe_shared_gate`:**
  - one SIMD group per token, and lane 0 runs a single 2,048-step fma chain;
  - that chain keeps the bits of the old one-thread GPU kernel. It is not the order
    `dequant.metal` documents for products (64-column chunks added in order). The CPU
    reference uses its own NEON dot (4 × 4 accumulators), so this kernel's bits match
    neither the CPU nor the chunked order;
  - it reads only the FFN norm's output, so it, and the whole shared-expert branch, could
    run beside the routed experts. Today all of it is encoded after them.
- **`moe_route`:** on the critical path (router → route → expert products need its picks).
  Its only possible partner is the shared-expert branch.
- **`delta_rule`:**
  - not a serial chain: 32 threadgroups of 128 threads, each thread with 2 × 128 fmas;
  - it reads and writes about 2.1 MB of state a layer twice;
  - thread j's state row is 512 bytes from thread j+1's, so a SIMD group's load touches 32
    cache lines. That gives about 78–155 GB/s, so the access pattern is the likely limit
    (not measured alone).
- **The Q8_0 products:**
  - the largest run at 460–480 GB/s at today's shape (kernel alone);
  - `hc_down_inject` (260 × 8,192, 80 a step) runs at 165 GB/s, 1.1 ms;
  - one sweep found shapes up to 16% faster (`attn_qkv_gate` 55.9 → 46.8 µs at (8, 512)).
    It was not repeated in alternating order, so the gains are unconfirmed.
- **The expert products:** about 200 GB/s. Shape changes were inside the noise
  (repeated in alternating order, 3 samples each).
- **Dispatch:**
  - a tiny dependent call costs about 1.1 µs on the serial encoder; the smallest product
    about 2.5 µs;
  - on a concurrent encoder, calls that do not depend on each other cost 0.33 µs (tiny)
    and run 1.8× faster (small Q8_0 products);
  - the saving in a real step depends on how many calls are independent (q/k/v, the
    gate/up pairs, the shared-expert branch beside the routed one). Not counted yet.

**The 3.2 ms a step spends outside the GPU:**
- The harness's `top_two` (a double-precision log-softmax over 248,320 logits) takes
  0.65–0.76 ms alone. That is the test harness, not the engine.
- Encoding a step-sized pass takes about 0.2 ms, and commit to done 0.2–0.5 ms (synthetic
  calls).
- About 2 ms is unexplained. It needs a CPU profile of a real-model run.

**Compared with llama.cpp:** its 73.6 tokens/s (13.6 ms a step) is from an empty context,
one repetition. Vortex's figures are after a 2,000-token prompt, so they are not like for
like. Paged attention is about 0.5 ms a step, so the difference is probably small.
Unverified.

**What could be done next (each needs the owner's word; savings are estimates):**
1. **Run the shared-expert branch and `moe_shared_gate` beside the routed experts.**
   - This needs a concurrent encoder with barriers, or a second queue. It is the largest
     independent block: about 0.6 ms of Q8_0 products, 40 swiglu and 1.2–1.6 ms of the
     gate.
   - It keeps every bit.
2. **Give `moe_shared_gate` the documented chunked order.** It would then parallelise
   like any other product, but it **changes bits** against today's GPU output. The owner
   decides.
3. **Lay out `delta_rule`'s state so a SIMD group reads contiguous memory.** Keeps bits if
   each thread's sum order is unchanged. Up to about 1 ms.
4. **The output head:** about 0.6 ms if it reached the big Q8_0 matrices' bandwidth; 0.16
   ms measured from shape alone.
5. **Q8_0 shapes and `hc_down_inject`:** up to about 0.5 ms, unconfirmed.
6. **Find the 2 ms of host time:** a CPU profile of a real-model run (Docker stopped).

#### Stage 8: run the shared expert beside the routed experts (2026-12-15, designed: "Yes, design it"; implemented: "Yes, implement it"); on the real Qwen4, 1.06 ms of GPU time saved a decode step, bits unchanged

The design is `docs/STAGE8_MOE_OVERLAP_DESIGN.md`. In short:
- `Pass::concurrent(|| …)` opens a concurrent encoder for a section of calls, and
  `pass.barrier()` separates its levels. Outside a section every pass stays serial, as
  today.
- Each kernel declares which of its buffers it writes. The host checks every call in a
  section against the others in its level, at encode time with no allocation, and in
  release builds too. A clash is an `EngineError` naming both kernels, and a barrier goes in
  so the bits stay the serial ones.
- Two independent tests prove the declarations: one parses the shader source, one runs each
  kernel on canary buffers.
- The MoE block gets three levels:
  {router, shared gate, shared up} | {route, `moe_shared_gate`, shared swiglu} |
  {experts' gate and up, shared down}. Then the experts' swiglu, down and `moe_combine` run
  serially.
- An on/off switch (`set_concurrency`) lets one build be compared with itself, for bits and
  for time.

Measured on synthetic weights at Qwen4's shapes:
- the layout saves about 42 µs a layer (about 173 → 130 µs; three alternating rounds);
- the encoder switches cost nothing measurable;
- a barrier on named buffers waits for everything earlier, so levels with full barriers are
  the only useful schedule on this GPU.

Expected on the real Qwen4: 1.0–1.7 ms of a step's 18.3 ms of GPU time, an estimate until
measured. Bits must not change; the tests compare the concurrent order with the serial order
bit for bit, and the real Qwen4 must give its 33 steps unchanged.

#### Stage 8: where the host's time in a decode step goes (2026-12-15; measured, no code changed)

A warm decode step on the real Qwen4 is 19.26 ms:
- GPU 17.37 ms;
- the engine's host work 1.08 ms: encoding 0.53, the wait's latency 0.29, the argmax 0.27;
- the test harness's log-softmax 0.75 ms, which a server does not pay.

On new text, the host reads the n-gram rows at 2.5 ms a step, in 267 of 269 steps: about
12% of a decode step's wall time, and 467 ms of a 201-token prefill. Each token takes 16 rows
from the 10.7 GiB `per_layer_token_embd` table, and each is a page fault on the external
SSD, read one after another. Reading them at once is the first lever. The details are in
`docs/STAGE8_STEP_MEASUREMENTS.md`.

### Stage 9: more families

Each family is a recipe over existing blocks plus whatever it adds. Each is tested on a tiny
random model, and then on a real file, which needs a download and so the owner's approval.

- **Blocks already built:**
  - `qwen3` and `qwen3moe` (recipes from stage 3);
  - Mixtral-style `llama` files (experts in the existing recipe);
  - `qwen3next` and `qwen35moe` (delta net and shared expert).
- **Needs new blocks:**
  - `gemma3`: GELU feed-forward, post-norms, sliding-window attention.
  - Others as the owner picks them.

### Stage 10: features for apps and agents (target T6)

Proposed order: agents need the first two most, and multi-agent work is the engine's
mission (specification §1).

1. **Structured output.** A JSON schema or grammar is compiled into a token mask applied at
   sampling time, so the output is valid by construction.
2. **Tool calls** in the OpenAI format. They are built on 1, and each family's tool syntax is
   read from its chat template.
3. **`vortex pull` and `vortex run`.**
   - Download a GGUF from Hugging Face by name, into a directory the user chooses (on this
     Mac, the external drive), with a checksum check.
   - Start a chat or a server in one command.
4. **LoRA adapters:** chosen per request and kept apart in the prefix cache by the `lora_id`
   the hash already reserves.
5. **An embeddings endpoint.**
6. **Image input.** A vision encoder per family is a project of its own, like a new recipe.

## Open decisions for the owner

1. **Approve stage 1**, the only work proposed now.
2. **Settled 2026-12-13: restructure** (the owner started stage 2). **Stage 2 touches all three backends.** It is a restructuring with no change in output, and
   bit-identical tests prove that. The alternative is to keep the fixed shape and add Qwen4
   beside it: less work now, and every later model costs more.
3. **Chat templates.** Either keep writing built-in templates, one per family, or add a Jinja
   engine, such as the `minijinja` crate (Apache-2.0), that renders any model's own template.
   The second is not in the specification's approved crate list (§2), so it needs the owner's
   word.
4. **Real-model runs in stage 5.** Each one loads 36 GB, and I ask before each.
5. **Which families come after Qwen4** (stage 9), and the downloads they need.
6. **Stage 8 order:** memory first (≤16 GB) or speed first. Proposed in the stage 8 outline.
7. **Benchmarks against Ollama.** They mean starting or using the Ollama service on this Mac
   (by default it listens on port 11434). I ask before each such run, and I do not stop or
   reconfigure an Ollama instance that is already running.
8. **The order of the stage 10 features,** proposed above.
