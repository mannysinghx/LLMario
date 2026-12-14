#!/usr/bin/env python3
"""Mutation check for vortex-engine: break the code one way at a time, run the crate's tests,
and report which tests notice. A break that no test notices is a gap in the tests.

Usage: scripts/mutation-check.py [<number> ...]      (from vortex-engine/; no numbers = all)

Each mutation is a text replacement in one source file. The file is restored straight after its
test run, and every file again at the end, also when the script is interrupted. Run it on a
clean tree all the same: afterwards `git status --short` must show nothing new. A mutation whose
pattern no longer matches the source is reported as SKIPPED, and should then be rewritten, not
dropped. One run of all of them takes about half an hour.

Mutations of the Vulkan backend run its device tests, which need a Vulkan device: on a Mac,
MoltenVK (`brew install molten-vk vulkan-loader`; the script sets VORTEX_VULKAN_LOADER to
Homebrew's loader if it is not set). Mutations of a Vulkan kernel also recompile the SPIR-V with
scripts/build-shaders.sh (Docker and the Vulkan CI image) and put the committed files back
afterwards. Mutations of the Metal backend only mean something on macOS. Where what a mutation
needs is missing it is reported as NOT RUN.
"""
import hashlib
import os
import pathlib
import re
import platform
import signal
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent.parent
KV, PROTO = "crates/engine-kv/src/", "crates/engine-proto/src/"
BK, MTL, GLSL = "crates/engine-backend/src/", "shaders/metal/", "shaders/vulkan/"
SCH, SRV, CLI = "crates/engine-scheduler/src/", "crates/engine-server/src/", "crates/engine-cli/src/"
# A sixth field says what a mutation needs: "metal" (macOS), "vulkan" (the Vulkan device tests),
# "glsl" (those, after recompiling the SPIR-V).
M = [
 ("leak: a freed private block keeps its tier-0 slot", "engine-kv", KV+"cache.rs",
  "            T0 => self.free_t0.push(slot),\n", "            T0 => {}\n"),
 ("leak: a dropped block keeps its NVMe slot", "engine-kv", KV+"tiering.rs",
  "                nvme.free_slots.push(nvme.file.slot_at(lba));\n            }\n        }\n        if tier != T2 {\n            self.free_ram_slot(tier, slot);",
  "                let _ = lba;\n            }\n        }\n        if tier != T2 {\n            self.free_ram_slot(tier, slot);"),
 ("pinning: a block still pinned by another sequence becomes evictable", "engine-kv", KV+"cache.rs",
  "        if refs > 0 || meta.state() != BlockState::Active {", "        if meta.state() != BlockState::Active {"),
 ("pinning: a block being read back stays in the eviction heap", "engine-kv", KV+"cache.rs",
  "                self.heaps[2].remove(id);\n                let t0 = match self.take_t0_slot() {\n                    Ok(Some(t0)) => t0,\n                    other => {\n                        self.heaps[2].push(id, depth, tick);",
  "                let t0 = match self.take_t0_slot() {\n                    Ok(Some(t0)) => t0,\n                    other => {"),
 ("copy-on-write: a shared tail is written without copying", "engine-kv", KV+"cache.rs",
  "(self.metas[tail as usize].refs() > 1).then_some(tail)", "(self.metas[tail as usize].refs() > 99).then_some(tail)"),
 ("hash: the chain ignores the parent hash", "engine-kv", KV+"hash.rs",
  "        input[..16].copy_from_slice(&parent.to_le_bytes());\n        let mut at = 16;\n        for token in tokens {",
  "        let _ = parent;\n        let mut at = 16;\n        for token in tokens {"),
 ("hash: the salt is ignored", "engine-kv", KV+"hash.rs",
  "nonzero(xxh3_128_with_seed(&input[..at + SUFFIX_BYTES], self.seed))", "nonzero(xxh3_128_with_seed(&input[..at + SUFFIX_BYTES], 0))"),
 ("eviction: shallowest block first instead of deepest", "engine-kv", KV+"heap.rs",
  "        (self.depth, Reverse(self.tick), Reverse(self.id))\n            > (other.depth, Reverse(other.tick), Reverse(other.id))",
  "        (Reverse(self.depth), Reverse(self.tick), Reverse(self.id))\n            > (Reverse(other.depth), Reverse(other.tick), Reverse(other.id))"),
 ("restore: reads come from the wrong file offset", "engine-kv", KV+"tiering.rs",
  "            let lba = self.metas[id as usize].nvme_lba;\n            let op = nvme.free_ops.pop()", "            let lba = self.metas[id as usize].nvme_lba ^ 8192;\n            let op = nvme.free_ops.pop()"),
 ("alignment: file offsets are not 4 KiB-aligned", "engine-kv", KV+"io/mod.rs",
  "        HEADER_BYTES + u64::from(slot) * self.slot_bytes\n", "        HEADER_BYTES + 512 + u64::from(slot) * self.slot_bytes\n"),
 ("watermark: demotion stops at the high mark instead of the low mark", "engine-kv", KV+"tiering.rs",
  "while leaving(self) * 100 > slots * u64::from(marks.low_pct)", "while leaving(self) * 100 > slots * u64::from(marks.high_pct)"),
 ("I/O errors: a failed read is treated as a success", "engine-kv", KV+"tiering.rs",
  "        let mut outcome = result.map_err(|e| EngineError::io(\"read\", nvme.file.path(), e));",
  "        let mut outcome: Result<()> = result.or(Ok(()));"),
 ("I/O errors: a failed write still marks the block as on NVMe", "engine-kv", KV+"tiering.rs",
  "        if let Err(e) = result {\n            // Nothing is lost: the block is still in RAM.",
  "        let result: std::io::Result<()> = {\n            let _ = result;\n            Ok(())\n        };\n        if let Err(e) = result {\n            // Nothing is lost: the block is still in RAM."),
 ("accounting: a restored block is not counted as mirrored", "engine-kv", KV+"tiering.rs",
  "        // The copy on NVMe is still valid, so the block is now mirrored.\n        self.mirrored_resident += 1;\n", "        // The copy on NVMe is still valid, so the block is now mirrored.\n"),
 ("allocation: sealing a block copies its tokens to the heap", "engine-kv", KV+"cache.rs",
  "        let hash = self.domain.chain(parent, &seq.unsealed[..b]);\n        let depth = (at + 1) as u16;",
  "        let hash = self.domain.chain(parent, &seq.unsealed[..b].to_vec());\n        let depth = (at + 1) as u16;"),
 ("merge at seal: a duplicate block is kept instead of merged", "engine-kv", KV+"cache.rs",
  "            twin.parent_hash == parent && twin.tree_depth == depth\n        });", "            twin.parent_hash == parent && twin.tree_depth == depth && false\n        });"),
 ("ring: push ignores a full ring", "engine-proto", PROTO+"spsc.rs",
  "            if self.tail.wrapping_sub(self.head_seen) == capacity {\n                return Err(value);\n            }",
  "            if self.tail.wrapping_sub(self.head_seen) == capacity + 1 {\n                return Err(value);\n            }"),

 # Phase 3: the CPU reference. Metal is compared against it, so its own tests must notice.
 ("cpu: RoPE rotates the other way", "engine-backend", BK+"cpu/ops.rs",
  "        head[ia] = a * c - b * s;\n        head[ib] = a * s + b * c;", "        head[ia] = a * c + b * s;\n        head[ib] = b * c - a * s;"),
 ("cpu: RoPE pairs neighbours where the model pairs halves, and the reverse", "engine-backend", BK+"cpu/ops.rs",
  "        let (ia, ib) = if half_split {", "        let (ia, ib) = if !half_split {"),
 ("cpu: SwiGLU is the sigmoid alone", "engine-backend", BK+"cpu/ops.rs",
  "        *g = *g / (1.0 + (-*g).exp()) * u;", "        *g = 1.0 / (1.0 + (-*g).exp()) * u;"),
 ("cpu: RMSNorm leaves out eps", "engine-backend", BK+"cpu/ops.rs",
  "(ops.sum_squares)(x) / x.len() as f32 + eps).sqrt()", "(ops.sum_squares)(x) / x.len() as f32).sqrt()"),
 ("cpu: NEON dot product drops the elements after the last block of 16", "engine-backend", BK+"cpu/ops.rs",
  "        for i in blocks * 16..n {\n            sum += a[i] * b[i];\n        }", "        for i in blocks * 16..n {\n            sum += 0.0 * a[i] * b[i];\n        }"),
 ("cpu: attention scores are not scaled", "engine-backend", BK+"cpu/mod.rs",
  "(ops.dot)(q, kv_head) * scale;", "(ops.dot)(q, kv_head);"),
 ("cpu: every query head reads the first key head", "engine-backend", BK+"cpu/mod.rs",
  "let off = layout.key_offset(l, j % b) + g * head_bytes;", "let off = layout.key_offset(l, j % b);"),
 ("cpu: values are stored where the keys are", "engine-backend", BK+"cpu/mod.rs",
  "pool.write(slot, layout.value_offset(l, tok), &s.kv_bytes);", "pool.write(slot, layout.key_offset(l, tok), &s.kv_bytes);"),
 ("cpu: biases are not added", "engine-backend", BK+"cpu/mod.rs",
  "            for (y, b) in row.iter_mut().zip(bias) {\n                *y += b;", "            for (y, b) in row.iter_mut().zip(bias) {\n                *y += 0.0 * b;"),
 ("cpu: logits come from the batch's first tokens, not its decode rows", "engine-backend", BK+"cpu/mod.rs",
  "        let first_token = t - decode;", "        let first_token = 0;"),
 ("argmax: a NaN logit is not an error", "engine-backend", BK+"lib.rs",
  "        if v.is_nan() {\n            return Err(EngineError::Backend {", "        if v.is_nan() && i > logits.len() {\n            return Err(EngineError::Backend {"),
 ("half floats: ties round up, not to even", "engine-backend", BK+"f16.rs",
  "    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {", "    if rem >= 0x1000 {"),
 ("decoder: Q4_K ignores the block's minimum", "engine-backend", BK+"dequant.rs",
  "let ml = dmin * f32::from(min);\n                    let chunk = s / 2;\n                    let shift = 4 * (s % 2);\n                    for l in 0..32 {\n                        let q =",
  "let ml = 0.0 * dmin * f32::from(min);\n                    let chunk = s / 2;\n                    let shift = 4 * (s % 2);\n                    for l in 0..32 {\n                        let q ="),
 ("decoder: Q8_0 reads its bytes unsigned", "engine-backend", BK+"dequant.rs",
  "f32::from(blk[2 + j] as i8) * d", "f32::from(blk[2 + j]) * d"),
 ("decoder: Q6_K is off by one step", "engine-backend", BK+"dequant.rs",
  "i32::from((qlh[l] & 0xF) | ((qhh[l] & 3) << 4)) - 32;", "i32::from((qlh[l] & 0xF) | ((qhh[l] & 3) << 4)) - 31;"),
 # Phase 3: Metal. The kernels are compiled from source when the backend is created.
 ("metal: RoPE rotates the other way", "engine-backend", MTL+"rope.metal",
  "    head[ia] = a * cs[0] - b * cs[1];", "    head[ia] = a * cs[0] + b * cs[1];", "metal"),
 ("metal: every query head reads its own key head, also where heads share keys", "engine-backend", MTL+"paged_attention.metal",
  "ulong(head / (p.heads / p.kv_heads)) * p.head_dim * elem;", "ulong(head % p.kv_heads) * p.head_dim * elem;", "metal"),
 ("metal: Q4_K ignores the block's minimum", "engine-backend", MTL+"dequant.metal",
  "    float bias = -(ld_half(blk + 2) * float(minimum));", "    float bias = 0.0f * (ld_half(blk + 2) * float(minimum));", "metal"),
 ("metal: keys and values go to the block's first token", "engine-backend", MTL+"misc.metal",
  "        + ulong(target % p.block_tokens) * p.token_bytes;\n    ulong src", "        + ulong(0u) * p.token_bytes;\n    ulong src", "metal"),
 ("metal: attention scores are not scaled", "engine-backend", BK+"metal/mod.rs",
  "                    scale: 1.0 / (head_dim as f32).sqrt(),", "                    scale: 1.0,", "metal"),
 # Phase 3: Vulkan, the host side.
 ("vulkan: a block is read from the pool's first slot", "engine-backend", BK+"vulkan/pool.rs",
  "            .src_offset(slot as u64 * self.slot_bytes as u64)\n            .size(len as u64);", "            .src_offset(0)\n            .size(len as u64);", "vulkan"),
 ("vulkan: a read that has finished is not handed over", "engine-backend", BK+"vulkan/pool.rs",
  "        if let (Some(read), false) = (read_into, discard) {", "        if let (Some(read), true) = (read_into, discard) {", "vulkan"),
 ("vulkan: a slot is copied onto itself", "engine-backend", BK+"vulkan/pool.rs",
  "            .dst_offset(dst as u64 * self.slot_bytes as u64)\n            .size(self.slot_bytes as u64);", "            .dst_offset(src as u64 * self.slot_bytes as u64)\n            .size(self.slot_bytes as u64);", "vulkan"),
 ("vulkan: attention scores are not scaled", "engine-backend", BK+"vulkan/mod.rs",
  "                    scale: 1.0 / (head_dim as f32).sqrt(),", "                    scale: 1.0,", "vulkan"),
 ("vulkan: values are stored where the keys are", "engine-backend", BK+"vulkan/mod.rs",
  "                (layout.value_offset(l, 0) / 4) as u32,", "                (layout.key_offset(l, 0) / 4) as u32,", "vulkan"),
 ("vulkan: a module without the SPIR-V magic number goes to the driver", "engine-backend", BK+"vulkan/gpu.rs",
  "    if words[0] != 0x0723_0203 {", "    if words[0] != 0x0723_0203 && words.is_empty() {", "vulkan"),
 ("vulkan: more kernel calls than a batch was built for are not refused", "engine-backend", BK+"vulkan/gpu.rs",
  "        if self.calls.get() == self.rec.max_calls {", "        if self.calls.get() == self.rec.max_calls + 1000 {", "vulkan"),
 ("vulkan: a buffer larger than a kernel can address is not refused", "engine-backend", BK+"vulkan/gpu.rs",
  "        if place != Place::Staging && len as u64 > self.max_range {", "        if place != Place::Staging && len as u64 > self.max_range.saturating_mul(1 << 20) {", "vulkan"),
 # Phase 3: Vulkan, the kernels (recompiled to SPIR-V for the run).
 ("vulkan kernel: RoPE rotates the other way", "engine-backend", GLSL+"rope.comp",
  "    v[ia] = a * table[cs] - b * table[cs + 1u];", "    v[ia] = a * table[cs] + b * table[cs + 1u];", "glsl"),
 ("vulkan kernel: every query head reads its own key head, also where heads share keys", "engine-backend", GLSL+"paged_attention.comp",
  "    uint head_elems = (head / (p.heads / p.kv_heads)) * p.head_dim;", "    uint head_elems = (head % p.kv_heads) * p.head_dim;", "glsl"),
 ("vulkan kernel: Q4_K ignores the block's minimum", "engine-backend", GLSL+"dequant.glsl",
  "    precise vec4 t = scale * q - minimum;", "    precise vec4 t = scale * q;", "glsl"),
 ("vulkan kernel: Q6_K is off by one step", "engine-backend", GLSL+"dequant.glsl",
  "            put4(low | (high << 4), 32, dl, 4u * i);", "            put4(low | (high << 4), 31, dl, 4u * i);", "glsl"),
 ("vulkan kernel: the small-batch kernels do not add biases", "engine-backend", GLSL+"fused_dequant_gemv.comp",
  "            acc = acc + vectors[p.bias_offset + r0 + r];", "            acc = acc + 0.0 * vectors[p.bias_offset + r0 + r];", "glsl"),
 ("vulkan kernel: the tile kernels do not add biases", "engine-backend", GLSL+"fused_dequant_gemm.comp",
  "                acc = acc + vectors[p.bias_offset + r0 + r];", "                acc = acc + 0.0 * vectors[p.bias_offset + r0 + r];", "glsl"),
 ("vulkan kernel: half floats round ties up, not to even", "engine-backend", GLSL+"common.glsl",
  "    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u) == 1u)) {", "    if (rest >= 0x1000u) {", "glsl"),
 ("vulkan kernel: keys and values go to the block's first token", "engine-backend", GLSL+"kv_store.comp",
  "        + (target % p.block_tokens) * p.token_words + word;", "        + word;", "glsl"),
 ("vulkan kernel: the residual is normalised but not added to the stream", "engine-backend", GLSL+"rmsnorm.comp",
  "            v += delta[src + i];\n            x[src + i] = v;", "            v += delta[src + i];", "glsl"),
 # Phase 4: rollback, scheduler, speculation, sampler, launcher.
 ("rollback: the blocks of rejected tokens are not released", "engine-kv", KV+"cache.rs",
  "            let id = self.seqs[s].blocks[i];\n            self.unpin(id);\n        }\n        let seq = &mut self.seqs[s];\n        seq.blocks.truncate(keep);",
  "            let _ = self.seqs[s].blocks[i];\n        }\n        let seq = &mut self.seqs[s];\n        seq.blocks.truncate(keep);"),
 ("scheduler: a prefill chunk has no limit", "engine-scheduler", SCH+"scheduler.rs",
  "remaining.min(self.max_prefill_chunk).min(tokens_left)", "remaining.min(tokens_left)"),
 ("scheduler: a request does not wait for a prefix another is still computing", "engine-scheduler", SCH+"scheduler.rs",
  "        if best.is_some() {\n            self.slots[s].follow = best;\n            self.stats.waited_for_prefix += 1;\n        }\n        best.is_some()",
  "        let _ = best;\n        false"),
 ("scheduler: an end-of-sequence token is delivered instead of ending the request", "engine-scheduler", SCH+"scheduler.rs",
  "        if self.eos.contains(&token) {\n            self.finish(s, FinishReason::Stop);\n            return;\n        }\n        let slot = &mut self.slots[s];",
  "        let slot = &mut self.slots[s];"),
 ("scheduler: one token more than max_tokens", "engine-scheduler", SCH+"scheduler.rs",
  "if slot.emitted >= req.max_tokens ||", "if slot.emitted > req.max_tokens ||"),
 ("speculation: a draft row counts whatever token it was fed", "engine-scheduler", SCH+"scheduler.rs",
  "if self.slots[s].chain.take() != Some(guess) {", "if self.slots[s].chain.take().is_none() {"),
 ("speculation: rejected draft tokens stay in the cache", "engine-scheduler", SCH+"scheduler.rs",
  "            self.cache.rollback(seq)?;\n        }", "            let _ = seq;\n        }"),
 ("sampler: the temperature is ignored", "engine-scheduler", SCH+"sampler.rs",
  "*weight = ((logit - max) / how.temperature).exp();", "*weight = (logit - max).exp();"),
 ("sampler: top-p keeps every token", "engine-scheduler", SCH+"sampler.rs",
  "let needed = f64::from(how.top_p) * total;", "let needed = total;"),
 ("sampling: every position gets the same draw", "engine-scheduler", SCH+"scheduler.rs",
  "    let mut z = seed\n        .wrapping_add(position.wrapping_mul(0x9E37_79B9_7F4A_7C15))", "    let _ = position;\n    let mut z = seed"),
 ("engine: sampled rows take the likeliest token", "engine-scheduler", SCH+"engine.rs",
  "Some((logits, token)) => *token = sampler.sample(logits, *how),",
  "Some((logits, token)) => {\n                let _ = (&mut *sampler, how);\n                *token = crate::sampler::Sampler::greedy(logits);\n            }"),
 # Dropping the error on the execution thread instead is not noticed, and need not be: the
 # result of a batch that failed does not answer the batch, which the scheduler checks too.
 ("scheduler: a batch that failed is treated as computed", "engine-scheduler", SCH+"scheduler.rs",
  "            Some(e) => Some(e.to_string()),\n            None => job\n                .result",
  "            Some(_) => None,\n            None => job\n                .result"),
 ("launch: the cache file takes a fixed name in the directory it is given", "engine-scheduler", SCH+"launch.rs",
  'dir.join(format!("vortex-kv-{}-{n}.bin", std::process::id()))', '{\n                let _ = n;\n                dir.join("kv_cache.bin")\n            }'),
 ("launch: less KV memory than one sequence needs is accepted", "engine-scheduler", SCH+"launch.rs",
  "if tier0_blocks < one_sequence {", "if tier0_blocks == 0 {"),
 ("launch: extra end-of-sequence tokens are dropped", "engine-scheduler", SCH+"launch.rs",
  "            eos.push(id);\n", "            let _ = id;\n"),
 # Phase 4: server.
 ("server: a stream ends without [DONE]", "engine-server", SRV+"lib.rs",
  'ok = ok && events.send(Event::default().data("[DONE]")).await.is_ok();', "ok = ok && !events.is_closed();"),
 ("server: tools are accepted and ignored", "engine-server", SRV+"api.rs",
  '            return Err(ApiError::unsupported("tools", "tool calling"));', "            let _ = &self.tools;"),
 ("server: n above 1 is accepted", "engine-server", SRV+"api.rs",
  "if self.n.is_some_and(|n| n != 1) {", "if self.n.is_some_and(|n| n == 0) {"),
 ("server: the request's seed is ignored", "engine-server", SRV+"lib.rs",
  "seed: params.seed.unwrap_or_else(|| state.fresh_seed(number)),", "seed: state.fresh_seed(number),"),
 ("server: requests without a seed all get the same one", "engine-server", SRV+"lib.rs",
  "seed: params.seed.unwrap_or_else(|| state.fresh_seed(number)),", "seed: params.seed.unwrap_or(0),"),
 ("server: stop strings are ignored", "engine-server", SRV+"lib.rs",
  "stop: StopMatcher::new(generation.stops),", "stop: StopMatcher::new(Vec::new()),"),
 ("server: a stop string does not stop the engine", "engine-server", SRV+"lib.rs",
  "                            self.tokens.cancel();\n                            if !text.is_empty() {", "                            if !text.is_empty() {"),
 ("server: the chat format's end-of-turn tokens do not end a reply", "engine-server", SRV+"lib.rs",
  "            launch.extra_eos.push(id);", "            let _ = id;"),
 ("server: bytes the decoder held back are dropped at the end of a reply", "engine-server", SRV+"lib.rs",
  "                        match self.decoder.finish() {", "                        match Ok::<Option<String>, EngineError>(None) {"),
 ("server: a stream with nothing to send does not notice that its client has gone", "engine-server", SRV+"lib.rs",
  "                if events.is_closed() {\n                    state.metrics.client_gone", "                if false {\n                    state.metrics.client_gone"),
 ("server: cached prompt tokens are reported as none", "engine-server", SRV+"lib.rs",
  "        usage.cached_tokens,\n", "        0,\n"),
 ("metrics: the cached-token counter shows computed tokens", "engine-server", SRV+"metrics.rs",
  "        s.cached_prompt_tokens,\n    );", "        s.prefill_tokens,\n    );"),
 ("template: ChatML has no line break after the role", "engine-server", SRV+"template.rs",
  "                    out.push('\\n');\n                    out.push_str(&m.content);", "                    out.push_str(&m.content);"),
 ("stop strings: text that may begin one is released at once", "engine-server", SRV+"stop.rs",
  "                    keep = n;\n                    break;", "                    break;"),
 ("decoder: text held back at the end of a sequence is never returned", "engine-core", "crates/engine-core/src/tokenizer.rs",
  "        if rest.is_empty() {\n            return Ok(None);\n        }\n        self.emitted.push_str(rest);",
  "        if !rest.is_empty() || rest.is_empty() {\n            return Ok(None);\n        }\n        self.emitted.push_str(rest);"),
 # Phase 4: command line.
 ("cli: an unknown option is ignored", "engine-cli", CLI+"args.rs",
  '            return Err(format!("unknown option `--{name}`"));', "            continue;"),
 ("cli: --speculate does not switch speculation on", "engine-cli", CLI+"setup.rs",
  "            cfg.speculation.enabled = true;", "            cfg.speculation.enabled = false;"),
 ("cli: serve listens on every interface by default", "engine-cli", CLI+"serve.rs",
  "None => IpAddr::from([127, 0, 0, 1]),", "None => IpAddr::from([0, 0, 0, 0]),"),
 ("cli: bench counts no cached tokens", "engine-cli", CLI+"bench.rs",
  "    let cached = sum(|u| u.cached_tokens);", "    let cached = sum(|_| 0);"),
 # Added after the first Linux run of Phase 4 (appended, so that the numbers above stay).
 # On Linux in a sandbox that forbids io_uring, nearly every launch test notices the first.
 ("launch: the chosen way of reading and writing the cache file is ignored", "engine-scheduler", SCH+"launch.rs",
  "                engine: opts.io_engine,", "                engine: IoEngineKind::Platform,"),
 ("cli: --kv-io threads is taken for the platform's own way", "engine-cli", CLI+"setup.rs",
  'Some("threads") => IoEngineKind::ThreadPool,', 'Some("threads") => IoEngineKind::Platform,'),
 # A driver that ends loops early (Mesa 22's llvmpipe). The measurement and the refusal at
 # launch are only exercised on such a driver, which is the Linux leg of CI; these two are the
 # arithmetic, which every platform tests.
 ("vulkan: the context limit forgets the round that ends each loop", "engine-backend", BK+"vulkan/mod.rs",
  "    (segs.div_ceil(threads) + 1) + (threads + 1) + segs.div_ceil(8) * (1 + 8 + 1) + 1", "    (segs.div_ceil(threads) + 1) + (threads + 1) + segs.div_ceil(8) * (1 + 8) + 1"),
 ("vulkan: a batch beyond the loop limit is computed", "engine-backend", BK+"vulkan/mod.rs",
  "        if longest > u64::from(self.context) {", "        if longest > u64::from(u32::MAX) {"),
 # After Phase 4, speed: the Metal attention kernel in segments (paged_attention_v2).
 ("metal attention: a segment's weights are not taken against its largest score", "engine-backend", MTL+"paged_attention.metal",
  "        float w = exp(weights[j - first] - m);", "        float w = exp(weights[j - first]);", "metal"),
 ("metal attention: a token attends one position past its own", "engine-backend", MTL+"paged_attention.metal",
  "    uint last = min(first + SEGMENT, context);", "    uint last = min(first + SEGMENT, context + 1u);", "metal"),
 ("metal attention: every token of a block is given the block's first value", "engine-backend", MTL+"paged_attention.metal",
  "                        acc += w[t + k] * float(v[(t + k) * token_elems]);", "                        acc += w[t + k] * float(v[0]);", "metal"),
 ("metal attention: segments are added up without regard to their maxima", "engine-backend", MTL+"paged_attention.metal",
  "            float w = m == largest ? 1.0f : exp(m - largest);", "            float w = m == largest ? 1.0f : 1.0f;", "metal"),
 ("metal attention: every call computes the batch's first tokens", "engine-backend", BK+"metal/mod.rs",
  "                    first_token: first as u32,", "                    first_token: 0,", "metal"),
 ("attention: a context is given one segment too few", "engine-backend", BK+"segments.rs",
  "        let most = segs.max(position / SEGMENT + 1);", "        let most = segs.max(position / SEGMENT);"),
 # After Phase 4, speed: the Metal matrix kernels (fused_dequant_gemv for a few tokens,
 # fused_dequant_gemm for many, one order of summation).
 ("metal gemv: a row's first chunk is left out", "engine-backend", MTL+"fused_dequant_gemv.metal",
  "        for (uint c = 0; c < chunks; c++) {", "        for (uint c = 1; c < chunks; c++) {", "metal"),
 ("metal gemv: every row is given the group's first bias", "engine-backend", MTL+"fused_dequant_gemv.metal",
  "            acc += vectors[p.bias_offset + r0 + r];", "            acc += vectors[p.bias_offset + r0];", "metal"),
 ("metal gemv: the second 32 columns of a chunk are the first again", "engine-backend", MTL+"fused_dequant_gemv.metal",
  "            DEQ(row, c0, 32u, p.cols, w);", "            DEQ(row, chunk * CHUNK, 32u, p.cols, w);", "metal"),
 ("metal gemm: only a row's last chunk counts", "engine-backend", MTL+"fused_dequant_gemm.metal",
  "        total2 += sum2;", "        total2 = sum2;", "metal"),
 ("metal gemm: both halves of 32 columns are decoded from the first", "engine-backend", MTL+"fused_dequant_gemm.metal",
  "            uint c0 = k0 + 16u * w_half;", "            uint c0 = k0 + 0u * w_half;", "metal"),
 ("metal gemm: the tokens past the last whole tile are not computed", "engine-backend", BK+"metal/mod.rs",
  "                tokens.div_ceil(GEMM_TOKENS),", "                tokens / GEMM_TOKENS,", "metal"),
 ("metal: the two families of matrix kernels add a row's chunks in different orders", "engine-backend", MTL+"fused_dequant_gemv.metal",
  "            acc += part[r * chunks + c];", "            acc += part[r * chunks + chunks - 1u - c];", "metal"),
 # After Phase 4, memory: tier 0 sized from the configuration where no size is given.
 ("launch: the automatic pool is exactly what the sequences need, which is the critical mark", "engine-scheduler", SCH+"launch.rs",
  "    let above = |blocks: u64| blocks * 100 / u64::from(critical_pct.max(1)) + 1;", "    let above = |blocks: u64| blocks * 100 / u64::from(critical_pct.max(1));"),
 ("launch: the automatic pool is the larger of the need and the cap", "engine-scheduler", SCH+"launch.rs",
  "    u32::try_from(full_house.min(cap)).unwrap_or(u32::MAX)", "    u32::try_from(full_house.max(cap)).unwrap_or(u32::MAX)"),
 ("launch: a size that is given is not used", "engine-scheduler", SCH+"launch.rs",
  "        Some(bytes) => blocks_for(bytes, slot_bytes),", "        Some(bytes) => blocks_for(bytes.max(1 << 30), slot_bytes),"),
 # After Phase 4, speed: the Metal matrix kernels again (weights decoded a word at a time, the
 # small-batch kernel a row's chunk a thread).
 ("metal gemv: a chunk's columns are taken four at a time from the last four", "engine-backend", MTL+"fused_dequant_gemv.metal",
  "                for (uint i = 0; i < 8u; i++) {", "                for (uint i = 7u; i < 8u; i--) {", "metal"),
 ("metal gemv: the rows past the last whole threadgroup are not computed", "engine-backend", BK+"metal/mod.rs",
  "            Grid::Sized(threads, m.rows.div_ceil(group_rows), tokens, 1)", "            Grid::Sized(threads, m.rows / group_rows, tokens, 1)", "metal"),
 ("metal gemv: the threads are told there are twice as many of them", "engine-backend", BK+"metal/mod.rs",
  "            threads: threads as u32,", "            threads: 2 * threads as u32,", "metal"),
 ("metal gemv: a row with more chunks than the kernel has room for is accepted", "engine-backend", BK+"metal/mod.rs",
  "        None if chunks <= GEMV_PARTS => (1, most_threads),", "        None if chunks <= 2 * GEMV_PARTS => (1, most_threads),", "metal"),
 ("metal gemv: a row's last chunk is left out where it is not a whole one", "engine-backend", MTL+"fused_dequant_gemv.metal",
  "    uint chunks = (p.cols + CHUNK - 1u) / CHUNK;", "    uint chunks = max(p.cols / CHUNK, 1u);", "metal"),
 ("metal gemm: the second 32 columns of a chunk are left out", "engine-backend", MTL+"fused_dequant_gemm.metal",
  "k0 += 32u) {", "k0 += CHUNK) {", "metal"),
 ("metal: Q5_0 gives every four weights the fifth bits of the first four", "engine-backend", MTL+"dequant.metal",
  "            uint top = spread4((fifth >> (e + 4u * i)) & 0xFu) << 4;", "            uint top = spread4((fifth >> e) & 0xFu) << 4;", "metal"),
 ("metal: the first of four spread bits is lost", "engine-backend", MTL+"dequant.metal",
  "    return (bits * 0x00204081u) & 0x01010101u;", "    return (bits * 0x00204080u) & 0x01010101u;", "metal"),
 ("metal: Q8_0 reads every fourth byte as unsigned", "engine-backend", MTL+"dequant.metal",
  "        put4(ld_word(q + 4u * i) ^ 0x80808080u, d, bias, w + 4u * i);", "        put4(ld_word(q + 4u * i) ^ 0x00808080u, d, bias, w + 4u * i);", "metal"),
 ("metal: Q6_K takes every quarter's high bits from the first quarter's", "engine-backend", MTL+"dequant.metal",
  "            uint high = (ld_word(qh + 4u * i) >> pair_shift) & 0x03030303u;", "            uint high = (ld_word(qh + 4u * i) >> 0u) & 0x03030303u;", "metal"),
 ("metal: Q6_K gives 32 weights the scale of the first sixteen", "engine-backend", MTL+"dequant.metal",
  "        float dl = d * float(as_type<char>(sc[h]));", "        float dl = d * float(as_type<char>(sc[0]));", "metal"),
 ("metal: Q4_0 decodes the second sixteen weights of a block from the low nibbles again", "engine-backend", MTL+"dequant.metal",
  "        uint shift = (c0 % 32u) / 4u + 4u * h;", "        uint shift = (c0 % 32u) / 4u;", "metal"),
 ("metal: the fourth byte of a word is decoded as the third", "engine-backend", MTL+"dequant.metal",
  "    w[3] = fma(scale, float(word >> 24), bias);", "    w[3] = fma(scale, float((word >> 16) & 0xFFu), bias);", "metal"),
 ("the check of a GPU's half conversion passes over subnormal halves", "engine-backend", BK+"f16.rs",
  "        (!same).then_some((h, got, want))", "        (!same && h & 0x7C00 != 0).then_some((h, got, want))"),
 # After Phase 4, speed: the Metal norm and attention kernels for decode.
 ("metal attention: the tokens left over at the end of a segment take their block's first value", "engine-backend", MTL+"paged_attention.metal",
  "                    acc += w[t] * float(v[t * token_elems]);", "                    acc += w[t] * float(v[0]);", "metal"),
 ("metal attention: the second 32 dimensions of a half-float key are scored as its first", "engine-backend", MTL+"paged_attention.metal",
  "                sum += float4(q4[i + k]) * float4(half4(k4[i + k]));", "                sum += float4(q4[i + k]) * float4(half4(k4[k]));", "metal"),
 ("metal attention: every strip of segments is given the worths of the first", "engine-backend", MTL+"paged_attention.metal",
  "            float m = base[min(strip + thread_id, end - 1u) * stride];", "            float m = base[min(uint(thread_id), end - 1u) * stride];", "metal"),
 ("metal attention: the last segment counts again for every place left in its strip", "engine-backend", MTL+"paged_attention.metal",
  "            worth[thread_id] = strip + thread_id < end ? w : 0.0f;", "            worth[thread_id] = w;", "metal"),
 ("metal attention: a thread takes the largest maximum from its own segments only", "engine-backend", MTL+"paged_attention.metal",
  "    largest = simd_max(largest);", "    largest = largest;", "metal"),
 ("metal norm: only the first SIMD group's squares count", "engine-backend", MTL+"rmsnorm.metal",
  "    float total = simd_sum(lane < p.groups ? sums[min(uint(lane), p.groups - 1u)] : 0.0f);", "    float total = simd_sum(lane < 1u ? sums[min(uint(lane), p.groups - 1u)] : 0.0f);", "metal"),
 ("metal norm: the threads are told there is one SIMD group of them", "engine-backend", BK+"metal/mod.rs",
  "                threads: (norm_groups * norm_width) as u32,", "                threads: norm_width as u32,", "metal"),
 ("metal norm: a threadgroup has more SIMD groups than one can reduce the sums of", "engine-backend", BK+"metal/mod.rs",
  "        .min(width)\n        .clamp(1, NORM_GROUPS)", "        .clamp(1, NORM_GROUPS)", "metal"),
 # After Phase 4, speed: the Vulkan kernels for decode.
 ("vulkan small-batch kernel: every row of a work group adds the first row's chunks", "engine-backend", GLSL+"fused_dequant_gemv.comp",
  "            acc = acc + part[r * chunks + c];", "            acc = acc + part[c];", "glsl"),
 ("vulkan small-batch kernel: a row's chunks are added last to first", "engine-backend", GLSL+"fused_dequant_gemv.comp",
  "            acc = acc + part[r * chunks + c];", "            acc = acc + part[r * chunks + (chunks - 1u - c)];", "glsl"),
 ("vulkan small-batch kernel: the second 32 columns of every chunk are left out", "engine-backend", GLSL+"fused_dequant_gemv.comp",
  "c0 < min((chunk + 1u) * CHUNK, p.cols); c0 += 32u) {", "c0 < min((chunk + 1u) * CHUNK, p.cols); c0 += CHUNK) {", "glsl"),
 ("vulkan tile kernel: both halves of 32 columns decode the first sixteen", "engine-backend", GLSL+"fused_dequant_gemm.comp",
  "            uint c0 = k0 + 16u * w_half;", "            uint c0 = k0;", "glsl"),
 ("vulkan tile kernel: four columns are multiplied by the activations of the first of them", "engine-backend", GLSL+"fused_dequant_gemm.comp",
  "                    uint xb = b + (4u * f + i) * 4u;", "                    uint xb = b + (4u * f) * 4u;", "glsl"),
 ("vulkan kernels: the tile kernels sum in two steps where the small-batch ones fuse", "engine-backend", GLSL+"dequant.glsl",
  "    precise vec4 r;\n    if (FUSED) {\n        r = fma(wgt, v, sum);", "    precise vec4 r;\n    if (FUSED) {\n        r = sum + wgt * v;", "glsl"),
 ("vulkan kernel: Q5_0 gives every four weights the fifth bits of the first four", "engine-backend", GLSL+"dequant.glsl",
  "            uint top = spread4((fifth >> (e + 4u * i)) & 0xFu) << 4;", "            uint top = spread4((fifth >> e) & 0xFu) << 4;", "glsl"),
 ("vulkan kernel: the first of four spread bits is lost", "engine-backend", GLSL+"dequant.glsl",
  "    return (bits * 0x00204081u) & 0x01010101u;", "    return (bits * 0x00204080u) & 0x01010101u;", "glsl"),
 ("vulkan kernel: Q8_0 reads every fourth byte as unsigned", "engine-backend", GLSL+"dequant.glsl",
  "        put4(ld_word(q + 4u * i) ^ 0x80808080u, 128, d, 4u * i);", "        put4(ld_word(q + 4u * i) ^ 0x00808080u, 128, d, 4u * i);", "glsl"),
 ("vulkan kernel: Q6_K takes every quarter's high bits from the first quarter's", "engine-backend", GLSL+"dequant.glsl",
  "            uint high = (ld_word(qh + 4u * i) >> pair_shift) & 0x03030303u;", "            uint high = (ld_word(qh + 4u * i) >> 0u) & 0x03030303u;", "glsl"),
 ("vulkan kernel: Q6_K gives 32 weights the scale of the first sixteen", "engine-backend", GLSL+"dequant.glsl",
  "        precise float dl = d * float(ld_i8(sc + h));", "        precise float dl = d * float(ld_i8(sc));", "glsl"),
 ("vulkan kernel: Q4_0 decodes the second sixteen weights of a block from the low nibbles again", "engine-backend", GLSL+"dequant.glsl",
  "        uint shift = (c0 % 32u) / 4u + 4u * h;", "        uint shift = (c0 % 32u) / 4u;", "glsl"),
 ("vulkan kernel: Q4_K loses the high bits of the scales of the last four sub-blocks", "engine-backend", GLSL+"dequant.glsl",
  "        scale = (ld_u8(sc + sub + 4u) & 0xFu) | ((ld_u8(sc + sub - 4u) >> 6) << 4);", "        scale = ld_u8(sc + sub + 4u) & 0xFu;", "glsl"),
 ("vulkan kernel: a word that is not aligned loses the bytes of the next word", "engine-backend", GLSL+"dequant.glsl",
  "    return (w[i] >> s) | ((w[i + 1u] << 1) << (31u - s));", "    return w[i] >> s;", "glsl"),
 ("vulkan kernel: the fourth byte of a word is decoded as the third", "engine-backend", GLSL+"dequant.glsl",
  "    ivec4 q = ivec4((uvec4(word) >> uvec4(0u, 8u, 16u, 24u)) & 0xFFu) - k;", "    ivec4 q = ivec4((uvec4(word) >> uvec4(0u, 8u, 16u, 16u)) & 0xFFu) - k;", "glsl"),
 ("vulkan attention: positions past the end of a context count", "engine-backend", GLSL+"paged_attention.comp",
  "        float wgt = i < count ? exp(weight[i] - m) : 0.0;", "        float wgt = exp(weight[i] - m);", "glsl"),
 ("vulkan attention: every position of a segment takes the first position's value", "engine-backend", GLSL+"paged_attention.comp",
  "            acc += weight[i] * kv_pair(place[i] + p.value_base, pair);", "            acc += weight[i] * kv_pair(place[0] + p.value_base, pair);", "glsl"),
 ("vulkan attention: the second two of four half-float elements are read as the first two", "engine-backend", GLSL+"paged_attention.comp",
  "halves_to_floats(pool[at + 2u * i + 1u]));", "halves_to_floats(pool[at + 2u * i]));", "glsl"),
 ("vulkan attention: a segment's sum of weights is its first invocation's", "engine-backend", GLSL+"paged_attention.comp",
  "            total += lane_sum[k];", "            total += lane_sum[0];", "glsl"),
 ("vulkan attention: an invocation takes the largest score from its own positions only", "engine-backend", GLSL+"paged_attention.comp",
  "        m = max(m, lane_max[k]);", "        m = max(m, lane_max[lane]);", "glsl"),
 ("vulkan attention: every strip of segments is given the worths of the first", "engine-backend", GLSL+"paged_attention_combine.comp",
  "            float mi = partial[base + min(strip + thread, end - 1u) * stride];", "            float mi = partial[base + min(thread, end - 1u) * stride];", "glsl"),
 ("vulkan attention: the last segment counts again for every place left in its strip", "engine-backend", GLSL+"paged_attention_combine.comp",
  "            worth[thread] = strip + thread < end ? wv : 0.0;", "            worth[thread] = wv;", "glsl"),
 ("vulkan attention: an invocation takes the largest maximum from its own segments only", "engine-backend", GLSL+"paged_attention_combine.comp",
  "            largest = max(largest, lane_max[k]);", "            largest = max(largest, lane_max[thread]);", "glsl"),
 ("vulkan norm: only the first 32 invocations' squares count", "engine-backend", GLSL+"rmsnorm.comp",
  "    for (uint g = 0u; g < THREADS / 32u; g++) {", "    for (uint g = 0u; g < 1u; g++) {", "glsl"),
 ("vulkan: every sized kernel is built with work groups of 32 invocations", "engine-backend", BK+"vulkan/gpu.rs",
  "        values[..4].copy_from_slice(&self.pipelines[index].local_x.to_ne_bytes());", "        values[..4].copy_from_slice(&32u32.to_ne_bytes());", "vulkan"),
 ("vulkan: a device whose half conversion is exact is not left to convert halves", "engine-backend", BK+"vulkan/gpu.rs",
  "            None => true,\n            Some((half, got, want)) => {", "            None => false,\n            Some((half, got, want)) => {", "vulkan"),
 ("vulkan: a device whose fma is fused is not left to use it", "engine-backend", BK+"vulkan/gpu.rs",
  "            None => true,\n            Some((form, [a, b, c], got, want)) => {", "            None => false,\n            Some((form, [a, b, c], got, want)) => {", "vulkan"),
 ("vulkan: the check of a device's fma looks at its first case only", "engine-backend", BK+"vulkan/gpu.rs",
  "            (bits != want.to_bits()).then_some((i, f32::from_bits(bits), want))", "            (bits != want.to_bits() && i == 0).then_some((i, f32::from_bits(bits), want))"),
 ("vulkan: the small-batch kernels are told a work group has one row", "engine-backend", BK+"vulkan/mod.rs",
  "            group_rows: group_rows as u32,", "            group_rows: 1,", "vulkan"),
 ("vulkan: a work group of the small-batch kernels is given a row more than it has invocations for", "engine-backend", BK+"vulkan/mod.rs",
  "    (threads / chunks).clamp(1, GEMV_PARTS / chunks)", "    (threads / chunks + 1).clamp(1, GEMV_PARTS / chunks)"),
 ("vulkan attention: a second call starts again at the batch's first token", "engine-backend", BK+"vulkan/mod.rs",
  "                    first_token: first as u32,", "                    first_token: 0,", "vulkan"),
 ("vulkan attention: a batch is given room for one attention call a layer", "engine-backend", BK+"vulkan/mod.rs",
  "            * (CALLS_PER_LAYER + 2 * most_attention_calls(t, partial_slots, most_segs))", "            * (CALLS_PER_LAYER + 2)", "vulkan"),
 ("vulkan attention: the buffer of segments holds eight for each token of a batch and no whole context", "engine-backend", BK+"vulkan/mod.rs",
  "        let partial_slots = (t * PARTIAL_SLOTS_PER_TOKEN).max(most_segs);", "        let partial_slots = t * PARTIAL_SLOTS_PER_TOKEN;", "vulkan"),
 ("vulkan: the tile kernels' loop rounds are counted for one 32 of columns a chunk", "engine-backend", BK+"vulkan/mod.rs",
  "    chunks * (1 + 2 * columns_32 + 1) + 1 + (4 * (1 + 4 + 1) + 1)", "    chunks * (1 + columns_32 + 1) + 1 + (4 * (1 + 4 + 1) + 1)"),
 ("vulkan: the combine kernel's loop over a strip is not counted", "engine-backend", BK+"vulkan/mod.rs",
  "    (segs.div_ceil(threads) + 1) + (threads + 1) + segs.div_ceil(8) * (1 + 8 + 1) + 1", "    (segs.div_ceil(threads) + 1) + (threads + 1) + segs.div_ceil(8) + 1"),
 # After Phase 4, speed: barriers only between Vulkan commands that need an order.
 ("vulkan order: a read of a buffer that was written needs no barrier", "engine-backend", BK+"vulkan/gpu.rs",
  "                .any(|&(used, written)| used == buffer && (writes || written))", "                .any(|&(used, written)| used == buffer && writes)"),
 ("vulkan order: a write of a buffer that was only read needs no barrier", "engine-backend", BK+"vulkan/gpu.rs",
  "                .any(|&(used, written)| used == buffer && (writes || written))", "                .any(|&(used, written)| used == buffer && written)"),
 ("vulkan order: every second use of a buffer gets a barrier, two reads too", "engine-backend", BK+"vulkan/gpu.rs",
  "                .any(|&(used, written)| used == buffer && (writes || written))", "                .any(|&(used, _)| used == buffer)"),
 ("vulkan order: a full list of used buffers is not a barrier", "engine-backend", BK+"vulkan/gpu.rs",
  "        conflict || self.count + buffers.len() > TRACKED", "        conflict"),
 ("vulkan order: the list of used buffers is full one buffer late", "engine-backend", BK+"vulkan/gpu.rs",
  "        conflict || self.count + buffers.len() > TRACKED", "        conflict || self.count + buffers.len() > TRACKED + 1"),
 ("vulkan order: a barrier does not clear the list of used buffers", "engine-backend", BK+"vulkan/gpu.rs",
  "    fn clear(&mut self) {\n        self.count = 0;", "    fn clear(&mut self) {\n        let _ = self.count;"),
 ("vulkan order: a buffer read after it was written counts as read", "engine-backend", BK+"vulkan/gpu.rs",
  "                Some((_, written)) => *written |= writes,", "                Some((_, written)) => *written = writes,"),
 ("vulkan order: every buffer a command uses counts as written", "engine-backend", BK+"vulkan/gpu.rs",
  "                    self.buffers[self.count] = (buffer, writes);", "                    self.buffers[self.count] = (buffer, true);"),
 ("vulkan order: a block is read only if one of its members is", "engine-backend", BK+"vulkan/gpu.rs",
  "                n > 0 && (0..n).all(|m| read_only_members.contains(&(id, m)))", "                n > 0 && (0..n).any(|m| read_only_members.contains(&(id, m)))"),
 ("vulkan order: a block without members is read only", "engine-backend", BK+"vulkan/gpu.rs",
  "                n > 0 && (0..n).all(|m| read_only_members.contains(&(id, m)))", "                (0..n).all(|m| read_only_members.contains(&(id, m)))"),
 ("vulkan order: a buffer the module does not name is read only", "engine-backend", BK+"vulkan/gpu.rs",
  "    Ok(all & (written | !read_only))", "    Ok(all & written)"),
 ("vulkan order: a binding one of whose two variables is read only is read only", "engine-backend", BK+"vulkan/gpu.rs",
  "    Ok(all & (written | !read_only))", "    Ok(all & !read_only)"),
 ("vulkan order: a read-only member of any block seals every block", "engine-backend", BK+"vulkan/gpu.rs",
  "                read_only_members.push((w[1], w[2]));", "                read_only_members.push((w[1], w[2]));\n                read_only_ids.extend(variables.iter().map(|v| v.0));\n                read_only_ids.extend(bindings.iter().map(|b| b.0));"),
 ("vulkan order: a kernel bound to more buffers than the backend gives it is not refused", "engine-backend", BK+"vulkan/gpu.rs",
  "        if binding as usize >= buffers {\n            return Err(bad(format!(\n                \"it binds a buffer at", "        if binding as usize >= buffers + 32 {\n            return Err(bad(format!(\n                \"it binds a buffer at"),
 ("vulkan order: a read-only variable seals every buffer", "engine-backend", BK+"vulkan/gpu.rs",
  "        let sealed = read_only_ids.contains(&variable)", "        let sealed = !read_only_ids.is_empty()"),
 ("vulkan order: an array of blocks is not looked into", "engine-backend", BK+"vulkan/gpu.rs",
  "        for _ in 0..=arrays.len() {", "        for _ in 0..0 {"),
 ("vulkan order: an array type that contains itself is not refused", "engine-backend", BK+"vulkan/gpu.rs",
  "        if block.is_some_and(|id| find(&arrays, id).is_some()) {", "        if false && block.is_some_and(|id| find(&arrays, id).is_some()) {"),
 ("vulkan order: a variable of any storage class counts as a storage buffer", "engine-backend", BK+"vulkan/gpu.rs",
  "            (OP_VARIABLE, 4..) if w[3] == STORAGE_BUFFER => variables.push((w[2], w[1])),", "            (OP_VARIABLE, 4..) => variables.push((w[2], w[1])),"),
 ("vulkan order: a module whose bindings are not all read is read anyway", "engine-backend", BK+"vulkan/gpu.rs",
  "    if unread {\n        return Ok(all);\n    }\n", ""),
 ("vulkan order: a storage buffer without a binding is passed over", "engine-backend", BK+"vulkan/gpu.rs",
  '            return Err(bad("it has a storage buffer without a binding".to_owned()));', '            continue;'),
 ("vulkan order: a module of blocks in the old style is read as if it had none", "engine-backend", BK+"vulkan/gpu.rs",
  "            (OP_DECORATE, 3) if w[2] == BUFFER_BLOCK => unread = true,\n", ""),
 ("vulkan order: the barrier a command needs is not given to the device", "engine-backend", BK+"vulkan/gpu.rs",
  "        if uses.needs_barrier(buffers) {\n            self.barrier();\n            uses.clear();", "        if uses.needs_barrier(buffers) {\n            uses.clear();", "vulkan"),
 ("vulkan order: a barrier is given to the device twice", "engine-backend", BK+"vulkan/gpu.rs",
  "        if uses.needs_barrier(buffers) {\n            self.barrier();\n            uses.clear();", "        if uses.needs_barrier(buffers) {\n            self.barrier();\n            self.barrier();\n            uses.clear();", "vulkan"),
 ("vulkan order: after a barrier the batch goes on with the old list of used buffers", "engine-backend", BK+"vulkan/gpu.rs",
  "            self.barrier();\n            uses.clear();\n        }\n        record();", "            self.barrier();\n        }\n        record();", "vulkan"),
 ("vulkan order: the barrier a command needs is recorded after the command", "engine-backend", BK+"vulkan/gpu.rs",
  "        if uses.needs_barrier(buffers) {\n            self.barrier();\n            uses.clear();\n        }\n        record();\n        self.traced(name, buffers, None);", "        let late = uses.needs_barrier(buffers);\n        record();\n        self.traced(name, buffers, None);\n        if late {\n            self.barrier();\n            uses.clear();\n        }", "vulkan"),
 ("vulkan order: the buffers of a command are not noted", "engine-backend", BK+"vulkan/gpu.rs",
  "        uses.note(buffers);\n        self.uses.set(uses);", "        self.uses.set(uses);", "vulkan"),
 ("vulkan order: the list of used buffers is not kept from one command to the next", "engine-backend", BK+"vulkan/gpu.rs",
  "        uses.note(buffers);\n        self.uses.set(uses);", "        uses.note(buffers);", "vulkan"),
 ("vulkan order: a kernel counts as reading every buffer", "engine-backend", BK+"vulkan/gpu.rs",
  "            *slot = (buffer.raw, pipeline.writes & (1 << i) != 0);", "            *slot = (buffer.raw, false);", "vulkan"),
 ("vulkan order: a kernel's written buffers are the ones bound one place later", "engine-backend", BK+"vulkan/gpu.rs",
  "            *slot = (buffer.raw, pipeline.writes & (1 << i) != 0);", "            *slot = (buffer.raw, pipeline.writes & (2 << i) != 0);", "vulkan"),
 ("vulkan order: a kernel's last buffer is not counted as used", "engine-backend", BK+"vulkan/gpu.rs",
  "        self.command(def.name, &used[..buffers.len()], || unsafe {", "        self.command(def.name, &used[..buffers.len() - 1], || unsafe {", "vulkan"),
 ("vulkan order: what a kernel writes is not read from its module", "engine-backend", BK+"vulkan/gpu.rs",
  "        self.pipelines[index].writes = written_bindings(kernel.name, words, kernel.buffers)?;", "        written_bindings(kernel.name, words, kernel.buffers)?;", "vulkan"),
 ("vulkan order: what a kernel writes is read from the shipped module, not the one it is built from", "engine-backend", BK+"vulkan/gpu.rs",
  "        self.pipelines[index].writes = written_bindings(kernel.name, words, kernel.buffers)?;", "        self.pipelines[index].writes =\n            written_bindings(kernel.name, &spirv_words(kernel.name, kernel.spirv)?, kernel.buffers)?;", "vulkan"),
 ("vulkan order: a copy counts as reading the buffer it writes", "engine-backend", BK+"vulkan/gpu.rs",
  "        let used = [(src.raw, false), (dst.raw, true)];", "        let used = [(src.raw, false), (dst.raw, false)];", "vulkan"),
 ("vulkan order: a copy counts as writing the buffer it reads", "engine-backend", BK+"vulkan/gpu.rs",
  "        let used = [(src.raw, false), (dst.raw, true)];", "        let used = [(src.raw, true), (dst.raw, true)];", "vulkan"),
 ("vulkan order: a batch opens without a barrier", "engine-backend", BK+"vulkan/gpu.rs",
  "        pass.barrier();\n        Ok(pass)", "        Ok(pass)", "vulkan"),
 ("vulkan order: a batch opens with the barrier to the host", "engine-backend", BK+"vulkan/gpu.rs",
  "        pass.barrier();\n        Ok(pass)", "        pass.barrier_to_host();\n        Ok(pass)", "vulkan"),
 ("vulkan order: a batch closes without the barrier to the host", "engine-backend", BK+"vulkan/gpu.rs",
  "        self.barrier_to_host();\n        let core = &self.gpu.core;", "        let core = &self.gpu.core;", "vulkan"),
 ("vulkan order: a batch closes with a barrier that orders commands, not the one to the host", "engine-backend", BK+"vulkan/gpu.rs",
  "        self.barrier_to_host();\n        let core = &self.gpu.core;", "        self.barrier();\n        let core = &self.gpu.core;", "vulkan"),
 ("vulkan order: a barrier orders kernel calls only, not copies", "engine-backend", BK+"vulkan/gpu.rs",
  "        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;\n        self.pipeline_barrier(stages, write, stages, read | write);", "        let stages = vk::PipelineStageFlags::COMPUTE_SHADER;\n        self.pipeline_barrier(stages, write, stages, read | write);", "vulkan"),
 ("vulkan order: a barrier makes what was written visible to reads only", "engine-backend", BK+"vulkan/gpu.rs",
  "        self.pipeline_barrier(stages, write, stages, read | write);", "        self.pipeline_barrier(stages, write, stages, read);", "vulkan"),
 ("vulkan order: a barrier makes nothing that was written available", "engine-backend", BK+"vulkan/gpu.rs",
  "        self.pipeline_barrier(stages, write, stages, read | write);", "        self.pipeline_barrier(stages, read, stages, read | write);", "vulkan"),
 ("vulkan order: the barrier to the host leaves out what copies wrote", "engine-backend", BK+"vulkan/gpu.rs",
  "            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,\n            vk::PipelineStageFlags::HOST,", "            vk::AccessFlags::SHADER_WRITE,\n            vk::PipelineStageFlags::HOST,", "vulkan"),
 ("vulkan order: the barrier to the host is for host writes", "engine-backend", BK+"vulkan/gpu.rs",
  "            vk::AccessFlags::HOST_READ,", "            vk::AccessFlags::HOST_WRITE,", "vulkan"),
 ("vulkan order: a batch starts with the buffers of the batch before it", "engine-backend", BK+"vulkan/gpu.rs",
  "            uses: Cell::new(Uses::NONE),", "            uses: Cell::new(Uses { buffers: [(vk::Buffer::null(), true); TRACKED], count: TRACKED }),", "vulkan"),
 ("vulkan order: a batch that is dropped loses the record of commands", "engine-backend", BK+"vulkan/gpu.rs",
  "        if let Some(kept) = self.trace.get_mut().take() {\n            self.rec.trace = Some(kept);", "        if let Some(kept) = self.trace.get_mut().take() {\n            self.rec.trace = Some(kept).filter(|_| !self.recording);", "vulkan"),
 ("vulkan order: a buffer a kernel reads and writes is also recorded as only read", "engine-backend", BK+"vulkan/gpu.rs",
  "                    if writes_it == written && !writes.contains(&buffer) && !reads.contains(&buffer)", "                    if writes_it == written && !reads.contains(&buffer)", "vulkan"),
 ("vulkan order: commands are kept without being asked for", "engine-backend", BK+"vulkan/gpu.rs",
  "                passes: 0,\n                trace: None,", "                passes: 0,\n                trace: Some(Vec::new()),", "vulkan"),
 ("vulkan order: the small-batch kernels' weights are not declared read only", "engine-backend", GLSL+"fused_dequant_gemv.comp",
  "binding = 0) readonly buffer Weights { uint w[]; };", "binding = 0) buffer Weights { uint w[]; };", "glsl"),
 ("vulkan order: the attention kernel's pool is not declared read only", "engine-backend", GLSL+"paged_attention.comp",
  "binding = 2) readonly buffer Pool { uint pool[]; };", "binding = 2) buffer Pool { uint pool[]; };", "glsl"),

 # After Phase 4, speed: the CPU backend on several threads.
 ("cpu threads: one part more than there are", "engine-backend", BK+"cpu/workers.rs",
  "            if part >= job.parts {", "            if part > job.parts {"),
 ("cpu threads: a panic on a started thread is swallowed", "engine-backend", BK+"cpu/workers.rs",
  "        if shared.panicked.swap(false, Ordering::SeqCst) {", "        if shared.panicked.swap(false, Ordering::SeqCst) && false {"),
 ("cpu threads: two started threads have the same number", "engine-backend", BK+"cpu/workers.rs",
  "                .spawn(move || shared.started_thread(index))", "                .spawn(move || shared.started_thread(1))"),
 ("cpu threads: no thread is accepted", "engine-backend", BK+"cpu/workers.rs",
  "        if threads == 0 {\n            return Err(EngineError::Config(", "        if false {\n            return Err(EngineError::Config("),
 ("cpu threads: a place one past the slice may be written", "engine-backend", BK+"cpu/workers.rs",
  "        assert!(index < self.len);", "        assert!(index <= self.len);"),
 ("cpu threads: a range that ends past the slice may be taken", "engine-backend", BK+"cpu/workers.rs",
  "        assert!(start <= self.len && len <= self.len - start);", "        assert!(start <= self.len && len <= self.len);"),
 ("cpu threads: the number asked for is not the number used", "engine-backend", BK+"cpu/mod.rs",
  "        let workers = Workers::new(threads)?;", "        let workers = Workers::new(threads.min(2))?;"),
 ("cpu threads: the rows left over after whole parts are not computed", "engine-backend", BK+"cpu/mod.rs",
  "    workers.run(rows.div_ceil(per_part), &|thread, part| {", "    workers.run(rows / per_part, &|thread, part| {"),
 ("cpu threads: the threads decode weight rows into one buffer", "engine-backend", BK+"cpu/mod.rs",
  "        let row_buf = unsafe { row_bufs.slice(thread * row_len, m.cols) };", "        let row_buf = unsafe { row_bufs.slice(0, m.cols) };"),
 ("cpu threads: the threads keep attention weights in one buffer", "engine-backend", BK+"cpu/mod.rs",
  "                        scores_buf.slice(thread * group * max_ctx, group * max_ctx),", "                        scores_buf.slice(0, group * max_ctx),"),
 ("cpu threads: the threads decode keys and values into one buffer", "engine-backend", BK+"cpu/mod.rs",
  "                        kv_heads_buf.slice(thread * head_dim, head_dim),", "                        kv_heads_buf.slice(0, head_dim),"),
 ("cpu threads: every token attends through the first row's block table", "engine-backend", BK+"cpu/mod.rs",
  "                batch.block_table_offsets[r],\n                batch.block_table_offsets[r + 1],", "                batch.block_table_offsets[0],\n                batch.block_table_offsets[1],"),
 ("cpu threads: only the first head of keys of a token is attended", "engine-backend", BK+"cpu/mod.rs",
  "                let (i, g) = (part / kv_heads, part % kv_heads);", "                let (i, g) = (part / kv_heads, 0);"),
 ("cpu threads: attention is not started from zero", "engine-backend", BK+"cpu/mod.rs",
  "                out.fill(0.0);\n                for j in 0..ctx {", "                for j in 0..ctx {"),
 ("cpu threads: only the first token is activated", "engine-backend", BK+"cpu/mod.rs",
  "            workers.run(t, &|_, i| {", "            workers.run(t.min(1), &|_, i| {"),
 ("cpu threads: a matrix product allocates on the thread that shares it out", "engine-backend", BK+"cpu/mod.rs",
  "    let failed = OnceLock::new();", "    let failed = OnceLock::new();\n    std::hint::black_box(vec![0u8; 8]);"),
 ("cpu threads: a started thread allocates for every piece of work", "engine-scheduler", BK+"cpu/workers.rs",
  "            seen = epoch;", "            seen = epoch;\n            std::hint::black_box(vec![0u8; 8]);"),
 ("launch: the number of CPU threads asked for is ignored", "engine-scheduler", SCH+"launch.rs",
  "            self.opts\n                .cpu_threads\n                .unwrap_or_else(engine_backend::cpu::default_threads),", "            None::<usize>.unwrap_or_else(engine_backend::cpu::default_threads),"),
 ("cli: `--threads 0` is accepted", "engine-cli", "crates/engine-cli/src/setup.rs",
  "        if cpu_threads == Some(0) {", "        if cpu_threads == Some(usize::MAX) {"),
 ("cli: `--threads` is accepted with a GPU backend", "engine-cli", "crates/engine-cli/src/setup.rs",
  "        if cpu_threads.is_some() && matches!(backend, BackendChoice::Metal | BackendChoice::Vulkan)", "        if cpu_threads.is_none() && matches!(backend, BackendChoice::Metal | BackendChoice::Vulkan)"),
 ("cli: `--threads` does not reach the launcher", "engine-cli", "crates/engine-cli/src/setup.rs",
  "            extra_eos: Vec::new(),\n            cpu_threads,\n        };", "            extra_eos: Vec::new(),\n            cpu_threads: None,\n        };"),
 ("decoder: Q5_K ignores the fifth bit", "engine-backend", BK+"dequant.rs",
  "let high = ((qh[l] >> s) & 1) << 4;", "let high = ((qh[l] >> s) & 0) << 4;"),
 ("decoder: Q5_K ignores the block's minimum", "engine-backend", BK+"dequant.rs",
  "let ml = dmin * f32::from(min);\n                    let chunk = s / 2;\n                    let shift = 4 * (s % 2);\n                    for l in 0..32 {\n                        let low =",
  "let ml = 0.0 * dmin * f32::from(min);\n                    let chunk = s / 2;\n                    let shift = 4 * (s % 2);\n                    for l in 0..32 {\n                        let low ="),
 ("decoder: IQ4_NL takes its nibbles in the wrong order", "engine-backend", BK+"dequant.rs",
  "y[j] = d * f32::from(IQ4_NL_VALUES[usize::from(qs[j] & 0xF)]);\n                    y[j + 16] = d * f32::from(IQ4_NL_VALUES[usize::from(qs[j] >> 4)]);",
  "y[j] = d * f32::from(IQ4_NL_VALUES[usize::from(qs[j] >> 4)]);\n                    y[j + 16] = d * f32::from(IQ4_NL_VALUES[usize::from(qs[j] & 0xF)]);"),
 ("split sets: a tensor's part is not recorded", "engine-weights", "crates/engine-weights/src/gguf.rs",
  "let part = self.parts.len() as u32;", "let part = 0 * self.parts.len() as u32;"),
 ("qwen3: the query heads are not normalised", "engine-backend", BK+"cpu/mod.rs",
  "if let Some(w) = &a.q_norm {", "if let Some(w) = &a.q_norm.as_ref().filter(|_| false) {"),
 ("qwen3: the key heads are not normalised", "engine-backend", BK+"cpu/mod.rs",
  "if let Some(w) = &a.k_norm {", "if let Some(w) = &a.k_norm.as_ref().filter(|_| false) {"),
 ("qwen3: queries are read at the hidden size's stride, not the query width's", "engine-backend", BK+"cpu/mod.rs",
  "let q = &q[i * q_dim + h * head_dim..][..head_dim];", "let q = &q[i * hidden + h * head_dim..][..head_dim];"),
 ("qwen3: the head-norm flag is not set", "engine-core", "crates/engine-core/src/arch.rs",
  "qk_norm: matches!(arch, ModelArch::Qwen3 | ModelArch::Qwen3Moe),", "qk_norm: false,"),
 ("experts: the chosen weights are not renormalised", "engine-backend", BK+"cpu/mod.rs",
  "if m.normalize_weights {", "if !m.normalize_weights {"),
 ("experts: the smallest probabilities are chosen", "engine-backend", BK+"cpu/mod.rs",
  "if best.is_none_or(|b| p > probs[b]) {", "if best.is_none_or(|b| p < probs[b]) {"),
 ("experts: one expert fewer is used per token", "engine-backend", BK+"cpu/mod.rs",
  "let (e_count, k) = (m.experts.len(), m.experts_per_token);", "let (e_count, k) = (m.experts.len(), m.experts_per_token - 1);"),
 ("experts: a token's place in its expert's group is overwritten", "engine-backend", BK+"cpu/mod.rs",
  "                ms.cursor[e] += 1;\n", "                ms.cursor[e] += 0;\n"),
 ("experts: every expert is the first slice of the tensor", "engine-backend", BK+"model.rs",
  "offset: t.file_offset as usize + e * rows * row_bytes,", "offset: t.file_offset as usize + 0 * e * rows * row_bytes,"),
 ("experts: a weights scale of 0 is kept instead of meaning none", "engine-core", "crates/engine-core/src/arch.rs",
  "None | Some(0.0) => 1.0,", "None => 1.0,"),
 ("metal: qwen3 blocks are not refused", "engine-backend", BK+"metal/mod.rs",
  "        if let Some(what) = weights.cpu_only() {", "        if let Some(what) = weights.cpu_only().filter(|_| false) {", "metal"),
 ("vulkan: qwen3 blocks are not refused", "engine-backend", BK+"vulkan/mod.rs",
  "        if let Some(what) = weights.cpu_only() {", "        if let Some(what) = weights.cpu_only().filter(|_| false) {"),
]
only = set(sys.argv[1:])
originals = {}
for entry in M:
    originals.setdefault(entry[2], (root / entry[2]).read_text())
spv_dir = root / GLSL / "spv"
spv = {f: f.read_bytes() for f in sorted(spv_dir.iterdir())}
env = dict(os.environ)
brew_loader = "/opt/homebrew/lib/libvulkan.dylib"
if "VORTEX_VULKAN_LOADER" not in env and os.path.exists(brew_loader):
    env["VORTEX_VULKAN_LOADER"] = brew_loader
VULKAN_TESTS = ["--lib", "--test", "vulkan_parity", "--test", "zero_alloc", "--", "--include-ignored", "--test-threads=1"]


def restore_spv():
    for f in spv_dir.iterdir():
        if f not in spv:
            f.unlink()
    for f, data in spv.items():
        if not f.exists() or f.read_bytes() != data:
            f.write_bytes(data)


def record(line):
    print(line, flush=True)


try:
    for n, (name, crate, f, old, new, *needs) in enumerate(M, 1):
        if only and str(n) not in only:
            continue
        needs = needs[0] if needs else ""
        src = originals[f]
        if src.count(old) != 1:
            record(f"M{n:02} SKIPPED (pattern found {src.count(old)} times): {name}")
            continue
        if needs == "metal" and platform.system() != "Darwin":
            record(f"M{n:02} NOT RUN (needs macOS): {name}")
            continue
        if needs in ("vulkan", "glsl") and platform.system() == "Darwin" and "VORTEX_VULKAN_LOADER" not in env:
            record(f"M{n:02} NOT RUN (no Vulkan loader; see the top of this script): {name}")
            continue
        (root / f).write_text(src.replace(old, new))
        try:
            if needs == "glsl":
                r = subprocess.run(["scripts/build-shaders.sh"], cwd=root, capture_output=True, text=True, timeout=600)
                if r.returncode != 0:
                    last = (r.stdout + r.stderr).strip().splitlines()[-1:]
                    record(f"M{n:02} NOT RUN (the kernel did not compile: {' '.join(last)[:120]}): {name}")
                    continue
            tests = VULKAN_TESTS if needs in ("vulkan", "glsl") else []
            # In a session of its own, so that a test run that hangs can be stopped with
            # everything it started (a test binary, a server under test).
            run = subprocess.Popen(["cargo", "test", "-p", crate, "--no-fail-fast", *tests], cwd=root, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            try:
                text, _ = run.communicate(timeout=900)
            except subprocess.TimeoutExpired:
                os.killpg(run.pid, signal.SIGKILL)
                run.communicate()
                record(f"M{n:02} HUNG (the tests did not end in 15 minutes; they were stopped): {name}")
                continue
        finally:
            (root / f).write_text(src)
            if needs == "glsl":
                restore_spv()
        if "error: could not compile" in text or re.search(r"^error(\[E\d+\])?:", text, re.M) and "test failed" not in text:
            first = next((l for l in text.splitlines() if l.startswith("error")), "")
            record(f"M{n:02} DID NOT COMPILE ({first[:120]}): {name}")
            continue
        failed = sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED", text, re.M)))
        passed = sum(int(x) for x in re.findall(r"^test result: \w+\. (\d+) passed", text, re.M))
        verdict = "CAUGHT" if failed else "NOT CAUGHT"
        record(f"M{n:02} {verdict} by {len(failed)} tests ({passed} still pass): {name}" + ("\n      " + ", ".join(failed[:8]) + (" ..." if len(failed) > 8 else "") if failed else ""))
finally:
    for f, src in originals.items():
        (root / f).write_text(src)
    restore_spv()
record("sources restored: " + " ".join(f"{f}={hashlib.sha256(src.encode()).hexdigest()[:12]}" for f, src in originals.items()))
