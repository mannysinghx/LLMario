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
  "(ops.dot)(q, &s.kv_head) * scale;", "(ops.dot)(q, &s.kv_head);"),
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
  "let ml = dmin * f32::from(min);", "let ml = 0.0 * dmin * f32::from(min);"),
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
  "                scale: 1.0 / (head_dim as f32).sqrt(),", "                scale: 1.0,", "vulkan"),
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
  "    uint first = (head / (p.heads / p.kv_heads)) * p.head_dim;", "    uint first = (head % p.kv_heads) * p.head_dim;", "glsl"),
 ("vulkan kernel: Q4_K ignores the block's minimum", "engine-backend", GLSL+"fused_dequant_gemv.comp",
  "            s += d * float(scale) * dot - dmin * float(minimum) * sum;", "            s += d * float(scale) * dot;", "glsl"),
 ("vulkan kernel: Q6_K is off by one step", "engine-backend", GLSL+"fused_dequant_gemv.comp",
  "a1 += float(int((lo0 & 0xFu) | ((hi & 3u) << 4)) - 32) * x[xs + l];", "a1 += float(int((lo0 & 0xFu) | ((hi & 3u) << 4)) - 31) * x[xs + l];", "glsl"),
 ("vulkan kernel: biases are not added", "engine-backend", GLSL+"fused_dequant_gemv.comp",
  "        acc += vectors[p.bias_offset + id.x];", "        acc += 0.0 * vectors[p.bias_offset + id.x];", "glsl"),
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
  "    context * (3 * (head_dim + 1) + 2) + 2 * (head_dim + 1) + 2", "    context * (3 * head_dim + 2) + 2 * (head_dim + 1) + 2"),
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
 ("metal attention: a context is given one segment too few", "engine-backend", BK+"metal/mod.rs",
  "        let most = segs.max(position / SEGMENT + 1);", "        let most = segs.max(position / SEGMENT);", "metal"),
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
 ("metal: the check of the GPU's half conversion passes over subnormal halves", "engine-backend", BK+"metal/gpu.rs",
  "        (!same).then_some((h, got, want))", "        (!same && h & 0x7C00 != 0).then_some((h, got, want))", "metal"),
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
