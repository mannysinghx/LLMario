#!/usr/bin/env python3
"""Mutation check for vortex-engine: break the code one way at a time, run the crate's tests,
and report which tests notice. A break that no test notices is a gap in the tests.

Usage: scripts/mutation-check.py [<number> ...]      (from vortex-engine/; no numbers = all)

Each mutation is a text replacement in one source file. The file is restored straight after its
test run, and every file again at the end, also when the script is interrupted. Run it on a
clean tree all the same: afterwards `git status --short` must show nothing new. A mutation whose
pattern no longer matches the source is reported as SKIPPED, and should then be rewritten, not
dropped. One run of all of them takes about twenty minutes.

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
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent.parent
KV, PROTO = "crates/engine-kv/src/", "crates/engine-proto/src/"
BK, MTL, GLSL = "crates/engine-backend/src/", "shaders/metal/", "shaders/vulkan/"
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
 ("metal: Q4_K ignores the block's minimum", "engine-backend", MTL+"fused_dequant_gemv.metal",
  "            s += d * float(scale) * dot - dmin * float(minimum) * sum;", "            s += d * float(scale) * dot;", "metal"),
 ("metal: keys and values go to the block's first token", "engine-backend", MTL+"misc.metal",
  "        + ulong(target % p.block_tokens) * p.token_bytes;\n    ulong src", "        + ulong(0u) * p.token_bytes;\n    ulong src", "metal"),
 ("metal: attention scores are not scaled", "engine-backend", BK+"metal/mod.rs",
  "                scale: 1.0 / (head_dim as f32).sqrt(),", "                scale: 1.0,", "metal"),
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
            r = subprocess.run(["cargo", "test", "-p", crate, "--no-fail-fast", *tests], cwd=root, env=env, capture_output=True, text=True, timeout=900)
            text = r.stdout + r.stderr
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
