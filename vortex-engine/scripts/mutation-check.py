#!/usr/bin/env python3
"""Mutation check for vortex-engine: break the code one way at a time, run the crate's tests,
and report which tests notice. A break that no test notices is a gap in the tests.

Usage: scripts/mutation-check.py [<number> ...]      (from vortex-engine/; no numbers = all)

Each mutation is a text replacement in one source file. The file is restored straight after its
test run, and every file again at the end, also when the script is interrupted. Run it on a
clean tree all the same: afterwards `git status --short` must show nothing new. A mutation whose
pattern no longer matches the source is reported as SKIPPED, and should then be rewritten, not
dropped. One run of all of them takes about five minutes.
"""
import hashlib
import pathlib
import re
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent.parent
KV, PROTO = "crates/engine-kv/src/", "crates/engine-proto/src/"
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
]
only = set(sys.argv[1:])
originals = {}
for _, _, f, _, _ in M:
    originals.setdefault(f, (root / f).read_text())
def record(line):
    print(line, flush=True)


try:
    for n, (name, crate, f, old, new) in enumerate(M, 1):
        if only and str(n) not in only:
            continue
        src = originals[f]
        if src.count(old) != 1:
            record(f"M{n:02} SKIPPED (pattern found {src.count(old)} times): {name}")
            continue
        (root / f).write_text(src.replace(old, new))
        try:
            r = subprocess.run(["cargo", "test", "-p", crate, "--no-fail-fast"], cwd=root, capture_output=True, text=True, timeout=900)
            text = r.stdout + r.stderr
        finally:
            (root / f).write_text(src)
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
record("sources restored: " + " ".join(f"{f}={hashlib.sha256(src.encode()).hexdigest()[:12]}" for f, src in originals.items()))
