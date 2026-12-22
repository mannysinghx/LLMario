# Progress

Where the work on LLMario2 stands, so any session or person can pick it up. Side effects outside the
working tree are in [OPS_LOG.md](OPS_LOG.md).

## LLMario2 2.5.0 Beta 1: released, project finished (2026-12-21)

Owner: "build and release the next version and everything remaining and finish this one so we can exit the project". Published as a
prerelease on 2026-12-21 at 22:35 PST. `main` and llmario.com follow with the commit that has this line.

- **Fixed since 2.4.0:**
  1. The Mac ZIP's app opens straight from a download, and keeps its settings if it is moved afterwards.
  2. Drafted replies on Metal no longer lose their last words near the context limit. The 2.4.0 engine
     shortened 22 of 24 replies that filled a 512-token context on a 0.8B model. The new one shortened none.
  3. The Mac engine frees its chat cache when it sleeps (408 MB to 88 MB in the same test). Ordinary writing
     speed is unchanged: 1,015 against 1,023 tokens/s over six alternating pairs, same text.
  4. Studio: **Unload & check** when a model shows no room, and the current chat reloads its model after Unload.
- **Mac engine source:** `/Volumes/ARGUS5/PROJECTS/LLMario2/v2.5.0/engine`, which is `../current/engine` plus
  `LLMario2/native/chat-limits.patch`. Rebuild with `bash engine.sh` there. `bin/runtime` is
  `e0e2983d9dad23b5864a2a1903ff6ec804309cce8ad5b29d751ef7b399f6d5dd`. The Linux and Windows engines did not change.
- **Built from:** 5092b72, where the tag `llmario2-v2.5.0-beta.1` is, all four packages. Windows came from GitHub run 50990583825.
  - LLMario2-2.5.0-beta.1-Windows-x64-Native.zip `c0ecb07f24e02f37651ecdb8ca8ee23fb98abb2e3c3aa0193f96bffa68801fd1`
  - LLMario2-2.5.0-beta.1-mac-arm64.dmg `3be1349e4cc89fb62511055b1c2b09d9dc0b7bae845e6fe8389fd1253f9c0c40`
  - LLMario2-2.5.0-beta.1-mac-arm64.zip `276e6445fd53240283d1c6a2b36bfc670d8ebc457580d622c01493163e339ec7`
  - LLMario2-2.5.0-beta.1-portable.zip `2cfbd62a1f8225774d1f89acaf3c356d027d186a97b1709275491083cbb15757`
- **Checked:** local CI, and the live tests on both Mac engines. The final signed ZIP and DMG apps,
  marked as downloads, opened from a read-only copy, loaded a 0.8B model and answered. The ZIP app moved to a
  writable folder kept using the Library folder. `./llmario` and the portable package answered. In the DMG app a
  chat was unloaded, reopened and continued. The packaged Windows test passed on the GitHub runner.
  Six review agents checked the release. Every fault they confirmed was fixed before publishing.
- **Not tested:** a physical Windows PC, Windows GPUs, and web search or image tools in the signed app.
- **Known limits, left as they are:** a chat longer than the cache allows is reread. The launcher only enables the
  cache when two 4,096-token chats fit. With drafting on, undrafted tokens use the ordinary sampler. Trying
  the faster one gave no gain, so it was left out.
- **Nothing is in flight.** Ideas nobody asked for: parallel read-ahead at load, reading a document when it is
  attached, `draft-mtp` for models with MTP layers.
- **Undo the release:** `gh release delete llmario2-v2.5.0-beta.1 --cleanup-tag`, then revert the website and README
  links. The 2.4.0 files are also in `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/llmario2-2.4.0-published`.
- **To resume:** `scripts/ci-local.sh` tests a commit. Release steps are in `LLMario2/AGENTS.md`.

## LLMario2 only (2026-12-21)

Owner: "we only want to use llmario2 ... remove and cleanup everything old". Branch
`claude/openllm-loader-performance-38fe6f`, pushed to `main` (owner: "Push, back up, delete").

- **Done:** removed 723 files: the original app (`apps`, `crates`), `vortex-engine`, their docs, scripts,
  three GitHub workflows and all benchmark results from before LLMario2. The README, contributing guide,
  notice and `scripts/ci-local.sh` now cover LLMario2 only.
- **Added:** the RTX 4090 and H100 results the website cites. They were only on
  `codex/llmario2-hardware-benchmark`, so the website now links to `main` instead of that branch's commit.
- **Undo:** revert the commit titled "Keep only LLMario2 in the repository".
- **Gateway source:** LLMario2 packages still include `gateway`, a patched build of the original Rust app
  whose source was never in the repository. The Mac program comes from `p2-runtime/src` and the Linux one
  from `p2-decode/src`, both in `/Volumes/ARGUS5/PROJECTS/LLMario2` (`p13` is a later version that never
  shipped). Rebuilding proved it: Linux is identical, Mac differs only in its build ID and signature. Both
  sources, all libraries and build notes are in `llmario2-gateway-source.tar.gz`, saved in
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/gateway-source` and on the internal disk in
  `~/PROJECTS/LLMario2-gateway-source`. Both programs were built offline from the internal copy alone.
- **Removed from GitHub on 2026-12-21:** the 13 original LLMario releases, the 4 older LLMario2 releases,
  19 tags and 24 branches. Left: `main`, this branch, and the 2.4.0 Beta 1 release and tag. That release
  is a prerelease, so GitHub's "latest release" link has nothing to show.
- **Backup:** `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/github-before-llmario2-only` holds all 84 release
  files (checked against GitHub's checksums), the release notes (`releases.json`) and `repo.bundle`, which
  was test-restored with all 46 branches and tags. The 12 LLMario2 files removed earlier that day are in
  `llmario2-before-path-removal` beside it.
- **Benchmark commits:** a merge that changes no files keeps the 10 commits of
  `codex/llmario2-hardware-benchmark` in `main`, because the GPU reports link to scripts in them.
- **Unsaved work on this Mac, backed up 2026-12-21** in
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/local-before-llmario2-only`: uncommitted edits of the main
  checkout and of one old worktree (`base-commit.txt` + `changes.patch` + `untracked.tar`), and bundles of
  every local branch in both copies of the repository. The bundles and the main checkout were
  test-restored.
- **Build image deleted** on 2026-12-21: `/Volumes/ARGUS5/AIPROJECTS/LLMarioBuild.sparsebundle` (168 GB). Its
  2,169 files that were not build output are in `build-image-other-files.tar` in the same backup. Six old
  checkouts have a `target` link that now points nowhere. LLMario2 does not use it.
- **Old models kept** (owner, 2026-12-21: "if these models are resuable locally then keep them"). The eight
  in `LLMario-models` and `LLMario-beta-models` under `/Volumes/ARGUS5/AIPROJECTS` are complete. Two more folders
  were byte-for-byte duplicates of Qwen4 35B and Qwen3.8 27B and were deleted the same day. The five GGUF
  models in `LLMario-beta-models` loaded and answered in the LLMario2 engine. The two MLX folders need MLX,
  since LLMario2 opens GGUF only. `LLMario-bench` is hard links to one Qwen4 copy, so deleting it frees
  almost nothing.
- **Old checkouts removed** on 2026-12-21: ten worktrees and the copy in `~/PROJECTS/LLMario`. The main folder
  `/Volumes/ARGUS5/PROJECTS/LLMario` stays, because it holds the Git data, and is now a clean checkout of
  `main`. All local branches are kept. In `local-before-llmario2-only`, `old-copy-complete.tar.gz` is the whole
  old copy and `old-checkouts-other-files.tar.gz` holds the files Git and the release backups did not cover.
- **LLMario 0.2.6** is no longer in `/Applications`. Its settings (`~/.llmario`, `~/.llmario-beta`) remain.
- **Resume:** `scripts/ci-local.sh` tests the current commit on macOS and in a Linux container.

## Signed Mac packages for 2.4.0 Beta 1 (2026-12-21)

macOS blocked the first Mac files because they were not notarized. Owner: "Sign and replace". The DMG, Mac
ZIP and `SHA256SUMS` in the release were replaced at 21:43 PST. The tag did not move.

- **Built from** ec60d39 with `LLMARIO_NOTARIZE=1 bash build-app.sh --dmg` in `LLMario2`, with the Mac unlocked.
  `sign-mac.sh` signs all 107 programs with the Developer ID certificate, hardened runtime and no entitlements.
  Apple accepted the ZIP app, the DMG app and the DMG. Without that setting builds stay ad hoc signed.
- **Same app:** apart from signatures and `QUICKSTART.md`, the contents match the app that was replaced.
- **Checked on copies marked as browser downloads:** macOS reports "Notarized Developer ID". The DMG app opens,
  loads a 0.8B model, replies and quits cleanly, and the ZIP's `./llmario` answers. Before release a signed
  trial also passed both engines, CPU mode and a Hugging Face search. Speed is the same as the old app.
  Web search and image tools were not tested on the signed app.
- **Fixed in 2.5.0** (owner: "Fix the ZIP"): in the published 2.4.0 ZIP the app closes
  after about two seconds when a downloaded copy is opened from Finder, because macOS runs it from a read-only
  copy and it needs to save beside itself. `state_path()` in `window.py` now falls back to the DMG version's
  settings folder. A writable folder still keeps `LLMario Data` beside the app. Tested on test builds opened as
  downloads: the published app closed, the fixed one opened, loaded a 0.8B model and answered.
- **Also corrected in 2.5.0:** the `QUICKSTART.md` inside the portable ZIP, which still said the Mac app is not
  notarized. The Mac programs in that ZIP are ad hoc signed.
- **Undo:** the replaced files and notes are in
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/llmario2-2.4.0-before-signing`. Upload them with
  `gh release upload llmario2-v2.4.0-beta.1 --clobber`.

## LLMario2 2.4.0 Beta 1 packages (2026-12-21)

**Published as a prerelease on 2026-12-21 at 17:43 PST, and `main` and llmario.com updated at 17:44.**
Tag `llmario2-v2.4.0-beta.1` and `main` are at ebd87ba, which the Windows build used. The Mac and
portable packages were built from de03a5d, whose packaged files are the same. The commit with this
line is a local record. LLMario 0.2.6 was the latest full release until it was removed later that day.

- **Files:** `LLMario2/dist/` in the worktree `openllm-loader-performance-38fe6f` (git-ignored). SHA-256:
  - DMG `905b4efa77c540901f8954024428f80dd8220ea5fd662fd81240281ccfae27ed`
  - Mac ZIP `e91a26a68bc4f53f726a1b873b978bd9f74625d8da6fcc79155d16d840fcbee8`
  - portable ZIP `b1423125f649ac5765d9be331db9ff8bce49083607ceae2488311e08ebf6bf74`
  - Windows ZIP `28c3aeee75954277ee25d4ceeae3aee592c954d88487eba99476e534b675fb36` (GitHub run 50946591659)
- **Built with:** `bash build-app.sh --dmg` and `python3.13 -B package.py` in `LLMario2`. `bin/` and
  `linux/` hold the 2.3.0 engine files, matched against the manifest in the published portable ZIP.
  Only the Mac `bin/gateway` differs: `scrub_paths.py` replaced the builder's home folder path in its
  crash message strings with text of the same length and signed it again. Its machine code is identical.
  Both build scripts now refuse an engine that holds that path. Releases before 2.4.0 are unchanged.
- **Checked before the Mac files were replaced:** same app file list as 2.3.0, valid ad hoc signatures, no user name in any package, 89
  LLMario2 tests run with 5 skipped. The app from the ZIP on Qwen3.5 9B starts the cache, the one-hour
  window and gated drafting, and gives the same text as packaged 2.3.0. The DMG app and the portable
  package both register and answer on a 0.8B model.
- **Windows test:** `windows_e2e.py` now leaves a long chat, returns, and requires that most of it came
  from the cache. In a dry run on this Mac both engines reused 689 of 715 tokens, and the check failed
  with the cache forced off.
- **Windows result:** the packaged test passed on the GitHub runner. Both CPU engines reused 689 of 715
  tokens on returning to a chat. A physical Windows PC, Windows GPUs and the time saved are not tested.
- **After publishing:** all five public files match the local checksums, every 2.4.0 link answers, and
  llmario.com matches `website/index.html`. `scripts/ci-local.sh` passed on ebd87ba (six jobs).
- **Older releases cleaned:** the same `gateway` was in the Mac DMG, Mac ZIP and portable ZIP of Beta 1,
  2.1.0, 2.2.0 and 2.3.0. Those 12 files were removed from GitHub on 2026-12-21 (owner: "Check and
  remove"). Windows files and all of 2.4.0 are clean. Verified copies of all 22 older files are in
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/llmario2-before-path-removal`. The older release notes and
  checksum files still mention the removed files.

## LLMario2 chat speed (2026-12-21)

Branch `claude/openllm-loader-performance-38fe6f`, commit 83e6037 on top of cf24af0. `main` was
fast-forwarded to the commit with this line on 2026-12-21 (owner: "Merge and push"). It is in no
package yet: the published 2.3.0 Beta 1 was built before it.

- **Done:** `direct.interactive()` applies three settings to interactive Auto chat only.
  1. A bounded chat cache (`--cache-ram`), so returning to a chat does not reread it.
  2. A one-hour idle window instead of five minutes on Metal launches with room to spare.
  3. `ngram-simple` drafting behind the worker's `LLMARIO_ADAPTIVE_DECODE` gate, Native Metal only.
- **Proved by:** Qwen3.5 9B Q4_K_M on an M4 Max 64 GB, 2.2.0 worker, order new/old/old/new, same text
  in every arm: code edit 110.9 and 107.5 against 71.5 and 72.3 tokens/s, prose 71.0/70.5 against
  70.8/71.1, chat switch 0.103 s against 2.95 to 3.21 s (2,131-token chat). Memory about 1.3 GB against
  0.73 GB. A real 325 s idle on the 0.8B: 0.035 s with 2,144 tokens cached against 0.58 s with 0.
  Sixteen chats on a 3B model levelled off about 1 GB above the start. The 0.8B hybrid writes prose
  about 4% slower.
- **Tests:** from `LLMario2`, `python3.13 -B -m unittest discover` gives 85 run, 5 skipped, 0 failed.
  Five Studio tests need pyobjc (`requirements-mac-ui.txt`) on the path. The live tests in
  `test_engines` pass with `LLMARIO_TEST_QWEN` set. `scripts/ci-local.sh` passed on 83e6037 (493 Linux and
  514 macOS tests, 4 + 4 engine, 32 desktop UI, cargo-deny). It has no LLMario2 job, so those tests
  ran separately from a clean checkout: Mac as above, Linux 85 run with 1 error, `PIL` missing in
  the container, the same as on cf24af0.
- **Not tested:** Windows, Linux, Qwen4 35B (drafting is off for it), real memory pressure.
- **Was open, settled in 2.5.0** (see the top of this file for what was fixed and what was left):
  - `destroy()` keeps `prompt_cache` during idle sleep and `load_model()` then discards it. Up to
    about 1 GiB stays held after the one-hour sleep. Launches with the five-minute sleep get no cache
    for this reason.
  - `update_prompt_cache()` saves the outgoing chat before restoring the other, which can evict it.
    The launcher only enables the cache when two 4,096-token chats fit.
  - With drafting on, undrafted tokens skip the direct greedy sampler (`!can_speculate()`).
  - A fully accepted draft in the last 48 context tokens can cut verified tokens from the reply.
- **Was open, eased in 2.5.0 with Unload & check:** for up to an hour after the last message, the idle model still
  counts as used memory. On small Macs "My models" can show "No room" until Unload, and Combine photo
  tasks can ask for more memory. Both were already possible within five minutes.
- **Next, only if asked:** parallel read-ahead at load (2.1 s to 1.44 s measured), reading a document
  when it is attached, and `draft-mtp` for models with MTP layers.
