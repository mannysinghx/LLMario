# Progress

Where the work stands, so any session or person can pick it up. Engine milestones and their
measurements are in [engine/STATUS.md](engine/STATUS.md); side effects outside the working tree
are in [OPS_LOG.md](OPS_LOG.md). What to build next in the engine, and why in that order, is in
[engine/ROADMAP.md](engine/ROADMAP.md). The standalone `vortex-engine/` workspace keeps its own record in
[../vortex-engine/docs/PROGRESS.md](../vortex-engine/docs/PROGRESS.md); its "Start here"
section is the place to resume from. Its latest work is on branch `claude/vortex-stage8`
(2026-12-15), which holds every earlier vortex branch.

## LLMario2 2.4.0 Beta 1 packages (2026-12-21)

**Published as a prerelease on 2026-12-21 at 17:43 PST, and `main` and llmario.com updated at 17:44.**
Tag `llmario2-v2.4.0-beta.1` and `main` are at ebd87ba, which the Windows build used. The Mac and
portable packages were built from de03a5d, whose packaged files are the same. The commit with this
line is a local record. LLMario 0.2.6 is still the latest full release.

- **Files:** `LLMario2/dist/` in the worktree `openllm-loader-performance-38fe6f` (git-ignored). SHA-256:
  - DMG `58c386cf0fce7dce3ce85884fab914d070c560f8ceb55501cfd5479a6292d178`
  - Mac ZIP `6a0185365c5c417db3d72b04be90382d9ad7c00b9473b39e7fe35968adc5a711`
  - portable ZIP `b1423125f649ac5765d9be331db9ff8bce49083607ceae2488311e08ebf6bf74`
  - Windows ZIP `28c3aeee75954277ee25d4ceeae3aee592c954d88487eba99476e534b675fb36` (GitHub run 50946591659)
- **Built with:** `bash build-app.sh --dmg` and `python3.13 -B package.py` in `LLMario2`. `bin/` and
  `linux/` hold the 2.3.0 engine files, matched against the manifest in the published portable ZIP.
  Only the Mac `bin/gateway` differs: `scrub_paths.py` replaced the builder's home folder path in its
  crash message strings with text of the same length and signed it again. Its machine code is identical.
  Both build scripts now refuse an engine that holds that path. Releases before 2.4.0 are unchanged.
- **Checked:** same app file list as 2.3.0, valid ad hoc signatures, no user name in any package, 89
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
- **Open, needs a worker rebuild** (`tools/server`, then the Mac, Linux and Windows workers):
  - `destroy()` keeps `prompt_cache` during idle sleep and `load_model()` then discards it. Up to
    about 1 GiB stays held after the one-hour sleep. Launches with the five-minute sleep get no cache
    for this reason.
  - `update_prompt_cache()` saves the outgoing chat before restoring the other, which can evict it.
    The launcher only enables the cache when two 4,096-token chats fit.
  - With drafting on, undrafted tokens skip the direct greedy sampler (`!can_speculate()`).
  - A fully accepted draft in the last 48 context tokens can cut verified tokens from the reply.
- **Open, Studio (owner decides):** for up to an hour after the last message, the idle model still
  counts as used memory. On small Macs "My models" can show "No room" until Unload, and Combine photo
  tasks can ask for more memory. Both were already possible within five minutes.
- **Next, only if asked:** parallel read-ahead at load (2.1 s to 1.44 s measured), reading a document
  when it is attached, and `draft-mtp` for models with MTP layers.

## Where it stopped (2026-12-10)

- **Latest (2026-12-10, 16:00 PST): Beta 0.3.0-beta.5 is published** (owner: "update the Beta
  edition with the 0.2.6 changes", then "Yes, finish and publish"). GitHub pre-release
  `v0.3.0-beta.5` (tag at 2396145; 0.2.6 stays Latest) carries the macOS dmg, the Windows installer,
  the Windows command-line zip and their checksums.
  - The Beta is branch `beta-0.3.0-beta.5` on origin = `main` 5db945b plus one commit, 2396145: the
    Beta identity of `beta-0.3.0-beta.4` (dc709e6, 6236e7c) re-applied, version 0.3.0-beta.5, the
    key variable of `top` renamed to `LLMARIO_BETA_TOP_API_KEY` (`crates/cli/src/top.rs`, new since
    beta.4), and README.md and `scripts/install-macos.sh` naming this branch instead of the deleted
    `beta`. It is never merged into `main`. To make the next Beta: branch from `main`, cherry-pick
    2396145, set the version, regenerate `Cargo.lock` (`cargo update --workspace --offline`), and
    check what `main` added since for hard-coded production names.
  - Proved by: `scripts/ci-local.sh 2396145` PASS (493 Linux and 514 macOS tests, 4 + 4 engine
    end-to-end, 32 desktop UI tests, cargo-deny ok; the first run, on 80273cd, failed at
    `cargo fmt --check` on one over-long line and the commit was amended). The CLI reports
    `llmario-beta 0.3.0-beta.5` and takes its home from `LLMARIO_BETA_HOME`.
  - macOS: `scripts/release-macos.sh` built, signed, notarized and stapled the app (submission
    c0d82edc-82d9-4c38-8261-e8c3886f8357), then failed at the DMG's notarization with "No Keychain
    password item found for profile: llmario-notary" while the Mac's screen was locked. The same
    step, run by hand after the owner unlocked the Mac, was accepted (submission
    cd0fd134-6447-4e36-ac7d-102a3d674961). **A release build needs the Mac unlocked until both
    uploads are done.** Result: `LLMario-Beta-0.3.0-beta.5-macos-universal.dmg`, 11,311,530 bytes,
    SHA-256 899a7d9c8803f07291f3c402e3a5133d92224b057d847f68b17ff59388d318e4; Gatekeeper accepts the
    app and the DMG as "Notarized Developer ID"; the app inside the DMG has bundle id
    `dev.llmario.desktop.beta`, version 0.3.0-beta.5, archs x86_64 arm64; it started with a
    temporary `LLMARIO_BETA_HOME` and ran 20 seconds; `~/.llmario` and `~/.llmario-beta` untouched.
  - Windows: `windows.yml` run 48676000357 on 2396145 succeeded (all steps); installer 3,728,066
    bytes, SHA-256 7fa2cf9fc8827411f41e13e928c3a971cacf172b42c0171e4efd63e4a1254497; zip 4,052,326
    bytes, SHA-256 f4703f4289fe5c5d496d66bae8034f0b43c4b11b8849f85268b29ead0cfd3b93.
  - The three files fetched through the site's links return 200 and match those checksums (the
    large files answered 404 for the first seconds after publishing).
  - Files: `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/0.3.0-beta.5/` (downloads, checksums, logs,
    `notes-0.3.0-beta.5.md`). The build image is detached.
  - Site: the commit before this record points the Beta block of `website/index.html` at
    v0.3.0-beta.5; it goes to `main` with this record as one fast-forward push once
    `scripts/ci-local.sh` passes on the head. `git ls-remote origin refs/heads/main` equal to the
    head of local branch `site-beta5` means that push happened.
  - Not checked: the Beta app on screen with a real engine; Windows beyond the workflow's smoke
    tests. Open, owner decides: branch `beta-0.3.0-beta.4` on origin is kept (tag v0.3.0-beta.4
    points at the same commit, so it can be deleted without losing anything); failed questions stay
    in what a chat sends (`requestFor`, `apps/desktop/ui/app.js`).
- **Earlier (2026-12-10, 13:14 PST): release v0.2.6 is published** (owner: "Yes, push and build", then
  "Yes, publish"): branch `desktop-monitor-speed` pushed at 4c22bd1 (local CI PASS on it), Windows
  run 48648015586 succeeded on it, and tag `v0.2.6` at 4c22bd1 is marked Latest with the macOS dmg,
  the Windows installer, the Windows command-line zip and their checksums; the download links answer
  and the files match their checksums. `main` was fast-forwarded to 824ed24 at 13:18 PST after
  `scripts/ci-local.sh` passed on it, and llmario.com redeployed and shows 0.2.6 (checked 13:18).
  The commit that carries this line is a record on top of 824ed24 on branch `desktop-monitor-speed`
  and is local only. Nothing is in flight. Open, owner decides: the Beta edition (0.3.0-beta.4) has
  none of the 0.2.4–0.2.6 changes, the security fix included; failed questions stay in what a chat
  sends (`requestFor`, `apps/desktop/ui/app.js`). The remote branches `desktop-monitor-speed`,
  `desktop-chat-context-fit`, `qwen4-catalog-0.2.4` and `qwen4-thinking-planner` were deleted from
  origin at 13:28 PST (owner: "delete the old remote branches"; all were contained in `main`), so
  the local branch `desktop-monitor-speed` has no remote. Its record commits on top of 824ed24
  (ops log and progress document only, this one included) go to `main` as one fast-forward push
  (owner: "Yes, push") once `scripts/ci-local.sh` passes on the head; `git ls-remote origin
  refs/heads/main` equal to the local head means that push happened. No site files change, so
  llmario.com does not need a new deploy.
  How it was prepared:
- **Release 0.2.6 was prepared (2026-12-10, 13:05 PST)**
  (owner: "Yes, prepare 0.2.6", then "Yes, push and build"). Branch `desktop-monitor-speed`: bf8f845
  (the Monitor change below), ed0ded5 and afe6626 (records), d9db9c2 (Version 0.2.6: `Cargo.toml`,
  `tauri.conf.json`, `Cargo.lock`, 28 version lines only), 305189a (`website/index.html` and
  `README.md`: the eight download links and the banner point at v0.2.6), then this record.
  **305189a's page changes must not reach `main` before release v0.2.6 is published.**
  - Proved by: `scripts/ci-local.sh` PASS on ed0ded5 and on 305189a (493 Linux and 514 macOS tests,
    4 + 4 engine end-to-end, 32 desktop UI tests, cargo-deny ok; records in `.git/ci-local/`).
  - macOS download built from 305189a with `scripts/release-macos.sh` (exit 0): universal (x86_64
    arm64), signed, both notarization submissions "Accepted", stapled, Gatekeeper "accepted,
    source=Notarized Developer ID" for the app and the DMG, Info.plist 0.2.6. Files in
    `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/0.2.6/`: `LLMario-0.2.6-macos-universal.dmg`
    (11,307,274 bytes, SHA-256 f3dbd04c588f32839002dde6e27232a53cd80776a9298ca069352039d3eb08da) with
    its `.sha256` (verifies), `release-macos.log`, and the draft notes `notes-0.2.6.md`. The app
    started with a temporary `LLMARIO_HOME` and ran 20 seconds until stopped; `~/.llmario` untouched.
  - Not checked: the Monitor on screen in the built app with a real engine; Windows.
  - Next: `scripts/ci-local.sh` on the branch head, push the branch, `gh workflow run windows.yml
    --ref desktop-monitor-speed` (both covered by "Yes, push and build"); then, at the owner's word,
    `gh release create v0.2.6` with the three files, checksums and `notes-0.2.6.md`, and fast-forward
    `main`. The build image is detached.
- **Earlier (2026-12-10, 12:55 PST): the desktop Monitor shows more about speed** (owner: "Yes,
  implement"). Branch `desktop-monitor-speed`, **local only, not pushed, not released**, on top of
  7c1fb41 (`main` 41f8780 plus one records commit): commit bf8f845, then this record. Asked for after
  0.2.5: the Monitor showed "0.0 tok/s, idle" because the newest request had been refused, and the
  first-token time, the live progress and the totals that the gateway reports
  (`crates/api/src/monitor.rs`) were not shown. Change (UI only, no Rust:
  `apps/desktop/ui/monitor-view.js`, `monitor-panel.js`, `styles.css`): the Speed tile keeps the last
  reply's speed when idle and takes it from the newest request that produced a reply (cache reuse
  too); a live row per request in flight (phase, tokens out, prompt estimate, first token, elapsed);
  a "First" column in Recent requests; "Totals since start".
  - Proved by: `node --test apps/desktop/ui/context-fit.test.mjs apps/desktop/ui/markdown.test.mjs
    apps/desktop/ui/memory-state.test.mjs apps/desktop/ui/monitor-view.test.mjs` (32 pass, 3 new and
    1 changed expectation); in a browser with the preview harness (`apps/desktop/preview`, sample
    data): generating and idle states, a refused request newest in the list, the table at a narrow
    width, no console errors; `scripts/ci-local.sh` on the branch head (result in OPS_LOG).
  - Not checked: the built desktop app with a real engine (no build was made).
- **Earlier (2026-12-10, 11:43 PST): release v0.2.5 is published** (owner: "Yes, push and build", then
  "Yes, publish"): branch `desktop-chat-context-fit` pushed at 271589e (local CI PASS on it), Windows
  run 48630029992 succeeded on it, and tag `v0.2.5` at 271589e is marked Latest with the macOS dmg,
  the Windows installer, the Windows command-line zip and their checksums; the download links answer
  and the files match their checksums. `main` was fast-forwarded to 41f8780 at 11:47 PST after
  `scripts/ci-local.sh` passed on it, and llmario.com redeployed and shows 0.2.5 (checked 11:48).
  The commit that carries this line is a record on top of 41f8780 on branch
  `desktop-chat-context-fit` and is local only. Nothing is in flight. Open, owner decides: the Beta
  edition (0.3.0-beta.4) has neither this fix nor the 0.2.4 security fix; failed questions stay in
  what a chat sends (`requestFor`, `apps/desktop/ui/app.js`); the remote branches
  `desktop-chat-context-fit`, `qwen4-catalog-0.2.4` and `qwen4-thinking-planner` can be deleted.
  How it was prepared:
- **Release 0.2.5 was prepared locally (2026-12-10, 11:30 PST)** (owner: "Yes,
  prepare 0.2.5"). Branch `desktop-chat-context-fit`, local only: 522f3af (the fix below), f6e8cc7
  (records), 3d9de75 (Version 0.2.5: `Cargo.toml`, `tauri.conf.json`, `Cargo.lock`, 28 version lines
  only), 63658d3 (`website/index.html` and `README.md`: the eight download links and the banner
  point at v0.2.5), then this record. **63658d3's page changes must not reach `main` before release
  v0.2.5 is published** (`main` redeploys llmario.com and the links are versioned).
  - Proved by: `scripts/ci-local.sh` PASS on f6e8cc7 and on 63658d3 (493 Linux and 514 macOS tests,
    4 + 4 engine end-to-end, 29 desktop UI tests, cargo-deny ok; records in `.git/ci-local/`, logs
    `/Volumes/ARGUS5/AIPROJECTS/LLMario-bench/qwen4-35b-a3b-b13132/ci-local-{f6e8cc7,63658d3}.log`).
  - macOS download built from 63658d3 with `scripts/release-macos.sh` (exit 0): universal (x86_64
    arm64), signed, both notarization submissions "Accepted", stapled, Gatekeeper "accepted,
    source=Notarized Developer ID" for the app and the DMG, Info.plist 0.2.5. Files in
    `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/0.2.5/`: `LLMario-0.2.5-macos-universal.dmg`
    (11,298,206 bytes, SHA-256 715d8b1fae333f3020fe53799426c22261d06bc52f8b315daa182b28b1c68006) with
    its `.sha256` (verifies), `release-macos.log`, and the draft notes `notes-0.2.5.md`. The app
    started with a temporary `LLMARIO_HOME` and ran for five minutes until stopped; `~/.llmario`
    was not touched.
  - Not checked: the new wording and the trimming on screen in the built app (the access request
    to look at its window got no answer; the interface files are compressed inside the binary, so
    only their names could be found in it), a real engine behind the built app, Windows.
  - Next, each at the owner's word: push the branch and start `windows.yml` on it; download and
    check the Windows files; `gh release create v0.2.5` on the pushed commit with the three files
    and checksums and `notes-0.2.5.md`; then fast-forward `main`. Run `scripts/ci-local.sh` on the
    exact commit before each push. The build image is detached.
- **Earlier (2026-12-10, 11:15 PST): desktop chat no longer fails once it outgrows the context**
  (owner: "Yes, implement"). Branch `desktop-chat-context-fit`, **local only, not pushed**, on top of
  0377add: commit 522f3af. Reported from the 0.2.4 app: with the Throughput profile (4,096 tokens per
  request) a chat of about 5,300 estimated tokens refused every later message with "prompt is roughly
  5325 tokens but each request may use 4096 tokens … restart with a larger --context". Cause: the
  window sent the whole chat each time (`historyFor` in `apps/desktop/ui/app.js`) and the gateway
  refuses a prompt at or over the per-request context (`check_limits`, `crates/api/src/validate.rs`);
  both date from September, so 0.2.4 did not introduce it. Change (UI only, no Rust):
  `apps/desktop/ui/context-fit.js` leaves the oldest messages out of what is sent and keeps room for
  the reply; the reply shows "N earlier messages left out to fit"; the overflow error is worded for
  the app; the Throughput card and the Context length hint say what happens.
  - Proved by: `node --test apps/desktop/ui/context-fit.test.mjs apps/desktop/ui/markdown.test.mjs
    apps/desktop/ui/memory-state.test.mjs apps/desktop/ui/monitor-view.test.mjs` (29 pass, 13 of
    them new); the owner's saved chat read read-only from the app's store and run through
    `fitRequest`: 5,328 estimated tokens become 1,985 at a 4,096 context (18 messages left out) and
    are sent whole at 8,192; in a browser with the preview harness (`apps/desktop/preview`, Throughput):
    a short message in a 21 KB chat got a reply with the note, an over-long message got the new error,
    and the next message still carried the earlier turns.
  - Not checked: the built desktop app itself (no build was made), and a real gateway and engine.
    The estimate is bytes / 4; text that tokenizes denser (code, CJK) can still be refused by the
    engine, and then shows the new error.
  - Open, owner decides: (1) questions whose reply failed stay in what is sent, so the model can see
    several unanswered questions in a row (`requestFor`, `apps/desktop/ui/app.js`); (2) the Context
    length menu stops at 32,768 while some models support far more (`apps/desktop/ui/index.html`);
    (3) the Beta edition does not have this fix.
- **Earlier (2026-12-10, 09:20 PST): release v0.2.4 is published** (owner: "Yes, publish"): tag `v0.2.4`
  at edd8fb8, marked Latest, with the macOS dmg, the Windows installer, the Windows command-line zip
  and their checksums; the download links answer and the files match their checksums. `main` was
  fast-forwarded to d8dc406 at 09:24 PST after `scripts/ci-local.sh` passed on it, and llmario.com
  redeployed and shows 0.2.4 (checked 09:25). The commit that carries this line is a record on top
  of d8dc406 on branch `qwen4-catalog-0.2.4` and is local only. How it was prepared:
- **Release 0.2.4 was prepared on branch `qwen4-catalog-0.2.4`
  (on origin at edd8fb8), at the owner's word ("Now add the catalog entry for Qwen4 and fix the home
  page wordings and compile all new executable/downloadable files").** The branch is `main` (bd907bf)
  plus a492b5a (ops log), and:
  - d4b1b65: Qwen4 35B-A3B in the catalog (`qwen4-35b-a3b-gguf-q4kxl`, unsloth UD-Q4_K_XL, two files,
    revision 3260a77d), generated by `scripts/catalog/build.py --add-family qwen4-35b-a3b` from
    `scripts/catalog/sources.toml`; and a new optional catalog field `min_llamacpp_build`, enforced in
    the library view (`crates/runtime/src/library.rs`, `supported`), `model pull` (a family pull
    refuses, an exact id warns), model selection (`crates/supervisor/src/planner.rs`) and the desktop
    badge. Why: llama.cpp build 11146 knows the architecture name `qwen4exp` but cannot load Qwen4
    ("unknown pre-tokenizer type: 'qwen4'"), so without it LLMario recommended and pulled 36 GB that
    could not load (seen in a temporary home). The minimum is 12977 = llama.cpp 1.1.1, what Homebrew
    ships on 2026-12-10: built from source beside build 13132 and run through LLMario, it gave the
    same answers as build 13132 on three prompts (thinking on and off), 88–93 tok/s.
    A pulled GGUF now keeps the catalog's quantization name (Q4_K_XL, not the header's Q4_K_M).
  - f6dff08: the RUSTSEC-2026-0650 regression test, cherry-picked from 70a92b7.
  - 2109c53: `website/index.html` and `README.md` for 0.2.4 (banner and download links, 38 families,
    84 downloads, Qwen4 in the models table, thinking control, the "needs a newer engine" answer).
    **This must not reach `main` before release v0.2.4 is published:** `main` redeploys llmario.com
    and the links are versioned.
  - ada51d1: Version 0.2.4 (`Cargo.toml`, `tauri.conf.json`, `Cargo.lock`; the lock file equals the
    one prepared earlier in 0afaeba).
  - Proved by: `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test
    --workspace` (67 suites, 513 tests) in the working tree; live in three temporary homes under
    `/Volumes/ARGUS5/AIPROJECTS/LLMario-bench/qwen4-35b-a3b-b13132/` with the release binary:
    `llmario-home-brew` (Homebrew llama.cpp build 11146: catalog says "needs newer llamacpp (build
    12977 or newer)", family pull refused, exact-id pull warns, run refused with both build numbers),
    `llmario-home-b12977` and `llmario-home-catalog` (builds 12977 and 13132: recommended, pulled from
    the local Hugging Face cache with checksums and no download, `model fit` 27.10 GiB, chat ~90–100
    tok/s). The home page was opened in a browser. Local CI and the builds: see OPS_LOG.
  - Local CI: `scripts/ci-local.sh ada51d1` PASS (493 Linux and 514 macOS tests, 4 + 4 engine
    end-to-end, 16 desktop, cargo-deny ok). The same on edd8fb8, the commit proposed for pushing; the
    commit that carries this line is documentation on top of it.
  - **Built: the macOS download**, `dist/LLMario-0.2.4-macos-universal.dmg` (signed, notarized,
    stapled, Gatekeeper accepts it; SHA-256 e5d2079d…79f6), also in
    `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/0.2.4/`. Built from b08f489, which differs from
    ada51d1 in documentation only. **Built: the Windows downloads** (owner: "Yes, push and build"):
    the branch was pushed to origin at edd8fb8 (09:02 PST) and `windows.yml` run 48600229673 passed
    on it; `LLMario-0.2.4-windows-x64-setup.exe` and `llmario-0.2.4-windows-x64.zip` with their
    `.sha256` files are in `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/0.2.4/windows/` (not
    code-signed). **Nothing is published**: no tag, no GitHub release; `main` is still bd907bf and
    the site still offers 0.2.3. The commits after edd8fb8 on this branch are records only and are
    not pushed.
  - Not checked: Windows and Linux live, the desktop app's badge on screen (code and tooltip only),
    whether `winget` offers llama.cpp build 12977 or newer, other Qwen4 quantizations and the MLX
    build (not listed for that reason).
  - The old local branch `release-0.2.4` (based on 0c241d8) is superseded by this branch and was left
    alone. Release notes for 0.2.4 are in `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/0.2.4/`.
  - Next, only at the owner's word: nothing is pending for 0.2.4. Open from before: the Beta edition
    (0.3.0-beta.4 is older than 0.2.4 and has the serde_json bug), tool calling and JSON mode on
    llama.cpp, raising `TESTED_BUILD`, `reasoning_effort: "medium"` for Qwen4.
  - To resume: attach the build image (`diskutil image attach --nobrowse
    /Volumes/ARGUS5/AIPROJECTS/LLMarioBuild.sparsebundle`), `export
    CARGO_TARGET_DIR=/Volumes/LLMarioBuild/llmario-eval-architecture-0a102f/target`, `cargo test
    --workspace`, `scripts/ci-local.sh <commit>`, `scripts/release-macos.sh` (the worktree's `target`
    must link to that folder). The model files are in
    `/Volumes/ARGUS5/AIPROJECTS/LLMario-models/qwen4-35b-a3b-gguf-ud-q4_k_xl/`; the engines in
    `/Volumes/ARGUS5/AIPROJECTS/llama.cpp-b13132` and `/Volumes/ARGUS5/AIPROJECTS/llama.cpp-v1.1.1`.
- **Earlier (2026-12-10): thinking control and planner fixes are on `main`.** They were implemented on
  branch `qwen4-thinking-planner` (owner: "Yes, implement"; implementation commit 96bedba), pushed to
  origin at 87b7daf at 06:57 PST ("Yes, push"), and merged into `main` by fast-forward at the owner's
  word ("Yes, merge it into main") after `scripts/ci-local.sh` passed on the commit that carries this
  line. The push record is in OPS_LOG; if `main` does not contain this line, the merge did not happen.
  `main` is now 0c241d8 plus the six documentation and benchmark commits made since (7a99eee, 4aef1cb,
  4bb8455, 64f913e, 48e9b8d, 34826b2), 96bedba, and documentation commits. It does not contain the 0.2.4
  release commits (branch `release-0.2.4`, local only, below): the workspace version on `main` is still
  0.2.3, and `release-0.2.4` now needs rebasing onto `main` before it is built. This worktree
  (`.claude/worktrees/llmario-eval-architecture-0a102f`) is on branch `qwen4-thinking-planner`.
  - Gateway (`crates/api/src/validate.rs`, `chat.rs`): `reasoning_effort`, `enable_thinking` and
    `chat_template_kwargs` are checked and forwarded to every backend instead of being dropped
    (`parse_thinking`, `upstream_body_for`). Every other unknown field is still dropped.
    `llmario run --reasoning-effort <level>` sends the field. Documented in `docs/API.md`.
  - Planner: `llmario model add` / `model refresh` read the tensor index of every shard of a split
    GGUF (`inspect.rs` `shard_tensor_sizes`), so bytes per token and expert sizes are known for split
    files; a new shape field `on_demand_bytes` holds a `per_layer_token_embd` table over 4 GiB, which
    llama.cpp reads from the file when needed; `memory::estimate` leaves it out of the weights for
    llama.cpp only (`resident_weight_bytes`). The hardware report has a new field `memory_pressure`
    (macOS); with it "normal", only the milder "may compress or swap" warning is given, and the
    strong warning now states a risk.
  - Proved by: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
    `cargo test --workspace` (all passed in the working tree), a live run with Qwen4-35B-A3B in the
    temporary home (results in the benchmark SUMMARY, section "After the fixes"), and
    `scripts/ci-local.sh 96bedba` (PASS: 490 Linux and 511 macOS tests, 4 + 4 engine end-to-end,
    16 desktop, cargo-deny ok). Not checked live: the MLX and native backends (unit tests only), the
    desktop app, Linux and Windows.
  - A model registered before this change keeps its old shape until `llmario model refresh` is run
    (nothing is migrated by itself; the old plan is what it was before).
  - Open, each the owner's decision: `reasoning_effort: "medium"` is refused with HTTP 400 by
    llama.cpp for Qwen4 (its template has low, high, xhigh); the speed formula does not model MTP
    drafting; `model fit` names a largest context it then refuses (overhead grows with context); the
    "available" memory figure on macOS is pessimistic. Details in the SUMMARY.
  - Next, only at the owner's word: the items
    not done here (tool calling / JSON mode on llama.cpp; the catalog entry is done, above;
    benchmark suites on build 13132 before raising `TESTED_BUILD`, per-model sampling defaults).
  - To repeat the live check: attach the build image, build as below, `LLMARIO_HOME=<temporary home>
    llmario model refresh qwen4-35b-a3b-q4`, `llmario model fit qwen4-35b-a3b-q4`, `llmario serve
    --port <free port>`, then `benchmarks/results/2026-12-10-apple-m4-max-64gb-qwen4-llamacpp-direct/thinking_control.py
    <base url> qwen4-35b-a3b-q4`. The temporary home's `registry.toml` was refreshed in this run; the
    record as it was before is beside it as `registry.before-refresh.toml`.
- `main` is ahead of fa504c5 by the commits of branch `claude/llmario-eval-architecture-0a102f`
  (worktree `.claude/worktrees/llmario-eval-architecture-0a102f`), pushed and fast-forwarded on
  2026-12-09 at the owner's word after `scripts/ci-local.sh` passed on the head:
  - 572ebca adds [engine/ROADMAP.md](engine/ROADMAP.md).
  - 42e637e and 1c36c3e change `Cargo.lock` only: serde_json 1.0.151 → 1.0.157 (RUSTSEC-2026-0649,
    -0650, -0659), and serde, serde_core, serde_derive 1.0.229 → 1.0.230 and pin-project-lite
    0.2.17 → 0.2.19 (the old versions were yanked). Both failed the `licenses` job before.
  - The rest is this document and the ops log.
  No source code changed, no benchmark was run, and the site did not redeploy. Releases 0.2.3 and
  earlier were built with the old lock file. The owner may delete the branch and its worktree.
- Everything else is as it was on 2026-11-23, below.

- After the push (2026-12-09, later the same day): the serde_json exposure of 0.2.3 was checked at the
  owner's request; result in the open-findings table below. That edit to this file is committed on the
  branch only and is **not pushed** (documentation only; a push needs `scripts/ci-local.sh` on the new
  head and the owner's word). The check used scratch copies outside the repo; nothing here changed.

- **Release 0.2.4 is prepared locally and not pushed** (2026-12-09, at the owner's word "Yes, prepare
  0.2.4"). Branch `release-0.2.4` (in this worktree) = `main` (0c241d8) plus: ffea6ba (the finding below),
  70a92b7 (regression test `nested_raw_value_body_is_refused_not_fatal` in `crates/cli/tests/e2e.rs`:
  aborts with the v0.2.3 lock file, passes with the current one), 0afaeba "Version 0.2.4" (`Cargo.toml`,
  `tauri.conf.json`, 28 workspace entries in `Cargo.lock`), and this documentation commit.
  `scripts/ci-local.sh` passed on 0afaeba: 505 macOS and 484 Linux tests, 4 + 4 engine end-to-end,
  16 desktop, cargo-deny ok. Draft notes: `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/0.2.4/notes-0.2.4.md`.
  Still to do, each only at the owner's word: push `release-0.2.4` and start `windows.yml` on it by hand;
  build the signed, notarized dmg with `scripts/release-macos.sh` (this worktree has no `target` link:
  mount `/Volumes/LLMarioBuild` and link it first); then publish as for 0.2.3 (GitHub release with tag at
  0afaeba, download links in `README.md` and `website/index.html`, ops-log entry, fast-forward `main`,
  which redeploys the site). The Beta has the same bug and no fixed build is prepared for it.
- A plan to run Qwen4-35B-A3B through LLMario on this Mac was given to the owner in chat on 2026-12-09
  (llama.cpp route first: a newer llama.cpp beside build 11146, a catalog entry, the n-gram table read
  from disk, planner and gateway changes). First step done 2026-12-09 22:25 PST at the owner's word:
  llama.cpp build 13132 built at `/Volumes/ARGUS5/AIPROJECTS/llama.cpp-b13132` and set as
  `backends.llamacpp.server_path` in `~/.llmario/config.toml` (see OPS_LOG for undo).
  Second step, 22:40 PST: UD-Q4_K_XL downloaded and checksum-verified into
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-models/qwen4-35b-a3b-gguf-ud-q4_k_xl/` (not in the real registry).
  Third step, 2026-12-10 05:25–05:40 PST: **measured on llama.cpp build 13132 directly** (not through
  LLMario), with Docker Desktop quit for the runs at the owner's word and started again after (its
  container `threatclaw-decoy` is back up; see OPS_LOG). Results and method:
  `benchmarks/results/2026-12-10-apple-m4-max-64gb-qwen4-llamacpp-direct/SUMMARY.md`; raw logs in
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-bench/qwen4-35b-a3b-b13132/`. In short:
  - It runs: 70–75 tok/s generation on a quiet machine (67–70 after a 31,013-token prompt), 88–96 tok/s
    with MTP drafting at 2 tokens (one run), prompts read at 910–1,160 tok/s, load in 6–10 s.
  - Memory about 24 GiB (`footprint`, `--load-mode none`), RSS 28–30 GiB after a 31,013-token prompt.
    No swap growth.
  - **The n-gram table stays on disk** with `--load-mode none` and with mapped loading alike, at the
    same speed. So the adapter change proposed earlier (special loading flags for such models) is
    **not needed**. (LLMario passes no `--load-mode` for this model; see the fourth step.)
  - 10 of 33 readings were slow (19–65 tok/s) with either flag set; cause not identified (other
    programs were busy during one of them). Open question, not a finding.
  - `--cache-reuse 256` is refused for this model ("not supported by this context", a warning).
  Fourth step, 06:07–06:17 PST, at the owner's word ("Yes, run it"): **run through LLMario itself**, CLI
  0.2.4 built from this branch, temporary home
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-bench/qwen4-35b-a3b-b13132/llmario-home` (the owner's `~/.llmario`
  untouched). **It works as LLMario is today**: `model add`, `doctor`, `fit`, `serve`, `run`, streaming,
  a second turn, MTP drafting on by itself (1 token); 90 tok/s on short prompts, 78 after 31,005 tokens,
  62 after 103,217 tokens at `--context 131072` (that prompt is read in 183 s); engine resident memory
  about 21 GiB at the default context and about 31 GiB at 103,473 tokens. Gaps, with evidence, in the
  same SUMMARY ("Gaps found"); they are the open findings for this model:
  1. Thinking cannot be switched off or tuned: the gateway drops `chat_template_kwargs` and
     `reasoning_effort` silently (`crates/api/src/validate.rs:278`). Highest impact: short replies are
     eaten by reasoning.
  2. Tool calling and JSON mode are refused on llama.cpp (`unsupported_feature`); LLMario's own engine,
     the only place they exist, has no Qwen4 support.
  3. Planner: memory 38.72/41.30 GiB against about 21/31 GiB, speed "~13 tok/s" against 62–100, a false
     "would be read from storage again for every token" warning, and 1,048,576 context refused.
  4. Smaller: `--cache-reuse 256` has no effect on this model; MTP default of 1 draft token (2 measured
     faster once); quantization shown as `Q4_K_M` for a UD-Q4_K_XL file; no `--mmproj` (no images).
  Not measured: context above 131,072, images, other quantizations, several requests at once, the
  desktop app, answer quality.
  Read from the file's header by `llmario model add` in a temporary home (no load): architecture
  `qwen4exp`, 41 layers of which 1 MTP, 10 attention layers with 2 KV heads × 256, fixed state 63 MiB
  (the engine log shows 63.1 MiB per context checkpoint), context 1,048,576. `llmario model fit` on it
  shows two planner errors, now confirmed by the measurement: weights 33.75 GiB against about 24 GiB
  measured (it counts the 10.7 GiB table as memory, `crates/model_registry/src/manifest.rs:154`), and a
  predicted 13 tok/s against 70–75 measured (it assumes all 33.8 GiB are read per token;
  `bytes_per_token` and `expert_bytes` are not filled in for this file). KV cache as planned: 20 KiB
  per token (2.56 GiB at 131,072; 20 GiB at 1M); not checked against a measurement.
  The adapter turns MTP drafting on by itself when `speculative` is `auto` and the header has MTP
  layers (`crates/core/src/config.rs:238`, `crates/adapter_llamacpp/src/lib.rs:226`); seen working in the
  fourth step.
  Next, each only at the owner's word (nothing below is started): (1) thinking control through the
  gateway for llama.cpp models (pass `chat_template_kwargs` / map `reasoning_effort`), with per-model
  sampling defaults; (2) planner: leave the table's bytes out of planned memory, fill
  `bytes_per_token`/`expert_bytes`, drop the false warning; (3) catalog entry pinned to revision 3260a77
  or later with a minimum llama.cpp build; (4) tool calling and JSON mode for llama.cpp models (pass
  `tools`/`response_format` to llama-server) or Qwen4 in LLMario's own engine: a design decision for the
  owner; (5) the benchmark suites on build 13132 before raising `TESTED_BUILD`.
  To repeat the LLMario run: attach the build image, `CARGO_TARGET_DIR=/Volumes/LLMarioBuild/llmario-eval-architecture-0a102f/target
  cargo build --release --locked -p llmario`, set `LLMARIO_HOME` to the temporary home above, then
  `llmario serve --port <free port> [--context 131072]`; the request scripts (`gateway_tests.py <base url> <model id>` and
  `gateway_prompts.py <base url> <model id> <corpus> think|<sizes>`) are in the results folder.
  To repeat the measurement: quit what holds memory, then
  `LLAMA_SERVER=/Volumes/ARGUS5/AIPROJECTS/llama.cpp-b13132/build/bin/llama-server
  MODEL=<the 00001-of-00002 file> CORPUS=<corpus> scripts/bench/llama_server_direct.py <label> 40960
  500,4000,32000 -- <flags>`; the corpus and flag sets are listed in the SUMMARY.

### Before that (2026-11-23, 21:27 PST)

- **LLMario 0.2.3 is published** (GitHub release v0.2.3, Latest: macOS dmg signed and notarized,
  Windows setup exe and CLI zip, checksums) and `main` holds the version bump and the README/site
  links to it; the site redeploys from that push. Release files are copied to
  `/Volumes/ARGUS5/AIPROJECTS/LLMario-releases/0.2.3` (with `notes-0.2.3.md`).
- 0.2.3 adds the runtime monitor: desktop Monitor panel (⌘⇧M), `llmario top`, `GET /llmario/monitor`,
  and the `url`/`cookie` advisory updates.
- Branch `release-0.2.3` (origin at 2bfb759, the tagged commit) is merged into `main`; the owner may
  delete it. The Beta edition (0.3.0-beta.4) does not have the monitor yet.

## Done and verified

| Piece | Proof | Result |
|---|---|---|
| Benchmark driver `scripts/engine/bench_cpu.py`, `bench_pressure.py` | ran on five models | reports under `benchmarks/results/2026-11-16-apple-m4-max-64gb-cpu-shared/` |
| Memory-pressure relief in the engine (`crates/engine/server/src/pressure.rs`, `engine.rs` `relieve` / `shed_idle`) | `LLMARIO_TEST_GGUF=<gguf> cargo test --release -p llmario-engine --test serve_e2e -- --test-threads 1` | 4 of 4 pass on Qwen3-1.7B and Qwen3.5-0.8B; 476 → 127 MiB measured |
| Read-ahead at load, dense models with room in memory (`crates/engine/model/src/stream.rs` `readahead`) | `bench_cpu.py --modes serve`, old and new interleaved | cold load −28 % to −35 % on three models, MoE unchanged |
| Paging detection and availability note (`engine.rs` `account_paging`, `crates/engine/plan` `availability_note`) | `cargo test -p llmario-engine-plan` | 5 pass |
| Headroom taken once; supervisor estimate for the native engine (`crates/supervisor/src/memory.rs`, `crates/adapter_native`) | `cargo test -p llmario-supervisor`; `llmario-engine plan <9B gguf> --memory-limit 6442450944 --memory-headroom 0` | 34 pass; fits (was refused) |
| Engine default threads = performance cores (`default_threads`) | three interleaved `raw-run` rounds | decode 93–100 vs 77–86 tok/s; prompts 246–249 vs 269–273 |
| Security fixes (docs/THREAT_MODEL.md T17–T22) | unit tests in `crates/engine/server` (`guard_tests`), `crates/engine/formats`, `crates/api`, `crates/model_registry`; e2e `browser_requests_are_refused` | pass |
| Local CI, six jobs (Linux and macOS tests, both engine e2e legs, desktop, licenses) | `scripts/ci-local.sh` | PASS on 259ba98 and on the head |
| Whole workspace | `cargo fmt --all --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` | clean; 479 passed, 0 failed |
| Greedy parity with llama.cpp unchanged | `LLMARIO_GOLDEN_DEVICES=cpu LLMARIO_TEST_GGUF=<Qwen3-1.7B> cargo test --release -p llmario-engine --test llama_cpp_golden` | pass (one model; the kernels were not touched) |
| Runtime monitor endpoint, live request phases (incl. `running` for non-streaming), recent ring, fast-poll reuse, busy-sampler fallback (`crates/api/src/monitor.rs`) | `cargo test -p llmario-api` | 20 pass |
| Monitor end to end with a real engine process (mock) | `cargo test -p llmario --test e2e runtime_monitor` | pass |
| Live sampler: CPU from CPU-time deltas, stale-pause reset, lingering pids, GPU tool deadline (`crates/hardware/src/live.rs`) | `cargo test -p llmario-hardware` (sleep-to-zero test ran 3× in a row) | 12 pass |
| `llmario top` views, keys, paging, signals, key scope | `cargo test -p llmario --bin llmario top` | 6 pass |
| Desktop Monitor view logic | `node --test apps/desktop/ui/monitor-view.test.mjs` | 6 pass |
| Multi-agent review of the feature (6 reviewers, 2 skeptics per finding, 44 agents) | Workflow `review-runtime-monitor` | 19 findings: 15 upheld, 3 split, 1 refuted; all 18 fixed in the second commit (none high) |
| Desktop panel at 900 px (floats over the chat) and 1180 px (third column) | browser preview, simulated bridge | no overflow; tooltip shows the platform's shortcut |
| `llmario top` live, Qwen3-1.7B on llama.cpp | `llmario serve --port 11597 --preload qwen3-1.7b-gguf-q4km`, then `llmario top --url http://127.0.0.1:11597` | reading → generating seen, 227 tok/s live, cache reuse and decode tok/s from llama.cpp |
| Whole workspace after the review fixes | `cargo fmt --all --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, `cargo clippy -p llmario-desktop -- -D warnings` | clean; 503 passed, 0 failed |

## In flight / interrupted

Nothing half-done in the tree.

## Open findings and decisions

| Item | Where | Severity | Who decides |
|---|---|---|---|
| The gateway sizes requests by characters / 4: for a code-heavy chat it estimated 2,581 prompt tokens where the engine counted 4,213, so it capped the reply at 1,515 tokens (4,096 − 2,581) and MLX ran past the planned 4K window. Replies can stop early, and memory use can exceed the plan | `crates/api/src/validate.rs:307` `check_limits` (estimate at line 300) | Medium | owner (fix: count with the model's tokenizer, or leave headroom) |
| The released builds (0.2.3 and the Beta 0.3.0-beta.4) contain serde_json 1.0.151, and one of its three advisories is reachable: **RUSTSEC-2026-0650 crashes the gateway.** Checked 2026-12-09 on a build of the v0.2.3 tag with its own lock file: a `POST /v1/chat/completions` with `Content-Type: application/json` whose message `content` is the advisory's nested `$serde_json::private::RawValue` payload (80 layers, 85 KB; 40 layers still parse) overflows a tokio worker stack and aborts the whole process (SIGABRT), which is `llmario serve` or the desktop app, since both run the gateway in-process. Who can send it: any program on the same machine in the default setup (loopback, no API key); with remote access on, only a holder of the API key (without it the guard answers 401 before the body is parsed). A web page cannot: `text/plain` is refused with 400 before parsing, the preflight gets 405 with no CORS header, and a non-loopback `Host` is refused. It is a crash only, not memory corruption (Rust's guard page). The same build with serde_json 1.0.157 (`main`) answers 400 and keeps running. The Beta was not run: it has the same lock entry, the same extractor at `crates/api/src/chat.rs:29` and the same guard, so the same result is expected. Not reachable: -0649 (no `RawValue` in this code) and -0659 (no `bool`-keyed map in this code; dependencies not audited). Not tested: the shipped signed binaries themselves, Windows, whether engine child processes are left behind after the abort, and the other places that parse JSON into `Value` (model-file headers and `config.json` in `crates/model_registry/src/inspect.rs` and `crates/engine/formats/src/safetensors.rs`, model tool-call output in `crates/engine/chat/src/parser/`, search results in `crates/engine/tools/src/search.rs`) | `crates/api/src/chat.rs:29` (`Json<Value>` extractor), `Cargo.lock` at tag v0.2.3 | Medium: local denial of service, no data exposure | owner: ship a 0.2.4 from `main` (the lock file there is fixed), or wait for the next release; and whether to add the crash request as a regression test in `crates/cli/tests/e2e.rs` |
| RUSTSEC-2026-0543: chrono 0.4.45 reported unmaintained (a notice, not a vulnerability; no upgrade available). Excepted in `deny.toml` on 2026-11-17 at the owner's word. Still to decide: whether to move the six workspace crates that use chrono to jiff or time. That alone does not let the exception go, because rmcp 3.10.0 and schemars 1.2.2 depend on chrono too | `deny.toml` `[advisories]`; `Cargo.lock:55` | Low | owner |
| Web tools: the Rule-of-Two gate is not wired into the agent loop, so injected web text can make a model fetch a URL carrying conversation data | `crates/engine/server/src/agent.rs` `run_inner`; gate in `crates/engine/tools/src/policy.rs` | High, only with `web_access = true` (off by default) | owner: fix before promoting web access |
| No per-launch secret between gateway and engine; port chosen before the engine binds it | `crates/supervisor/src/engine.rs` `free_port` | Low (another local user) | owner |
| KV disk tier keeps conversations unencrypted and "Clear history" does not clear it | `crates/engine/server/src/kvtier.rs`; `apps/desktop/ui/app.js` | Medium/Low | owner (product: wire Clear history to the tier, add a maximum age) |
| Chat templates from model files render without a time or size limit | `crates/engine/chat/src/env.rs` | Low | engineering |
| Error responses include local paths and engine log tails for remote authenticated clients | `crates/api/src/chat.rs` | Low | engineering |
| Existing `~/.llmario` keeps mode 0755 (only new homes are 0700) | `crates/core/src/paths.rs` `ensure` | Low | owner (tighten existing homes?) |
| `cargo deny check bans` fails (duplicate crate versions; not part of CI, which checks advisories, licenses and sources) | `deny.toml` | Info | engineering |

## Next steps, in order

0. Runtime monitor: done and on `main`. Open owner questions: Apple GPU temperature/power (needs
   root via `powermetrics`); a config switch to turn `/llmario/monitor` off entirely; a live check
   in the built desktop app and against LLMario's own engine. Open questions for the owner: show Apple GPU temperature/power (needs root via
   `powermetrics`, so not done); a config switch to turn `/llmario/monitor` off entirely.

1. Done: `scripts/ci-local.sh` (first run failed on two things older than this branch, a lint
   new in Rust 1.100 and three advisories against rmcp 3.5.1; both fixed in 259ba98).
2. Owner review, then one push and a PR into `main` (no Railway redeploy: nothing under `website/`).
3. Done in the desktop app on `ui-engine-memory`: `paging` and `memory_pressure` from `/engine/stats`.
   Still open: show them in `llmario ps` and `/metrics`; call `/engine/control` `sleep` for idle engines.
4. Separate thread counts for prompts (all cores) and decode (performance cores): measured gap
   7–9 % on prompts.
5. Wire the Rule-of-Two gate into the agent loop (first row above).
6. Measure on a real 8 or 16 GB machine and on Linux x86-64 (nothing here was).
7. The engine roadmap ([engine/ROADMAP.md](engine/ROADMAP.md) §3) is proposed, not started: its
   Phase 1 begins with step 6 above and includes steps 3–4. Start a phase only when the owner asks.

## How to resume

```bash
mount | grep LLMarioBuild || diskutil image attach --nobrowse /Volumes/ARGUS5/AIPROJECTS/LLMarioBuild.sparsebundle
cd /Volumes/ARGUS5/PROJECTS/LLMario/.claude/worktrees/llmario-performance-optimization-3de13c
cargo build --release && cargo test
# before/after: build main into another folder and pass both binaries
scripts/engine/bench_cpu.py --engine base=<old llmario-engine> --engine new=target/release/llmario-engine \
  --model /Volumes/ARGUS5/AIPROJECTS/LLMario-models/qwen3-1.7b-gguf-q4km/Qwen3-1.7B-Q4_K_M.gguf \
  --modes raw,serve --threads 8,12,16 --rounds 3 --quiet-idle 75 --out <dir>
scripts/engine/bench_pressure.py <gguf> 2800 1 <old llmario-engine> target/release/llmario-engine
```

Inputs: the model files under `/Volumes/ARGUS5/AIPROJECTS/` (`LLMario-models`,
`LLMario-beta-models`, `llmario-engine-moe-home/models`); `llama-bench` from Homebrew llama.cpp
(build 11146) for the comparison column. The "before" binary of this session was built from
7eeafe6 and lives in `target/baseline/` (build image; rebuildable, not in the repository).
