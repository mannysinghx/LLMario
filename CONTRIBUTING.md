# Contributing

LLMario2 lives in [LLMario2](LLMario2/README.md). The website is in [website](website/README.md).

## Ground rules

- **No performance claim without a reproducible report.** Record the hardware, engine version, model
  file and settings, and include neutral and negative results. Reports go in `benchmarks/results`.
- **No prompt or reply text in logs.**
- **Releases** follow [LLMario2/AGENTS.md](LLMario2/AGENTS.md).

## Before a pull request

Run the tests from the `LLMario2` folder. The Studio window tests need the packages in
`requirements-mac-ui.txt`.

```bash
python3.13 -B -m unittest discover
```

`scripts/ci-local.sh` runs the same tests on a clean copy of a commit, on macOS and in a Linux
container, and checks syntax and links.
