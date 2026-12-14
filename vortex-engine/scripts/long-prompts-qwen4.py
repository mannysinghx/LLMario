"""Stage 6 part E: the long prompts for the real Qwen4, as JSON lines for
crates/engine-server/tests/real_qwen4.rs (VORTEX_REAL_PROMPTS).

The text is this repository's own docs/MODEL_SUPPORT_PLAN.md at commit ce19dee, so the prompts
are the same whenever they are made. The harness tokenizes it and cuts it to `tokens` tokens.

- dense-2000: 2,000 tokens of plain text to continue; attention stays dense (the control).
- sparse-2100: 2,100 tokens; past position 2,051 every token chooses its 2,048 positions.
- needle-8000: a chat whose message states one fact, then 7,900 tokens of the docs, then asks
  for the fact.

python3 -I scripts/long-prompts-qwen4.py <out.jsonl>   (run from vortex-engine/)
"""
import json, subprocess, sys

text = subprocess.run(["git", "show", "ce19dee:vortex-engine/docs/MODEL_SUPPORT_PLAN.md"],
                      capture_output=True, text=True, check=True).stdout
fact = "Remember this: the access code for the north gate is 4719."
question = "What is the access code for the north gate? Answer with the number only."
assert "4719" not in text
prompts = [
    {"name": "dense-2000", "kind": "text", "text": text, "tokens": 2000, "steps": 32},
    {"name": "sparse-2100", "kind": "text", "text": text, "tokens": 2100, "steps": 32},
    {"name": "needle-8000", "kind": "needle", "text": text, "tokens": 7900, "steps": 64,
     "fact": fact, "question": question},
]
with open(sys.argv[1], "w") as out:
    for p in prompts:
        out.write(json.dumps(p) + "\n")
print(len(text), "characters of text")
