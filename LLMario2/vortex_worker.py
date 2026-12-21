"""Private Vortex chat session for LLMario2. Never substitute a different worker."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request

import personal as pc
import portable

ARCHITECTURES = {"llama", "qwen2", "qwen3", "qwen3moe", "qwen4exp", "kimi-linear"}


def executable():
    override = os.environ.get("LLMARIO_VORTEX")
    path = Path(override).expanduser() if override else pc.ROOT / "bin" / ("vortex.exe" if os.name == "nt" else "vortex")
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Vortex is missing. Install the bundled engine or set LLMARIO_VORTEX to its absolute path.")
    return path.resolve()


def ready(child, address, log, key, opener):
    # Port zero lets Vortex bind its own port without a discovery/bind race.
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline and child.poll() is None:
        match = re.search(r"^listening on (http://127\.0\.0\.1:\d+)$", address.read_text(), re.M)
        if match:
            url = match[1]
            try:
                with opener.open(Request(url + "/health", headers={"Authorization": "Bearer " + key}), timeout=2):
                    return url
            except HTTPError as exc:
                if exc.code != 503:
                    raise RuntimeError(f"Vortex health check failed ({exc.code})") from exc
            except OSError:
                pass
        time.sleep(.05)
    raise RuntimeError("Vortex startup failed. " + log.read_text(errors="replace")[-230:])


def inspect(args):
    worker = executable()
    help_text = subprocess.run([str(worker), "serve", "--help"], capture_output=True, timeout=15)
    if help_text.returncode or b"--require-api-key" not in help_text.stdout + help_text.stderr:
        raise ValueError("Update Vortex to a build with --require-api-key support.")
    result = dict(worker="vortex", executable=str(worker), device=args.device, authenticated=True)
    if args.model:
        model = portable.metadata(args.model)
        result.update(architecture=model["architecture"], supported=model["architecture"] in ARCHITECTURES)
    return result


@contextmanager
def session(args, state, endpoint_type, opener):
    if args.device not in ("auto", "cpu", "metal", "vulkan"):
        raise ValueError("Choose Automatic or CPU in Settings for Vortex.")
    if (args.mode or args.low_memory or args.plain_chatml or args.answer_format or args.avoid_repetition
            or args.paired or args.power != "auto" or args.thinking == "on"):
        raise ValueError("Vortex uses automatic performance and its own chat template. Use llama.cpp for custom worker options.")
    state.mkdir(exist_ok=True, parents=True, mode=0o700)
    store = state / "vortex.json"
    path = args.model
    if path is None and store.is_file():
        path = Path(json.loads(store.read_text())["path"])
    if path is None:
        raise ValueError("Choose a GGUF model for Vortex.")
    path = path.resolve(strict=True)
    model = portable.metadata(path)
    arch = model["architecture"]
    if arch not in ARCHITECTURES:
        raise ValueError(f"Vortex does not support {arch}. Choose llama.cpp in Settings.")
    worker = executable()
    kimi = arch == "kimi-linear"
    if kimi and args.device not in ("auto", "cpu"):
        raise ValueError("Kimi Linear currently requires Vortex CPU.")
    budget = pc.mapped_cpu_model(model) if kimi else dict(model, on_demand_bytes=0)
    plan = pc.plan(budget, pc.available(), args.context)
    plan.update(engine="Vortex", route=args.device, backend="vortex", fallback=False, profile="worker",
                decode_threads=None, prompt_threads=None, prompt_batch=None)
    with tempfile.TemporaryDirectory(dir=state) as folder:
        work = Path(folder)
        if args.verify:
            pc.install(path, work)
        address, log = work / "address", work / "startup.log"
        key = secrets.token_hex(32)
        cmd = [str(worker), "serve", "--require-api-key", "--model", str(path), "--model-id", "local",
               "--host", "127.0.0.1", "--port", "0", "--parallel", "1", "--context", str(plan["context"]),
               "--backend", "cpu" if kimi else args.device]
        if kimi:
            config = work / "engine.json"
            config.write_text(json.dumps(dict(max_prefill_chunk=8, max_batch_tokens=8, max_batch_rows=1)))
            cmd.extend(["--config", str(config)])
            plan.update(profile="cpu-mmap", prompt_batch=8)
        if getattr(args, "cpu_threads", None):
            if args.device != "cpu":
                raise ValueError("Use --device cpu with --cpu-threads.")
            cmd.extend(["--threads", str(args.cpu_threads)])
            plan.update(prompt_threads=args.cpu_threads, decode_threads=args.cpu_threads)
        start = time.monotonic()
        with address.open("w") as out, log.open("w") as err:
            child = subprocess.Popen(cmd, stdout=out, stderr=err, start_new_session=os.name == "posix",
                                     env=dict(pc.gguf_env(work), VORTEX_API_KEY=key))
            try:
                url = ready(child, address, log, key, opener)
                route = re.search(r"^backend:\s+(metal|cpu|vulkan)\b", log.read_text(errors="replace"), re.M)
                if route:
                    plan["route"] = route[1]
                plan["open_seconds"] = time.monotonic() - start
                endpoint = endpoint_type(url, key, None)
                endpoint.controls = plan["controls"] = {"inline": True}
                endpoint.thinking = args.thinking
                endpoint.bundled = endpoint.can_count = False
                endpoint.worker, endpoint.pid = worker, child.pid
                endpoint.slots, endpoint.context = 1, plan["context"]
                store.write_text(json.dumps({"path": str(path)}))
                yield endpoint, model, plan, "vortex", False
            finally:
                if child.poll() is None:
                    child.terminate()
                try:
                    child.wait(15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
