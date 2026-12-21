"""Run live tests with LLMARIO_TEST_QWEN and optionally LLMARIO_TEST_KIMI."""
from pathlib import Path
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

import desktop
import geometry

QWEN = os.getenv("LLMARIO_TEST_QWEN")
KIMI = os.getenv("LLMARIO_TEST_KIMI")
PROMPT = "What is 17 plus 25? Answer with only the number."


class GeometryTests(unittest.TestCase):
    def test_kda(self):
        fields = {"block_count": 4, "attention.head_count": 32, "attention.head_count_kv": [0,0,0,1],
                  "attention.key_length": 576, "context_length": 4096, "ssm.conv_kernel": 4}
        get = lambda k: fields.get(k, 0)
        with self.assertRaises(ValueError):
            geometry.shape(get)
        fields["kda.head_dim"] = 128
        shape = geometry.shape(get)
        self.assertEqual(shape["kv_groups"], [dict(layers=1, n_kv_heads=1, head_dim=576)])
        self.assertEqual(shape["state_bytes_per_seq"], 3 * 4 * 32 * 128 * (128 + 9))


class LiveTests(unittest.TestCase):
    @unittest.skipUnless(QWEN, "set LLMARIO_TEST_QWEN")
    def test_private_worker(self):
        args = desktop.arguments().parse_args([QWEN, "--backend", "native", "--context", "2048"])
        with tempfile.TemporaryDirectory() as tmp, desktop.session(args, Path(tmp)) as session:
            endpoint = session[0]
            self.assertEqual(endpoint.worker,desktop.pc.WORKER)
            url, key = endpoint
            for headers in ({}, {"Authorization":"Bearer wrong"}):
                with self.assertRaises(HTTPError) as err:
                    desktop.local.open(Request(url+"/v1/models", headers=headers), timeout=5)
                self.assertEqual(err.exception.code, 401)
            with desktop.local.open(Request(url+"/v1/models", headers={"Authorization":"Bearer "+key}),timeout=5) as response:
                self.assertEqual(response.status, 200)
        with self.assertRaises(ProcessLookupError):
            os.kill(endpoint.pid, 0)

    @unittest.skipUnless(QWEN, "set LLMARIO_TEST_QWEN to the Qwen2.5 Instruct GGUF")
    def test_exact_digit_self_test(self):
        import readiness
        for engine in ("native","llamacpp"):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp:
                args=desktop.arguments().parse_args([QWEN,"--backend",engine,
                                                     "--context","2048","--self-test"])
                report=readiness.exercise(args,Path(tmp))
                self.assertEqual(report["engine"],desktop.pc.ENGINES[engine])
                self.assertEqual([turn["exact"] for turn in report["turns"]],[True,True])

    @unittest.skipUnless(QWEN and sys.platform=="darwin", "requires a test GGUF and Metal")
    def test_accelerator_startup_evidence(self):
        # Exercise the shared b13132 offload flags and log parsing on real
        # hardware without requiring a Windows GPU in the CI runner.
        import devices
        import backend
        gpu=desktop.pc.STOCK
        cards=devices.inspect(gpu).devices
        self.assertTrue(cards)
        args=desktop.arguments().parse_args([QWEN,"--context","2048"])
        for worker,recovery in ((gpu,False),(Path("/usr/bin/false"),True)):
            inventory=devices.Inventory(cards,True,"--n-gpu-layers","test",str(worker))
            with tempfile.TemporaryDirectory() as tmp, patch.object(devices,"for_launch",return_value=inventory), \
                 patch.object(backend,"detect",return_value=backend.Backend("cpu-x64",True)), \
                 desktop.session(args,Path(tmp)) as (endpoint,_,plan,_,_):
                self.assertEqual(plan["fallback"],recovery)
                if recovery:
                    self.assertEqual(plan["route"],"cpu")
                    self.assertEqual(endpoint.worker,desktop.pc.WORKER)
                else:
                    self.assertGreater(plan["gpu_layers"],0)
                    self.assertEqual(endpoint.worker,gpu)

    def test_selection(self):
        self.assertEqual(desktop.arguments().parse_args([]).backend,"native")
        self.assertEqual(set(desktop.pc.ENGINES),{"native","llamacpp"})
        with patch.object(desktop.pc, "STOCK", Path("/missing/llama-server")):
            with self.assertRaises(FileNotFoundError):
                desktop.pc.engine_worker("llamacpp")

    @unittest.skipUnless(sys.platform=="darwin", "macOS Studio")
    def test_picker_upgrade_and_restart(self):
        import studio_host
        with tempfile.TemporaryDirectory() as tmp:
            state=Path(tmp)
            for old in ("llamacpp","vortex"):
                studio_host.save_json(state/"studio.json", dict(backend=old,context=4096))
                host=studio_host.Studio(state,lambda _:None)
                self.assertEqual(host.settings["backend"],"native")
                self.assertEqual(host.settings["context"],4096)
                host.dispatch("settings",dict(backend="llamacpp",context=4096,
                              power="auto",device="auto",thinking="auto"),None)
                host.close()
                reopened=studio_host.Studio(state,lambda _:None)
                self.assertEqual(reopened.settings["backend"],"llamacpp")
                reopened.close()

    def exercise_studio(self, model, engines, device="auto"):
        import studio_host
        import window
        with tempfile.TemporaryDirectory() as tmp, patch.object(window, "state_path", return_value=Path(tmp)):
            host = studio_host.Studio(Path(tmp), window.Chat.loop)
            def wait(event):
                end = time.monotonic()+260
                while time.monotonic() < end:
                    for op, value in host.drain():
                        if op == "error":
                            self.fail(value)
                        if op == event:
                            return value
                    time.sleep(.025)
                self.fail("Timeout waiting for "+event)
            try:
                for i, engine in enumerate(engines):
                    options = dict(backend=engine,context=2048,device=device,power="auto",thinking="auto")
                    host.dispatch("settings", options, None)
                    self.assertEqual(host.dispatch("init", {}, None)["settings"]["backend"], engine)
                    row, = host.scan([model], options)
                    self.assertTrue(row["context"], row["detail"])
                    host.dispatch("open", dict(options,path=row["path"]), None)
                    label = wait("ready")
                    self.assertIn(desktop.pc.ENGINES[engine], label)
                    host.dispatch("ask", dict(id=i, prompt=PROMPT, thinking="auto", mode="local"), None)
                    wait("done")
                    answer = host.histories[i][-1]["content"].strip()
                    print(label, repr(answer), flush=True)
                    self.assertEqual(answer,"42")
            finally:
                host.close()
                host.worker.join(20)
                self.assertFalse(host.worker.is_alive())

    @unittest.skipUnless(QWEN, "set LLMARIO_TEST_QWEN for macOS Studio")
    def test_studio_switch(self):
        self.exercise_studio(QWEN, ["native", "llamacpp", "native"])

    @unittest.skipUnless(KIMI and os.getenv("LLMARIO_LOAD_KIMI"), "opt in to loading Kimi")
    def test_kimi_studio(self):
        self.exercise_studio(KIMI, ["native","llamacpp"], "cpu-mmap")
