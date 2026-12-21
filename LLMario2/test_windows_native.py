from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import os

import backend, devices, direct, personal as pc, platforms, portable


class WindowsNative(TestCase):
    def test_identity(self):
        for name in ("AMD64", "x86_64"):
            worker = platforms.binaries(Path("."), "Windows", name)[1]
            self.assertEqual(worker.as_posix(), "runtimes/windows-amd64/runtime.exe")
            self.assertEqual(backend.detect(True,"Windows", name).target, "cpu-x64")
            self.assertFalse(backend.detect(False,"Windows", name).native)
        self.assertFalse(backend.detect(True,"Windows","ARM64").native)
        self.assertTrue(backend.detect(True,"Darwin","arm64").metal)

    def test_precedence_and_gateway(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            gateway,worker = platforms.binaries(root,"Windows","AMD64")
            worker.parent.mkdir(parents=True)
            worker.touch()
            legacy=root/"windows-cpu/llama-server.exe"
            legacy.parent.mkdir()
            legacy.touch()
            with patch.object(pc, "GATEWAY", gateway), patch.object(pc, "WORKER", worker), \
                 patch.object(os, "name","nt"), patch.dict(os.environ, LLMARIO_LOCAL_WORKER=""):
                self.assertTrue(pc.bundled(worker))
                self.assertFalse(pc.bundled(legacy))
                self.assertEqual(portable.locate_worker(worker),worker)
            with patch.dict(os.environ, LLMARIO_LOCAL_WORKER=str(legacy)):
                self.assertEqual(portable.locate_worker(worker),legacy)

    def test_automatic_cpu_configuration(self):
        native=backend.detect(True,"Windows","AMD64")
        inventory=devices.for_launch(None,None,native.target,"auto")
        plan=dict(profile="adaptive",estimated_bytes=2<<30,available_bytes=16<<30,
                  context=8192,reduced=False,fallback=False)
        cmd="runtime --threads 8 --threads-batch 8 --ctx-size 8192 --ubatch-size 512 --ctx-checkpoints 1".split()
        native.configure(cmd,plan,"adaptive")
        devices.apply(cmd,plan,inventory,"auto",native.target)
        with patch.object(direct,"threads",return_value=8):
            direct.desktop_limits(cmd,plan,{"shape":{"state_bytes_per_seq":20<<20}})
        self.assertEqual(plan["route"],"cpu")
        self.assertEqual(cmd[cmd.index("--threads")+1],"7")
        self.assertEqual(cmd[cmd.index("--threads-batch")+1],"8")
        self.assertTrue(plan["explicit_fit"])
        env=backend.environment({},plan)
        self.assertEqual(env["LLMARIO_INLINE_BUDGET"],"1")
        self.assertEqual(env["LLMARIO_ADAPT_CHECKPOINTS"],"1")
        self.assertFalse(any("METAL" in key for key in env))
        native.configure(cmd,plan,"fixed")
        self.assertEqual(backend.environment({},plan)["LLMARIO_REFERENCE"],"1")
