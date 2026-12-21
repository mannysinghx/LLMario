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

class WindowsVulkan(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.worker=self.root/"vulkan"/"llama-server.exe"
        self.worker.parent.mkdir()
        self.worker.touch()

    def inventory(self, output):
        result=devices.subprocess.CompletedProcess([],0,"Available devices:\n"+output,"")
        with patch.object(devices.subprocess,"run",return_value=result) as run:
            inv=devices.for_launch(self.root/"runtime.exe",None,"cpu-x64","auto")
            self.assertEqual(run.call_args.args[0],[str(self.worker),"--list-devices"])
        return inv

    def test_cross_vendor_and_partial_offload(self):
        inv=self.inventory("""  Vulkan0: Intel(R) Arc(TM) Graphics (8192 MiB, 6200 MiB free)
  Vulkan1: AMD Radeon RX 7800 XT (16384 MiB, 12000 MiB free)
  Vulkan2: NVIDIA GeForce RTX 4070 (12288 MiB, 8100 MiB free)
  Vulkan3: llvmpipe (64000 MiB, 63000 MiB free)""")
        self.assertEqual(len(inv.devices),3)
        for pref,expected in (("auto","Vulkan1"),("Vulkan0","Vulkan0"),("vulkan2","Vulkan2")):
            plan={"estimated_bytes":24<<30}
            cmd=["runtime.exe","--n-gpu-layers","0","--no-warmup"]
            self.assertEqual(devices.apply(cmd,plan,inv,pref,"cpu-x64"),expected)
            self.assertEqual(cmd[0],str(self.worker))
            self.assertEqual(cmd[cmd.index("--device")+1],expected)
            self.assertEqual(cmd[cmd.index("--n-gpu-layers")+1],"auto")
            self.assertEqual(cmd[cmd.index("--fit")+1],"on")
            self.assertEqual(cmd[cmd.index("--log-verbosity")+1],"4")
            self.assertNotIn("--no-warmup",cmd)
            self.assertEqual(plan["backend"],"vulkan")

    def test_missing_busy_or_unavailable(self):
        for text,pref in (("  (none)","auto"),("Vulkan0: AMD (8192 MiB, 100 MiB free)","auto"),
                          ("Vulkan0: NVIDIA (4096 MiB, 3000 MiB free)","Vulkan1")):
            self.assertEqual(devices.choose(self.inventory(text),pref,1024),"cpu")
        with patch.object(devices.subprocess,"run",side_effect=OSError) as run:
            devices.windows_inventory(self.root,"cpu")
            run.assert_not_called()
            self.assertEqual(devices.choose(devices.windows_inventory(self.root,"auto"),"auto",1024),"cpu")
        stale=self.inventory("Vulkan0: Intel Arc (4096 MiB, 3000 MiB free)")
        self.worker.unlink()
        self.assertEqual(devices.choose(stale,"auto",1024),"cpu")
        self.assertEqual(devices.choose(devices.windows_inventory(self.root,"auto"),"Vulkan0",1024),"cpu")

    def test_offload_evidence(self):
        self.assertEqual(devices.offloaded_layers("load_tensors: offloaded 13/32 layers to GPU"),13)
        self.assertEqual(devices.offloaded_layers("offloaded 0/32 layers to GPU"),0)
        self.assertEqual(devices.offloaded_layers("Vulkan0: AMD"),0)
