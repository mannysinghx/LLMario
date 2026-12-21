"""Opt-in CI check of the installed Studio, using public test weights in a temporary profile."""
import contextlib
import json
import re
import tempfile
from pathlib import Path

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QDialog, QLineEdit
import devices
import desktop
import backend
import fast_header

SCRIPT = r"""
(async()=>{
  const wait = async (ok) => {
    const end=Date.now()+150000;
    while(!ok()){
      if(Date.now()>end)throw Error("Stage timed out");
      await new Promise(resolve=>setTimeout(resolve,80));
    }
  };
  const verify = (condition, message) => {if(!condition)throw Error(message);};
  const output={answers:[],stats:[],sessions:[]};
  try {
    const search=$("#lib-search");
    search.value="Qwen3.5 0.8B";
    search.dispatchEvent(new Event("input"));
    verify($("#catalog-list").textContent.includes("Qwen3.5 0.8B"),"No model in catalog");
    const item=catalog.find(c=>c.family==="qwen3.5-0.8b");
    const selected=await native("folder");
    output.chosen=selected;
    verify(selected.endsWith("Test Models"),"Folder selection failed");
    const digest="57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf";
    const url="https://huggingface.co/"+item.repo+"/resolve/8fea620810c4afa23dd6443f999a48574c1611a3/"+item.file;
    await download(item.file,{url,digest,destination:selected,makeDefault:true});
    verify(folder===selected,"Default folder not saved: "+$("#toasts").textContent);
    const model=[...local.values()].find(m=>m.name===item.file && m.path.startsWith(folder));
    verify(model?.context && model.path.startsWith(folder), "Download failed: "+$("#toasts").textContent);
    output.download=model.size;
    for (const [engine,power,device] of [["native","auto","cpu"],["native","fixed","cpu"],["llamacpp","auto","auto"],["native","auto","auto"]]){
      options.device=device;
      options.backend=engine;
      options.power=power;
      start(model.path);
      await wait(()=>!busy);
      verify(loaded===model.path && session.includes(engine==="native"?"LLMario2 Native":"llama.cpp"),"Wrong session: "+session+" "+$("#toasts").textContent);
      output.sessions.push(session);
      for (const prompt of ["What is 2 + 3? Reply with the digit only.","Multiply your previous answer by 2. Reply with digits only."]){
        $("#input").value=prompt;
        updateComposer();
        $("#send").click();
        await wait(()=>!busy);
        const last=chat.messages.at(-1);
        verify(last && !last.failed,last?.stats || "Chat error");
        output.answers.push(last.text.trim());
        output.stats.push(last.stats);
      }
      $("#unload").click();
      await wait(()=>!loaded && !requests.size);
    }
    verify(output.answers.join(",")==="5,10,5,10,5,10,5,10","Unexpected answers");
    output.passed=true;
  } catch(e){output.error=String(e);}
  window.testResult=output;
})();
"""


class Check:
    def __init__(self):
        self.temp = tempfile.TemporaryDirectory(prefix="LLMario2-")
        self.state = Path(self.temp.name)
        self.folder = self.state / "Test Models"
        self.folder.mkdir()
        self.sessions = []
        self.started = False
        self.tries = 0
        self.arrays = 0
        skip = fast_header.skip
        def count_skip(view,count):
            skip(view,count)
            if count>=4096 and fast_header.reader() is not None:
                self.arrays+=1
        fast_header.skip=count_skip
        QApplication.setAttribute(Qt.AA_DontUseNativeDialogs)
        environment = backend.environment
        backend.environment = lambda env, plan: dict(environment(env,plan), LLMARIO_PROFILE="1")
        original = desktop.session
        probe = devices.windows_inventory
        def inventory(root, preference):
            real = probe(root, preference)
            # Simulate an adapter disappearing between detection and startup.
            # The actual packaged Vulkan executable must fail over before chat.
            if len(self.sessions)==3 and preference=="auto":
                assert real.vulkan_worker
                return devices.Inventory((devices.Device("Vulkan999","Unavailable",8192,8192),),
                                         True,real.layers,"Vulkan",real.vulkan_worker)
            return real
        devices.windows_inventory = inventory

        @contextlib.contextmanager
        def trace(*args, **kwargs):
            with original(*args, **kwargs) as result:
                endpoint, _, plan, _, _ = result
                info = {k:plan.get(k) for k in ("backend","route","profile","selection","execution",
                        "decode_threads","prompt_threads","prompt_batch","inline_budget","explicit_fit",
                        "adaptive_checkpoints","fallback","open_seconds","probe_status","gpu_layers")}
                info["worker"] = endpoint.worker.name
                self.sessions.append(info)
                try:
                    yield result
                finally:
                    log = next(self.state.rglob("startup.log")).read_text(errors="replace")
                    flags = re.findall(r"P19_SAMPLE \d+ \d+ ([01])",log)
                    info.update(samples=len(flags),fast=flags.count("1"))
        desktop.session = trace

    def choose(self):
        self.tries += 1
        dialog = QApplication.activeModalWidget()
        with Path("studio-stages.txt").open("a") as trace:
            print("Folder picker", self.tries, type(dialog).__name__,file=trace)
        if isinstance(dialog,QFileDialog):
            dialog.setDirectory(self.folder.as_posix())
            dialog.selectFile(self.folder.as_posix())
            # Allow the asynchronous file-system model to finish changing folders.
            def confirm():
                field = dialog.findChild(QLineEdit,"fileNameEdit")
                if field:
                    field.setText(self.folder.as_posix())
                with Path("studio-stages.txt").open("a") as trace:
                    print(dialog.directory().absolutePath(),dialog.selectedFiles(),file=trace)
                if not any(Path(f).resolve()==self.folder.resolve() for f in dialog.selectedFiles()):
                    dialog.reject()
                    return
                # Send the same Accepted result after Qt has entered the requested
                # directory, independently of focus on the hosted Windows desktop.
                QDialog.done(dialog, QDialog.Accepted)
            QTimer.singleShot(350, confirm)
        elif self.tries < 20:
            QTimer.singleShot(100,self.choose)

    def finish(self, results, studio):
        studio.close()
        studio.worker.join(30)
        results["engine"]=self.sessions
        ok = (not studio.worker.is_alive() and len(self.sessions)==4 and self.sessions[2]["worker"]=="llama-server.exe"
              and self.sessions[3]["fallback"] and self.sessions[3]["worker"]=="runtime.exe"
              and self.sessions[3]["route"]=="cpu"
              and all(s["backend"]=="cpu-x64" and s["route"]=="cpu" and not s["fallback"]
                      and s["worker"]=="runtime.exe" and s.get("samples") for s in self.sessions[:2])
              and self.sessions[0]["inline_budget"] and self.sessions[0]["fast"]>0
              and self.sessions[1]["selection"]=="reference" and self.sessions[1]["fast"]==0)
        results["nativeArrays"]=self.arrays
        ok = ok and self.arrays>0
        results["enginePassed"]=bool(ok)
        Path("windows-results.json").write_text(json.dumps(results,indent=2))
        self.temp.cleanup()
        return 0 if ok and results.get("passed") else 4
