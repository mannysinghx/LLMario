from release_version import PACKAGE
from scrub_paths import check
import hashlib,zipfile,json
from install import digest
from pathlib import Path
root=Path(__file__).resolve().parent
files=["release_version.py","chat_ui.py","brand.png","decode_policy.py","install.py","field60.py","comparison.py","suitability.py","launch.py","tuning.py","fast_header.py","bin/libggufskip.dylib","linux/libggufskip.so","geometry.py","dialog.py","devices.py","library.py","picker.py","model_fetch.py","hub_models.py","hub_panel.py","readiness.py","power_source.py","backend.py","kv.py","governor.py","calibration.py","windows_setup.py","WINDOWS.md","LLMario.cmd","LLMario.command","direct.py","portable.py","window.py","platforms.py","personal.py","desktop.py","QUICKSTART.md","LICENSE","LICENSE-llama.cpp","LICENSE-jsonhpp","NOTICE","docs/LICENSES.md",
       "bin/runtime","bin/llama-server","bin/gateway","linux/server","linux/gateway"]
files.extend(["model_controls.py","media_studio.py","media_cutout.py","setup-images.py","web_research.py","setup-web.sh","studio_host.py","model_storage.py","model_move.py","requirements-mac-ui.txt"])
files.extend(str(path.relative_to(root)) for path in sorted((root/"studio").glob("*")) if path.is_file() and not path.name.startswith("."))
check(root/name for name in files)
target=root/"dist"/f"{PACKAGE}-portable.zip"
with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for f in files:z.write(root/f,f"{PACKAGE}/"+f)
    z.writestr(f"{PACKAGE}/manifest.json",json.dumps({name:digest(root/name) for name in files},indent=2))
    for folder in ("home","tmp"):z.mkdir(f"{PACKAGE}/"+folder+"/")
with target.open("rb") as f:
    target.with_suffix(".sha256").write_text(hashlib.file_digest(f,"sha256").hexdigest()+"  "+target.name+"\n")
