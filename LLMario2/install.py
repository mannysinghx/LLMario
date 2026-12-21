"""Offline per-user installer and integrity checker for the portable ZIP."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import platform
import sys
import tempfile

EXECUTABLES = {"LLMario.command", "linux/gateway", "linux/server", "bin/gateway", "bin/runtime", "bin/llama-server"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(root):
    source = root/"manifest.json"
    if source.is_symlink() or not source.is_file():
        raise ValueError("Missing manifest. Extract the complete portable ZIP.")
    files = json.loads(source.read_text(encoding="utf8"))
    if not isinstance(files, dict) or not (EXECUTABLES | {"install.py","launch.py","desktop.py"}) <= set(files):
        raise ValueError("Incomplete installation manifest.")
    for name in files:
        relative = PurePosixPath(name)
        if (not relative.parts or relative.is_absolute() or relative.as_posix()!=name or
                ".." in relative.parts or "\\" in name or ":" in name or PureWindowsPath(name).drive or
                relative.parts[0] in {"home","tmp","manifest.json"}):
            raise ValueError("Invalid payload path.")
        part = root
        for segment in relative.parts:
            part = part/segment
            if part.is_symlink():
                raise ValueError("Linked payload file. Extract again.")
        if not part.is_file() or digest(part) != files[name]:
            raise ValueError(f"Missing or modified file {name}. Extract again from a verified archive.")
    return files


def capacity(root, files, target):
    """Estimate disk demand without creating a directory or following the final target."""
    if target.exists() or target.is_symlink():
        raise FileExistsError("Choose a new installation folder. Existing data was left in place.")
    parent = target.parent
    while not parent.exists():
        if parent == parent.parent:
            raise FileNotFoundError("Choose an accessible installation drive.")
        parent = parent.parent
    if not parent.is_dir():
        raise NotADirectoryError("Choose an installation folder inside a directory.")
    required = sum((root/name).stat().st_size for name in [*files, "manifest.json"])
    free = shutil.disk_usage(parent).free
    if free < required:
        raise OSError(f"Insufficient disk space. Need at least {required:,} bytes, have {free:,}.")
    return dict(payload_bytes=required, free_bytes=free)


def preflight(root, target):
    """Check compatibility without launching the worker or modifying the destination."""
    files = manifest(root)
    space = capacity(root, files, target.expanduser().absolute())
    from platforms import binaries
    _, worker = binaries(root)
    bundled = worker.relative_to(root).as_posix() in files
    system = platform.system()
    if bundled:
        next_step = "After installing, run the launcher with --doctor to test the included worker."
    elif system == "Windows":
        next_step = "Follow WINDOWS.md for the CPU worker or set LLMARIO_LOCAL_WORKER."
    else:
        next_step = "Set LLMARIO_LOCAL_WORKER to a trusted llama-server for this computer."
    return dict(system=system, cpu=platform.machine(), python=platform.python_version(),
                bundled_worker=bundled, guidance=next_step, **space)


def install(root, target):
    root = root.resolve(strict=True)
    files = manifest(root)
    target = target.expanduser().absolute()
    capacity(root, files, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".llmario-") as stage:
        app = Path(stage)/"LLMario"
        app.mkdir(mode=0o700)
        for name in [*files, "manifest.json"]:
            dest = app/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root/name, dest)
            dest.chmod(0o700 if name in EXECUTABLES else 0o600)
        for name in ("home","tmp"):
            (app/name).mkdir(mode=0o700)
        if manifest(app) != files:
            raise ValueError("Payload changed during installation.")
        if target.exists() or target.is_symlink():
            raise FileExistsError("Installation folder already exists.")
        app.rename(target)
    return target


def version_path(base, version):
    if (not isinstance(version,str) or len(version)!=64
            or any(c not in "0123456789abcdef" for c in version)):
        raise ValueError("Invalid release identifier.")
    path=base/("app-"+version)
    if path.is_symlink():
        raise ValueError("Linked release folder.")
    return path


def verified_release(base, version):
    path=version_path(base,version)
    manifest(path)
    if digest(path/"manifest.json")!=version:
        raise ValueError("Release manifest changed.")
    if os.name=="posix" and any(not os.access(path/name,os.X_OK) for name in EXECUTABLES):
        raise ValueError("Release executable permissions missing.")
    return path


def managed(base, source=None, rollback=False):
    """Install side by side and atomically switch the active release record."""
    base=base.expanduser().absolute()
    if base.is_symlink():
        raise ValueError("Choose an unlinked installation directory.")
    record=base/"active.json"
    if record.is_symlink():
        raise ValueError("Linked release record.")
    current=previous=None
    if record.exists():
        state=json.loads(record.read_text(encoding="utf8"))
        if not isinstance(state,dict) or set(state)!={"current","previous"}:
            raise ValueError("Invalid release record.")
        current,previous=state["current"],state["previous"]
        version_path(base,current)
        if previous is not None:version_path(base,previous)
    elif source is None:
        raise ValueError("Missing managed installation.")
    if rollback:
        if not previous:raise ValueError("No previous release is available.")
        target=previous
    elif source is not None:
        manifest(source)
        target=digest(source/"manifest.json")
        path=version_path(base,target)
        if not current and base.exists() and any(p!=path for p in base.iterdir()):
            raise ValueError("Choose a new empty directory for managed installation.")
        if current and target!=current:
            verified_release(base,current)
        if not path.exists():
            install(source,path)
    else:
        return verified_release(base,current)
    app=verified_release(base,target)
    if target==current:return app
    # Leave applications and user data intact even on interrupted updates.
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",dir=base,delete=False) as out:
            tmp=Path(out.name)
            json.dump(dict(current=target,previous=current),out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp,record)
    finally:
        if tmp:tmp.unlink(missing_ok=True)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight",type=Path,metavar="DEST",help="check payload, disk and bundled worker availability before installing")
    action.add_argument("--check",action="store_true",help="verify the extracted files without changing them")
    action.add_argument("--to",type=Path,help="install in a new folder without copying user data")
    action.add_argument("--update",type=Path,metavar="STORE",help="install or activate a verified copy side by side")
    action.add_argument("--rollback",type=Path,metavar="STORE",help="switch back to the verified previous copy")
    action.add_argument("--active",type=Path,metavar="STORE",help="verify and print the active folder")
    args = parser.parse_args()
    if sys.version_info < (3,11):
        parser.error("Install Python 3.11 or newer before continuing.")
    root = Path(__file__).resolve().parent
    try:
        if args.update or args.rollback or args.active:
            print(managed(args.update or args.rollback or args.active, root if args.update else None, bool(args.rollback)))
        elif args.preflight:
            print(json.dumps(preflight(root,args.preflight),indent=2))
        elif args.check:
            files = manifest(root)
            print(f"Checked {len(files)} files.")
            if os.name=="posix" and any(not os.access(root/p,os.X_OK) for p in EXECUTABLES):
                parser.error("Executable permissions missing. Use --to with a new folder.")
        else:
            dest = install(root,args.to)
            print("Installed",dest)
            print("Open",dest/("LLMario.cmd" if os.name=="nt" else "LLMario.command"))
    except (OSError,ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
