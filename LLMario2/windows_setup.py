"""Install an already downloaded CPU worker privately, without changing PATH."""
from pathlib import Path
import hashlib,os,sys,platform,tempfile,zipfile,struct
HASH={
    "arm64":"c87d7690a40d0cb5c1b5180e6a229c6945b0464a2789eebd5e4e54ccfc875e8f",
    "x64":"c73a1e0e4fb097dd1e5379e7f6c6c3ed77fb7288eea7231652ad10f33119f5d0",
}
def install(archive,arch,root):
    digest=HASH[arch]
    dest=root/"windows-cpu"
    if dest.exists():raise FileExistsError("windows-cpu already exists. Use a fresh extraction.")
    with archive.open("rb") as src:
        if hashlib.file_digest(src,"sha256").hexdigest()!=digest:
            raise ValueError(f"Expected llama-b13378-bin-win-cpu-{arch}.zip with SHA256 {digest}")
        src.seek(0)
        with zipfile.ZipFile(src) as z,tempfile.TemporaryDirectory(dir=root) as d:
            stage=Path(d)/"files"
            for f in z.namelist():
                if f=="llama-server.exe" or f.endswith(".dll") or f.startswith("LICENSE"):
                    z.extract(f,stage)
            exe=(stage/"llama-server.exe").read_bytes()
            pe=struct.unpack_from("<I",exe,60)[0]
            if exe[pe:pe+4]!=b"PE\0\0":raise ValueError("Invalid Windows executable")
            if struct.unpack_from("<H",exe,pe+4)[0]!={"arm64":0xaa64,"x64":0x8664}[arch]:
                raise ValueError("Wrong executable architecture")
            common=(stage/"llama-common.dll").read_bytes()
            for flag in ("--api-key-file","--no-webui","--jinja","--cache-ram","--ctx-checkpoints","--flash-attn","--no-warmup","--cache-reuse","--ubatch-size"):
                if flag.encode() not in common:raise ValueError(f"Missing {flag}")
            stage.rename(dest)
    return dest/"llama-server.exe"
if __name__=="__main__":
    if os.name!="nt":sys.exit("This setup runs on Windows.")
    arch={"AMD64":"x64","ARM64":"arm64"}.get(platform.machine().upper())
    if not arch:sys.exit("Use 64-bit Python for Windows ARM64 or x64.")
    if len(sys.argv)!=2:sys.exit(f"Usage: python windows_setup.py llama-b13378-bin-win-cpu-{arch}.zip")
    print(install(Path(sys.argv[1]),arch,Path(__file__).resolve().parent))
    print("Open LLMario.cmd to start.")
