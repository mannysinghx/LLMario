"""Keep the builder's home folder path out of the engine files we ship.

Compilers store source paths for crash messages. --fix overwrites the home folder
with a placeholder of the same length, so no code or offset moves, and signs Mac
files again. The build scripts run the check and stop if a path is still there.
"""
import os,re,subprocess,sys
from pathlib import Path

def home():
    # build-app.sh changes HOME, so ask the account database where there is one.
    try:
        import pwd
        return pwd.getpwuid(os.getuid()).pw_dir.encode()
    except ImportError:
        return os.fsencode(Path.home())

def count(data,folder):
    return data.count(folder+b"/")

def scrub(data,folder):
    blank=(b"/build"+b"_"*len(folder))[:len(folder)]
    return data.replace(folder+b"/",blank+b"/")

def check(files,folder=None):
    folder=folder or home()
    found=[f"{path} ({n})" for path in files if (n:=count(Path(path).read_bytes(),folder))]
    if found:raise SystemExit("Home folder path found in "+", ".join(found)+". Run python3 scrub_paths.py --fix on these files.")

def fix(path,folder=None):
    path=Path(path); data=path.read_bytes(); folder=folder or home(); n=count(data,folder)
    if not n:return 0
    identity=None
    if data[:4] in (b"\xca\xfe\xba\xbe",b"\xca\xfe\xba\xbf"):
        raise SystemExit(f"{path} holds several architectures. Clean each one before combining them.")
    if data[:4]==b"\xcf\xfa\xed\xfe":
        shown=subprocess.run(["codesign","-dv",path],capture_output=True,text=True,check=True).stderr
        identity=re.search(r"^Identifier=(.+)$",shown,re.M)[1]
    # Write a new file, because macOS remembers the old signature of one edited in place.
    temporary=path.with_name(path.name+".scrub")
    temporary.write_bytes(scrub(data,folder)); temporary.chmod(path.stat().st_mode)
    if identity:subprocess.run(["codesign","--force","--sign","-","--identifier",identity,temporary],check=True,capture_output=True)
    if identity:subprocess.run(["codesign","--verify","--strict",temporary],check=True,capture_output=True)
    os.replace(temporary,path)
    return n

if __name__=="__main__":
    args=sys.argv[1:]; repair=args[:1]==["--fix"]; files=args[repair:]
    if not files:raise SystemExit("usage: scrub_paths.py [--fix] FILE...")
    if repair:
        for name in files:print(name,fix(name),"replaced")
    check(files)
