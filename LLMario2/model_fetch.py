"""User-initiated public GGUF downloads. No account, telemetry or background checks."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import ssl
import sys
import tempfile
import time
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

import portable

PRESETS = {}
for stem, size, digest in (
    ("Llama-3.2-1B-Instruct", "770 MiB", "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83"),
    ("Mistral-7B-Instruct-v0.3", "4.1 GiB", "1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6"),
):
    name = stem + "-Q4_K_M.gguf"
    PRESETS[f"{stem}  ·  Q4_K_M  ·  {size}"] = (
        f"https://huggingface.co/bartowski/{stem}-GGUF/resolve/main/{name}", digest)


def https(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None or parts.fragment:
        raise ValueError("Use a public HTTPS link without credentials or a fragment.")
    return parts


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def filename(url,*,part=False):
    name = unquote(https(url).path.rsplit("/", 1)[-1])
    if (not name.lower().endswith(".gguf") or name.startswith(".") or name != name.strip()
            or re.search(r'[\x00-\x1f<>:"/\\|?*]', name)
            or getattr(os.path, "isreserved", lambda _: False)(name)):
        raise ValueError("Paste a direct link ending in a valid .gguf filename.")
    if not part and re.search(r"-\d{5}-of-\d{5}\.gguf$",name,re.I):
        raise ValueError("Download a single-file GGUF here. Open local split models from their first part.")
    return name


def connect(url,*,prefix=False):
    ctx = ssl.create_default_context()
    if getattr(sys, "frozen", False) and sys.platform == "darwin":
        ctx.load_verify_locations(cafile="/etc/ssl/cert.pem")
    opener = build_opener(SecureRedirect(), HTTPSHandler(context=ctx))
    headers={"User-Agent":"LLMario/1","Accept-Encoding":"identity"}
    if prefix:headers["Range"]="bytes=0-65535"
    return opener.open(Request(url,headers=headers),timeout=25)


def publish(path,target):
    """Refuse replacement even when another writer wins the race."""
    if os.name=="nt":
        os.rename(path,target)
    elif sys.platform=="darwin":
        # Exclusive rename also works on removable volumes without hard links.
        import ctypes
        rename=ctypes.CDLL(None,use_errno=True).renamex_np
        rename.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint]
        if rename(os.fsencode(path),os.fsencode(target),4):  # RENAME_EXCL
            code=ctypes.get_errno()
            raise OSError(code,os.strerror(code),str(target))
    else:
        os.link(path,target)


def download(url, folder, digest, stop, progress, *, expected=0, part=False):
    name = filename(url,part=part)
    if digest and not re.fullmatch("[0-9a-fA-F]{64}",digest):
        raise ValueError("SHA-256 must be 64 hexadecimal characters.")
    folder = Path(folder).expanduser()
    folder.mkdir(parents=True,exist_ok=True)
    folder = folder.resolve(strict=True)
    target = folder/name
    if os.path.lexists(target):
        raise FileExistsError("File already exists. Use the Local tab to open it or choose another folder.")
    def check():
        if stop.is_set():
            raise InterruptedError("Download cancelled.")
    check()
    with connect(url) as src:
        if src.status != 200:
            raise ValueError("Server did not return a complete download.")
        total = int(src.headers.get("Content-Length",0))
        if expected and total and total!=expected:
            raise ValueError("File size differs from the repository listing.")
        total=expected or total
        if total < 0 or (total and total+16*1024**2 > shutil.disk_usage(folder).free):
            raise ValueError("Check the download size and available disk space.")
        with tempfile.TemporaryDirectory(dir=folder,prefix=".llmario-") as tmp:
            path = Path(tmp)/name
            hasher = hashlib.sha256()
            count = 0
            last = 0
            with path.open("xb") as out:
                while True:
                    check()
                    data = src.read(1024*1024)
                    if not data:break
                    if not count and not data.startswith(b"GGUF"):
                        raise ValueError("The link did not return GGUF data. Use a direct file URL.")
                    count += len(data)
                    if total and count > total:
                        raise ValueError("Download exceeds advertised size.")
                    if not total and shutil.disk_usage(folder).free < len(data)+16*1024**2:
                        raise ValueError("Insufficient disk space.")
                    hasher.update(data)
                    out.write(data)
                    if time.monotonic()-last>=.15:
                        progress(count,total)
                        last=time.monotonic()
            check()
            if not count or (total and count != total):
                raise ValueError("Incomplete download. Try again.")
            if digest and hasher.hexdigest()!=digest.lower():
                raise ValueError("SHA-256 mismatch. Download discarded.")
            if not part:portable.metadata(path)
            check()
            # Publish a verified file without replacing another concurrent download.
            publish(path,target)
            return target
