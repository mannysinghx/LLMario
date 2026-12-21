"""Optional bounded reader for GGUF arrays in the installed runtime directory."""
import ctypes
import functools
import struct
import sys
from pathlib import Path

@functools.lru_cache(maxsize=1)
def reader():
    library={"win32":"runtimes/windows-amd64/ggufskip.dll","darwin":"bin/libggufskip.dylib","linux":"linux/libggufskip.so"}.get(sys.platform)
    if not library:return None
    try:
        fn=ctypes.CDLL(str(Path(__file__).resolve().parent/library)).skip_strings
        fn.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_size_t]
        fn.restype=ctypes.c_int64
        return fn
    except (OSError,AttributeError):
        return None

def skip(view,count):
    offset=view.tell()
    ceiling=len(view)
    fn=reader() if count>=4096 else None
    if fn:
        # ACCESS_COPY exposes a private buffer. Release it before closing mmap.
        byte=ctypes.c_ubyte.from_buffer(view)
        try:offset=fn(ctypes.addressof(byte),ceiling,offset,count)
        finally:del byte
    else:
        unpack=struct.Struct("<Q").unpack_from
        for _ in range(count):
            if offset+8>ceiling:raise ValueError("Truncated array")
            offset+=8+unpack(view,offset)[0]
    if not 0<=offset<=ceiling:raise ValueError("Invalid array size")
    view.seek(offset)

@functools.lru_cache(maxsize=1)
def memory_reader():
    if sys.platform != "darwin":
        return None
    try:
        fn = ctypes.CDLL(str(Path(__file__).resolve().parent/"bin/libggufskip.dylib")).desktop_available
        fn.argtypes = []
        fn.restype = ctypes.c_int64
        return fn
    except (OSError, AttributeError):
        return None

@functools.lru_cache(maxsize=3)
def mac_probe(name):
    if sys.platform != "darwin":
        return None
    try:
        lib=ctypes.CDLL(str(Path(__file__).resolve().parent/"bin/libggufskip.dylib"))
        fn=getattr(lib,"desktop_"+name)
        fn.restype=ctypes.c_int
        fn.argtypes=[ctypes.c_char_p,ctypes.c_size_t] if name=="hardware" else []
        return fn
    except (OSError,AttributeError):
        return None


def hardware_string():
    probe=mac_probe("hardware")
    if probe:
        buf=ctypes.create_string_buffer(512)
        if probe(buf,len(buf)):
            return buf.value.decode(errors="replace").strip()
    return None
