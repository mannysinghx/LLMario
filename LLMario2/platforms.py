"""Resolve a matching gateway and worker without guessing CPU compatibility."""
import platform
from pathlib import Path

def arm_dot_product(cpuinfo):
    """Require the dot-product capability on every listed logical processor."""
    processors = []
    for line in cpuinfo.lower().splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "processor":
            processors.append(False)
        elif key.strip() == "features" and processors:
            processors[-1] = "asimddp" in value.split()
    return bool(processors) and all(processors)


def binaries(root,system=None,machine=None):
    system=system or platform.system()
    machine=(machine or platform.machine()).lower()
    if machine in ("arm64","aarch64") and system in ("Darwin","Linux"):
        if system=="Linux":
            try:flags=Path("/proc/cpuinfo").read_text().lower()
            except OSError:flags=""
            if not arm_dot_product(flags):return root/"linux/gateway", root/"runtimes/linux-arm64/runtime"
            return root/"linux/gateway",root/"linux/server"
        return root/"bin/gateway",root/"bin/runtime"
    if system=="Windows" and machine in ("amd64","x86_64"):
        local=root/"runtimes/windows-amd64"
        return local/"gateway.exe",local/"runtime.exe"
    suffix=".exe" if system=="Windows" else ""
    local=root/"runtimes"/(system.lower()+"-"+machine)
    return local/("gateway"+suffix),local/("runtime"+suffix)
