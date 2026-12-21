#!/usr/bin/env python3
"""Stage 8 part A: what memory a run holds, sampled while it runs (macOS).

Waits for the newest process whose name contains <name> (`pgrep`, which matches the name, not
the command line, so neither this script nor a shell that runs the command matches), then until it
exits samples its footprint (`/usr/bin/footprint`, which leaves out a mapped file's clean pages)
and the machine's wired memory (`vm_stat`). Prints one JSON line per sample and a last line
with the peaks and the wired memory before the process started.

    python3 -I scripts/memory-sample.py <name> [<seconds between samples, default 1>]

Run it in the background beside the run it watches, e.g. beside `scripts/swap-guard.sh`.
"""
import json
import os
import re
import subprocess
import sys
import time


def wired_mib():
    text = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", text).group(1))
    pages = int(re.search(r"Pages wired down:\s+(\d+)", text).group(1))
    return pages * page // (1 << 20)


def footprint_mib(pid):
    text = subprocess.run(
        ["/usr/bin/footprint", "-p", pid], capture_output=True, text=True
    ).stdout
    m = re.search(r"Footprint:\s*([\d.]+)\s*([KMG]B)", text)
    if not m:
        return None
    return float(m.group(1)) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[m.group(2)]


def main():
    name = sys.argv[1]
    every = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    wired_before = wired_mib()
    pid = None
    waited = time.time()
    while pid is None:
        out = subprocess.run(["pgrep", name], capture_output=True, text=True)
        mine = {os.getpid(), os.getppid()}
        pids = [int(p) for p in out.stdout.split() if int(p) not in mine]
        pid = str(max(pids)) if pids else None
        if pid is None:
            if time.time() - waited > 600:
                sys.exit(f"no process matching {name!r} within 10 minutes")
            time.sleep(0.2)
    started = time.time()
    peak_fp, peak_wired = 0.0, 0
    while subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0:
        fp, wired = footprint_mib(pid), wired_mib()
        if fp is not None:
            peak_fp = max(peak_fp, fp)
        peak_wired = max(peak_wired, wired)
        print(json.dumps({"t": round(time.time() - started, 1), "footprint_mib": fp,
                          "wired_mib": wired}), flush=True)
        time.sleep(every)
    print(json.dumps({"pid": int(pid), "wired_before_mib": wired_before,
                      "peak_wired_mib": peak_wired,
                      "peak_wired_change_mib": peak_wired - wired_before,
                      "peak_footprint_mib": round(peak_fp)}), flush=True)


if __name__ == "__main__":
    main()
