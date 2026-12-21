"""Local power source. Unknown readings must not look like a reconnect."""
import ctypes
import platform
import subprocess
import time
from pathlib import Path

def read():
    try:
        system = platform.system()
        if system == "Darwin":
            import fast_header
            probe=fast_header.mac_probe("power")
            if probe:
                value=probe()
                if value in (0,1):
                    return bool(value)
            header = subprocess.check_output(
                ["/usr/bin/pmset", "-g", "batt"], text=True, timeout=1
            ).splitlines()[0]
            if "Battery Power" in header:
                return True
            if "AC Power" in header:
                return False
        elif system == "Windows":
            status = (ctypes.c_ubyte * 12)()
            if ctypes.windll.kernel32.GetSystemPowerStatus(status) and status[0] in (0, 1):
                return status[0] == 0
        elif system == "Linux":
            states = []
            for node in Path("/sys/class/power_supply").glob("*/status"):
                if node.with_name("type").read_text().strip() == "Battery":
                    states.append(node.read_text().strip())
            if "Discharging" in states:
                return True
            if states and all(s in ("Full", "Charging") for s in states):
                return False
    except (OSError, IndexError, ValueError, subprocess.SubprocessError, AttributeError):
        pass
    return None

class Monitor:
    def __init__(self, initial=False, interval=10):
        self.battery = initial
        self.deadline = 0
        self.interval = interval

    def __call__(self):
        now = time.monotonic()
        if now >= self.deadline:
            value = read()
            if value is not None:
                self.battery = value
            self.deadline = now + self.interval
        return self.battery
