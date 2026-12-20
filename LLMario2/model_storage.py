"""Optional per-machine storage for desktop and CLI model downloads.

Keeping this preference outside the distribution lets portable installs share
a destination without imposing a particular disk name on other computers.
"""
import json
from pathlib import Path
import sys


def preference():
    if sys.platform != "darwin":
        return None
    path = Path.home() / "Library/Application Support/LLMario2/storage.json"
    try:
        info = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    volume, folder = Path(info["volume"]), Path(info["folder"])
    if not volume.is_absolute() or not folder.is_relative_to(volume):
        raise ValueError(f"Check the model storage preference in {path}.")
    return volume, folder


def default(fallback):
    config = preference()
    return config[1] if config else Path(fallback)


def initial(saved, fallback):
    if not saved:
        return default(fallback)
    config = preference()
    if config and not Path(saved).is_relative_to(config[0]):
        return config[1]
    return Path(saved)


def destination(folder):
    path = Path(folder).expanduser().resolve()
    config = preference()
    if config:
        volume, _ = config
        if not volume.is_mount():
            raise ValueError(f"Connect {volume.name} to download models.")
        if not path.is_relative_to(volume.resolve()):
            raise ValueError(f"Choose a folder on {volume.name} for model downloads.")
    return path
