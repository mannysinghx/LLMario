"""Preview and move complete Studio chat models without replacing existing files."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import model_fetch
import model_storage
import portable


def stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@dataclass(frozen=True)
class Group:
    paths: tuple
    stamps: tuple

    @property
    def size(self):
        return sum(s[2] for s in self.stamps)


def active_files(paths):
    """Include files mapped by other instances of the macOS desktop app."""
    if not paths or sys.platform != "darwin":
        return set()
    # Match by device and inode, including hard links to an open model.
    result = subprocess.run(["/usr/sbin/lsof", "-nP", "-FDi", "--", *map(str, paths)],
                            capture_output=True, text=True, timeout=15)
    if result.returncode not in (0, 1) or result.stderr:
        raise OSError("Could not check for open model files. Try again after closing other model apps.")
    found = set()
    device = None
    for line in result.stdout.splitlines():
        if line.startswith("D"):
            device = int(line[1:], 0)
        elif line.startswith("i") and device is not None:
            found.add((device, int(line[1:])))
    return found


def check(group, old, new, opened):
    for path, original in zip(group.paths, group.stamps):
        if path.resolve(strict=True) != path or not path.is_file() or stamp(path) != original:
            raise ValueError("File changed since the scan")
        if original[:2] in opened:
            raise ValueError("In use")
        target = new / path.relative_to(old)
        if target.resolve() != target or os.path.lexists(target):
            raise ValueError("Destination already exists or contains a link")


def preview(old, new, entries, current):
    old, new = model_storage.destination(old), model_storage.destination(new)
    if old == new or not old.is_dir() or not new.is_dir():
        raise ValueError("Choose two different, connected folders.")
    groups, skipped = [], []
    for entry in entries:
        path = entry.path
        if not entry.model or path.suffix.lower() != ".gguf" or not path.is_relative_to(old):
            continue
        relative = path.relative_to(old)
        if (new.is_relative_to(old) and path.is_relative_to(new)) or relative.parts[0] in ("Studio", "MLX", "ollama"):
            continue
        try:
            if str(path) == current:
                raise ValueError("Loaded in this app")
            if path.resolve(strict=True) != path or stamp(path) != entry.signature:
                raise ValueError("File changed since the scan")
            model = portable.metadata(path)
            paths = tuple(path.with_name(part["name"]) for part in model["files"])
            if paths[0] != path or len(set(paths)) != len(paths):
                raise ValueError("Invalid model parts")
            group = Group(paths, tuple(stamp(p) for p in paths))
            check(group, old, new, active_files(paths))
            groups.append(group)
        except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            skipped.append(f"{relative} — {error}")
    return groups, skipped


def relocate(source, target):
    model_fetch.publish(source, target)  # RENAME_EXCL on macOS
    if sys.platform not in ("darwin", "win32"):
        source.unlink()  # publish uses an exclusive hard link here


def move_group(group, old, new, stop):
    """Publish the first shard last. Keep a complete copy on either disk."""
    check(group, old, new, active_files(group.paths))
    targets = tuple(new / path.relative_to(old) for path in group.paths)
    targets[0].parent.mkdir(parents=True, exist_ok=True)
    if targets[0].parent.resolve() != targets[0].parent:
        raise ValueError("Destination changed")
    pairs = list(zip(group.paths, targets))
    if targets[0].parent.stat().st_dev == group.stamps[0][0]:
        moved = []
        try:
            for source, target in reversed(pairs):
                relocate(source, target)
                moved.append((source, target))
        except OSError:
            for source, target in reversed(moved):
                relocate(target, source)
            raise
        return

    copy_group(group, pairs, old, new, stop)


def copy_group(group, pairs, old, new, stop):
    directory = pairs[0][1].parent
    if shutil.disk_usage(directory).free < group.size:
        raise ValueError("Insufficient space on the destination disk")
    with tempfile.TemporaryDirectory(dir=directory, prefix=".llmario-move-") as tmp:
        staged = []
        for source, target in pairs:
            copy = Path(tmp) / target.name
            digest = hashlib.sha256()
            with source.open("rb") as src, copy.open("xb") as dst:
                while chunk := src.read(4 << 20):
                    if stop.is_set():
                        raise InterruptedError("Move cancelled")
                    digest.update(chunk)
                    dst.write(chunk)
                dst.flush()
                os.fsync(dst.fileno())
            with copy.open("rb") as saved:
                if hashlib.file_digest(saved, "sha256").digest() != digest.digest():
                    raise OSError("Copy verification failed")
            staged.append((copy, target))
        if stop.is_set():
            raise InterruptedError("Move cancelled")
        check(group, old, new, active_files(group.paths))
        published = []
        try:
            for copy, target in reversed(staged):
                relocate(copy, target)
                published.append((copy, target))
        except OSError:
            for copy, target in reversed(published):
                relocate(target, copy)
            raise
        for path, original in zip(group.paths, group.stamps):
            if stamp(path) != original:
                raise OSError("Source changed. Verified copy kept on destination.")
            path.unlink()
