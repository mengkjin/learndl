"""Filesystem labels and the expected Linux Interim bind mount for a storage snapshot."""
from __future__ import annotations

__all__ = ['Mount', 'linux_mounts', 'expected_interim', 'mount_warning', 'filesystem_label']

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Mount:
    device: int
    target: Path
    root: str
    source: str
    mount_id: str


def _decode(field: str) -> str:
    return re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), field)


def linux_mounts(path: Path = Path('/proc/self/mountinfo')) -> dict[Path, Mount]:
    if sys.platform != 'linux':
        return {}
    mounts = {}
    for line in path.read_text(errors='surrogateescape').splitlines():
        before, after = line.split(' - ', 1)
        mount_id, _, device, root, target, *_ = before.split()
        major, minor = map(int, device.split(':'))
        target = Path(_decode(target))
        mounts[target] = Mount(os.makedev(major, minor), target, _decode(root),
                               _decode(after.split()[1]), mount_id)
    return mounts


def expected_interim(target: Path, fstab: Path = Path('/etc/fstab')) -> Path | None:
    if sys.platform != 'linux' or not fstab.exists():
        return None
    for line in fstab.read_text(errors='surrogateescape').splitlines():
        fields = line.split('#', 1)[0].split()
        if (len(fields) >= 4 and {'bind', 'rbind'}.intersection(fields[3].split(','))
                and Path(_decode(fields[1])) == target):
            return Path(_decode(fields[0]))
    return None


def mount_warning(target: Path, source: Path | None, mount: Mount | None) -> str:
    if source is None:
        return ''
    if mount is None:
        return 'missing'
    try:
        if target.samefile(source):
            return ''
    except OSError:
        return 'unverified'
    return 'wrong-source'


def filesystem_label(path: Path, device: int, mounts: dict[Path, Mount]) -> str:
    candidates = [m for m in mounts.values() if m.device == device]
    if candidates:
        # Prefer the filesystem mount (e.g. /home) over its bind aliases.
        best = min(candidates, key=lambda m: (m.root != '/', not path.is_relative_to(m.target),
                                             len(m.target.parts)))
        return f'{best.source} · {best.target}'
    # Non-Linux systems do not provide /proc/self/mountinfo.
    for parent in path.parents:
        if parent.stat().st_dev != device:
            break
        path = parent
    return str(path)
