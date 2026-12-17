"""Safe atomic file I/O primitives for ``cprlib`` (L1)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile


def read_bytes_file(path: str | Path) -> bytes:
    """Read raw bytes from *path*."""
    return Path(path).read_bytes()


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write *data* atomically to *path* using a sibling temp file and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        return target
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
