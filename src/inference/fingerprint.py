"""
Fingerprints for the app's caches.

Streamlit keeps cached objects in memory across redeploys. Each cache key
includes a fingerprint of what the object was built from, so a new model
file, new results or new code are picked up straight away instead of an old
object being served.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_fingerprint(path: Path) -> str:
    """MD5 of a file's content, or 'missing' if it doesn't exist."""
    return hashlib.md5(path.read_bytes()).hexdigest() if path.exists() else "missing"


def code_fingerprint(folder: Path) -> str:
    """MD5 of every Python file under a folder, so any code change gives a new value."""
    digest = hashlib.md5()
    for path in sorted(folder.rglob("*.py")):
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
