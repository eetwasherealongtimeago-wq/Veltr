"""Content-addressed result cache.

The key is a hash of everything that determines a result: simulation type,
solver version, normalised parameters and the content hashes of the input
geometry/materials. Changing any input changes the key, so invalidation is
automatic; nothing stale can ever be returned. Entries are evicted least
recently used when the cache exceeds its size limit.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time

from .paths import cache_dir, jsonable, write_json_atomic


def make_key(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(jsonable(p), sort_keys=True, separators=(",", ":")).encode())
        h.update(b"\x00")
    return h.hexdigest()


class ResultCache:
    def __init__(self, root: str | None = None, max_bytes: float = 20e9):
        self.root = root or os.path.join(cache_dir(), "results")
        self.max_bytes = max_bytes
        os.makedirs(self.root, exist_ok=True)
        self._lock = threading.Lock()

    def _dir(self, key: str) -> str:
        return os.path.join(self.root, key[:2], key)

    def get(self, key: str) -> str | None:
        """Directory holding the cached files (``result.json`` + arrays), or None."""
        d = self._dir(key)
        if os.path.exists(os.path.join(d, "result.json")):
            try:
                os.utime(d)  # LRU bookkeeping
            except OSError:
                pass
            return d
        return None

    def put(self, key: str, src_dir: str, files: list[str], result: dict) -> str | None:
        """Copy result files from a finished run directory into the cache."""
        d = self._dir(key)
        tmp = d + f".tmp{os.getpid()}"
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp, exist_ok=True)
            for f in files:
                src = os.path.join(src_dir, f)
                if os.path.isfile(src):
                    os.makedirs(os.path.dirname(os.path.join(tmp, f)) or tmp, exist_ok=True)
                    shutil.copy2(src, os.path.join(tmp, f))
            write_json_atomic(os.path.join(tmp, "result.json"), {"key": key, "time": time.time(), "files": files, "result": result})
            with self._lock:
                shutil.rmtree(d, ignore_errors=True)
                os.makedirs(os.path.dirname(d), exist_ok=True)
                os.replace(tmp, d)
            self.evict()
            return d
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            return None

    def restore(self, key: str, dest_dir: str) -> dict | None:
        d = self.get(key)
        if not d:
            return None
        with open(os.path.join(d, "result.json"), encoding="utf-8") as f:
            meta = json.load(f)
        os.makedirs(dest_dir, exist_ok=True)
        for fn in meta["files"]:
            src = os.path.join(d, fn)
            if os.path.isfile(src):
                os.makedirs(os.path.dirname(os.path.join(dest_dir, fn)) or dest_dir, exist_ok=True)
                shutil.copy2(src, os.path.join(dest_dir, fn))
        return meta["result"]

    def entries(self) -> list[tuple[float, int, str]]:
        out = []
        for sub in os.listdir(self.root):
            sd = os.path.join(self.root, sub)
            if not os.path.isdir(sd):
                continue
            for key in os.listdir(sd):
                d = os.path.join(sd, key)
                if ".tmp" in key or not os.path.isdir(d):
                    continue
                size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
                out.append((os.path.getmtime(d), size, d))
        return out

    def usage(self) -> dict:
        e = self.entries()
        return {"entries": len(e), "bytes": sum(s for _, s, _ in e), "max_bytes": self.max_bytes, "root": self.root}

    def evict(self) -> int:
        with self._lock:
            e = sorted(self.entries())
            total = sum(s for _, s, _ in e)
            n = 0
            while e and total > self.max_bytes:
                _, s, d = e.pop(0)
                shutil.rmtree(d, ignore_errors=True)
                total -= s
                n += 1
            return n

    def clear(self) -> None:
        with self._lock:
            shutil.rmtree(self.root, ignore_errors=True)
            os.makedirs(self.root, exist_ok=True)
