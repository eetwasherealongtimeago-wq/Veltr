"""Optional numba acceleration.

All hot loops are written so they run unchanged as plain Python when numba
is not installed (slowly, but correctly). ``HAVE_NUMBA`` lets callers pick
vectorised numpy fallbacks where the pure-Python loop would be too slow.
"""
from __future__ import annotations

import os

try:  # pragma: no cover - depends on environment
    if os.environ.get("VELTR_DISABLE_NUMBA"):
        raise ImportError
    import numba as _numba

    HAVE_NUMBA = True

    def njit(*args, **kwargs):
        kwargs.setdefault("cache", True)
        kwargs.setdefault("nogil", True)
        return _numba.njit(*args, **kwargs)

    prange = _numba.prange

    def set_threads(n: int) -> None:
        _numba.set_num_threads(max(1, min(int(n), _numba.config.NUMBA_NUM_THREADS)))

    def get_threads() -> int:
        return _numba.get_num_threads()

except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def deco(f):
            return f

        return deco

    prange = range

    def set_threads(n: int) -> None:
        return None

    def get_threads() -> int:
        return 1
