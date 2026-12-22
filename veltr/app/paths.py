"""Per-user locations: settings, cache, logs, default projects folder.

Windows: %LOCALAPPDATA%\\Veltr (data, cache) and Documents\\Veltr Projects.
Linux/macOS: $XDG_DATA_HOME/veltr (~/.local/share/veltr), $XDG_CACHE_HOME/veltr, ~/Veltr Projects.
``VELTR_HOME`` overrides the data root (useful for portable installs and tests).
"""
from __future__ import annotations

import json
import os
import sys
import threading

_lock = threading.Lock()


def data_dir() -> str:
    root = os.environ.get("VELTR_HOME")
    if not root:
        if sys.platform == "win32":
            root = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local"), "Veltr")
        elif sys.platform == "darwin":
            root = os.path.expanduser("~/Library/Application Support/Veltr")
        else:
            root = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "veltr")
    os.makedirs(root, exist_ok=True)
    return root


def cache_dir() -> str:
    if os.environ.get("VELTR_HOME"):
        d = os.path.join(data_dir(), "cache")
    elif sys.platform == "win32":
        d = os.path.join(data_dir(), "cache")
    elif sys.platform == "darwin":
        d = os.path.expanduser("~/Library/Caches/Veltr")
    else:
        d = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "veltr")
    os.makedirs(d, exist_ok=True)
    return d


def logs_dir() -> str:
    d = os.path.join(data_dir(), "logs")
    os.makedirs(d, exist_ok=True)
    return d


def default_projects_dir() -> str:
    if os.environ.get("VELTR_HOME"):
        d = os.path.join(data_dir(), "projects")
    else:
        docs = os.path.join(os.path.expanduser("~"), "Documents")
        d = os.path.join(docs if os.path.isdir(docs) else os.path.expanduser("~"), "Veltr Projects")
    os.makedirs(d, exist_ok=True)
    return d


DEFAULT_SETTINGS = {
    "projects_dir": None,  # None -> default_projects_dir()
    "recent_projects": [],
    "autosave_seconds": 60,
    "backups_kept": 10,
    "compute": {
        "threads": 0,  # 0 = all physical cores
        "max_memory_fraction": 0.75,  # refuse jobs whose estimate exceeds this share of RAM
        "heavy_jobs_in_parallel": 1,
        "light_jobs_in_parallel": 2,
        "gpu": "auto",
        "cache_max_gb": 20,
    },
    "openfoam": {"mode": "auto", "bashrc": None, "nprocs": 0},
    "calculix": {"path": None},  # None: look for ccx on PATH (and in WSL on Windows)
    "updates": {"channel": "stable", "auto_check": True, "last_check": None},
    "ui": {"theme": "dark", "level": "beginner", "units": "SI", "visual_quality": "medium", "layout": None},
    # driving simulator: input devices, calibration and force feedback (see veltr/app/devices.py)
    "drive": {
        "input": "keyboard",  # keyboard | device (wheel, pedals or controller through SDL) | gamepad (browser)
        "device_rotation_deg": 900.0,  # the wheel's rotation as set in its own driver (T300RS: up to 1080)
        "gearbox": "sequential",  # automatic | sequential | h_pattern
        "auto_clutch": True,
        "bindings": {},
        "ffb": {"enabled": True, "gain": 0.7, "full_scale_nm": 8.0, "damping": 0.08, "friction": 0.02,
                "min_force": 0.0, "soft_lock": True, "invert": False, "road_detail": 0.5},
        "gamepad": {"deadzone": 0.06, "gamma": 1.6, "speed_sensitivity": 0.5, "steer_rate_dps": 400.0},
        "keyboard": {"steer_rate_dps": 250.0, "return_rate_dps": 400.0, "pedal_rise_s": 0.15},
        "camera": "chase",
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def settings_path() -> str:
    return os.path.join(data_dir(), "settings.json")


def load_settings() -> dict:
    try:
        with open(settings_path(), encoding="utf-8") as f:
            return _merge(DEFAULT_SETTINGS, json.load(f))
    except (OSError, ValueError):
        return json.loads(json.dumps(DEFAULT_SETTINGS))


def save_settings(s: dict) -> dict:
    with _lock:
        merged = _merge(DEFAULT_SETTINGS, s)
        write_json_atomic(settings_path(), merged)
        return merged


def update_settings(patch: dict) -> dict:
    return save_settings(_merge(load_settings(), patch))


def add_recent(path: str, name: str, limit: int = 15) -> None:
    s = load_settings()
    rec = [r for r in s.get("recent_projects", []) if os.path.normcase(r["path"]) != os.path.normcase(path)]
    rec.insert(0, {"path": path, "name": name})
    s["recent_projects"] = rec[:limit]
    save_settings(s)


def write_json_atomic(path: str, data, indent: int | None = 1) -> None:
    """Write-then-rename so a crash never leaves a half-written file."""
    tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(jsonable(data), f, indent=indent, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def jsonable(o):
    """Plain-JSON copy: numpy -> Python, non-finite floats -> None, tuples -> lists, dataclasses -> dicts."""
    import math

    import numpy as np
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if o is None or isinstance(o, str):
        return o
    if hasattr(o, "to_dict"):
        return jsonable(o.to_dict())
    if hasattr(o, "__dataclass_fields__"):
        import dataclasses
        return jsonable(dataclasses.asdict(o))
    return str(o)
