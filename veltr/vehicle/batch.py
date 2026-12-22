"""Work items for automated driver testing, importable without the application (worker processes start here)."""
from __future__ import annotations

import time


def drive_job(spec: dict) -> dict:
    """One automated drive. ``spec`` holds the vehicle, road, weather, skill and run settings (all picklable)."""
    from . import driver as DR
    t0 = time.time()
    res = DR.drive(spec["vehicle"], spec["road"], spec["weather"], spec["skill"], laps=spec["laps"], seed=spec["seed"],
                   options=spec.get("options"), line=spec.get("line"), corners=spec.get("corners"), aids=spec.get("aids"),
                   tyres=spec.get("tyres", "warm"), belief=spec.get("belief"))
    return {"key": spec["key"], "result": res, "wall_s": time.time() - t0}


def verify_job(spec: dict) -> dict:
    """One verification drive (see ``evaluation.verify_drive``)."""
    from . import evaluation as E
    t0 = time.time()
    out = E.verify_drive(spec["vehicle"], spec["road"], spec["weather"], spec.get("belief"), spec["laps"], spec["seed"],
                         spec.get("aids"), spec.get("tyres", "warm"), spec.get("line"), spec.get("corners"), spec.get("options"))
    return {"key": spec["key"], "result": out, "wall_s": time.time() - t0}
