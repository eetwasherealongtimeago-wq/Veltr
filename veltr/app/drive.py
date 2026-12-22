"""Interactive driving: the transient vehicle model in real time, driven by a person or by an automated driver.

The same physics as the automated driver test runs here (``veltr.vehicle.dynamics``): 1 ms steps, advanced in
2 ms chunks against the wall clock on a background thread (the numba kernel releases the GIL, so the server stays
responsive). Inputs come from the keyboard or a browser gamepad (through the websocket) or from a wheel, pedals
and shifter through SDL (``devices.py``); force feedback is the model's steering torque. Laps are timed at the
start line, recorded on the same channels as the automated drivers' laps, and saved in the project so a person's
laps can be compared with the automated drivers' and with each other.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
import uuid

import numpy as np

from ..vehicle import driver as DR
from ..vehicle import dynamics as D
from ..vehicle import evaluation as E
from .paths import jsonable, write_json_atomic

CHUNK = 2  # physics steps per control update (2 ms)
FRAME_HZ = 60.0
MAX_BEHIND_S = 0.25  # further behind real time than this and the simulation slows down instead of catching up
GEARBOXES = ("automatic", "sequential", "h_pattern")
INPUTS = ("keyboard", "gamepad", "device")

INPUT_NOTES = {
    "keyboard": "Keyboard steering is limited to the angle that uses the front tyres' grip at the current speed and "
                "moves at a set rate; pedals ramp in and out. These are input aids, not part of the car.",
    "gamepad": "Controller steering is shaped (dead zone, curve) and, by the speed sensitivity you set, limited to the "
               "angle that uses the front tyres' grip at speed. These are input aids, not part of the car.",
    "device": "Wheel and pedals drive the model directly: the steering-wheel angle divided by the steering ratio is the "
              "road-wheel angle, up to the car's steering lock.",
}
FFB_NOTE = ("Force feedback is the model's torque about the steering axes (tyre aligning moment and caster trail) at the "
            "steering wheel, scaled by your gain. Power-steering assist, column friction and compliance are represented "
            "only by the gain, damping and friction settings.")


def drive_dir(project) -> str:
    d = os.path.join(project.path, "drive_laps")
    os.makedirs(d, exist_ok=True)
    return d


def list_laps(project) -> list[dict]:
    d = os.path.join(project.path, "drive_laps")
    out = []
    if not os.path.isdir(d):
        return out
    for f in os.listdir(d):
        if f.endswith(".json") and not f.endswith(".tel.json"):
            try:
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    out.append(json.load(fh))
            except (OSError, ValueError):
                continue
    return sorted(out, key=lambda x: x.get("created", 0), reverse=True)


def _lap_id_ok(lap_id: str) -> bool:
    return bool(lap_id) and all(c.isalnum() or c in "-_" for c in lap_id) and len(lap_id) < 80


def load_lap(project, lap_id: str, channels: bool = True) -> dict:
    if not _lap_id_ok(lap_id):
        raise ValueError("bad lap id")
    d = os.path.join(project.path, "drive_laps")
    with open(os.path.join(d, lap_id + ".json"), encoding="utf-8") as f:
        out = json.load(f)
    if channels:
        with open(os.path.join(d, lap_id + ".tel.json"), encoding="utf-8") as f:
            out["telemetry"] = json.load(f)
    return out


def delete_lap(project, lap_id: str) -> None:
    if not _lap_id_ok(lap_id):
        raise ValueError("bad lap id")
    d = os.path.join(project.path, "drive_laps")
    for suffix in (".json", ".tel.json"):
        p = os.path.join(d, lap_id + suffix)
        if os.path.exists(p):
            os.remove(p)


def run_lap(project, rid: str, case: int = 0, skill: str = "optimal", repeat: int = 0, lap: str | int = "best") -> dict:
    """One automated driver's lap from a driver-test run: the distance grid, every recorded channel and the lap time."""
    run = project.data["runs"].get(rid)
    if not run or run.get("status") not in ("done", "partial"):
        raise ValueError("the run has no results")
    cases = (run.get("summary") or {}).get("cases", [])
    if not 0 <= int(case) < len(cases):
        raise ValueError("no such test case")
    c = cases[int(case)]
    drv = c["drivers"].get(skill)
    if not drv:
        raise ValueError(f"the run has no {skill} driver")
    rep = drv["repeats"][min(int(repeat), len(drv["repeats"]) - 1)]
    with open(os.path.join(project.run_dir(run["id"]), rep["telemetry"]), encoding="utf-8") as f:
        tel = json.load(f)
    key = str(tel["best_lap"] if lap == "best" else lap)
    if key not in tel["laps"]:
        raise ValueError(f"lap {key} was not recorded")
    time_s = next(lp["time"] for lp in rep["laps"] if str(lp["lap"]) == key)
    return {"label": f"{DR.SKILLS[skill].name} driver, lap {key}", "time": time_s, "s": tel["s"], "channels": tel["laps"][key],
            "units": tel.get("units", DR.UNITS), "vehicle_name": c.get("vehicle_name"), "track": c.get("track_id"),
            "track_name": c.get("track_name"), "weather": c.get("weather"), "valid": next(lp["valid"] for lp in rep["laps"] if str(lp["lap"]) == key)}


def reference_lap(project, ref: dict | None) -> dict | None:
    """A lap to drive against: an automated driver's best lap from a driver-test run, or a saved lap. Returns the
    distance grid with the lap's elapsed time and path, or None."""
    if not ref:
        return None
    if ref.get("lap"):
        lap = load_lap(project, ref["lap"])
        tel = lap["telemetry"]
        s, ch = np.asarray(tel["s"], float), tel["channels"]
        lap_time = lap["time"]
        label = f"{lap.get('driver', 'Saved lap')}, {lap.get('vehicle_name') or ''} {lap_time:.3f} s".replace(",  ", ", ")
    else:
        rl = run_lap(project, ref.get("run"), int(ref.get("case", 0)), ref.get("skill") or "optimal")
        s, ch, lap_time, label = np.asarray(rl["s"], float), rl["channels"], rl["time"], rl["label"]
    t = np.asarray(ch["t"], float)
    t = t - t[0]
    return {"label": label, "s": s, "t": t, "x": np.asarray(ch["x"], float), "y": np.asarray(ch["y"], float),
            "v": np.asarray(ch["v"], float), "time": float(lap_time)}


class DriveSession:
    """One car on one track in real time."""

    def __init__(self, project, cfg: dict, settings: dict, devices=None):
        from .sims.vehicle import track_from, vehicle_from
        self.project = project
        self.cfg = dict(cfg)
        dset = settings.get("drive", {})
        self.dset = dset
        self.mode = cfg.get("mode", "human")
        self.input = cfg.get("input") or dset.get("input", "keyboard")
        if self.input not in INPUTS:
            raise ValueError(f"input must be one of {', '.join(INPUTS)}")
        self.gearbox = cfg.get("gearbox") or dset.get("gearbox", "sequential")
        if self.gearbox not in GEARBOXES:
            raise ValueError(f"gearbox must be one of {', '.join(GEARBOXES)}")
        self.auto_clutch = bool(cfg.get("auto_clutch", dset.get("auto_clutch", True)))
        self.devices = devices if self.input == "device" and self.mode == "human" else None
        if self.input == "device" and self.mode == "human":
            if devices is None or not devices.available:
                raise ValueError(getattr(devices, "error", None) or "no wheel or controller is available; choose keyboard input")
        self.time_scale = float(np.clip(cfg.get("time_scale", 1.0), 0.1, 50.0)) if self.mode == "ai" else 1.0
        v, vd, note = vehicle_from(project, {"vehicle": cfg.get("vehicle")}, {})
        self.vehicle, self.vd = v, vd
        self.track = track_from(project, {"track": cfg.get("track") or "handling"}, {})
        wk = cfg.get("weather", "dry")
        if wk not in D.WEATHER:
            raise ValueError(f"unknown weather {wk!r}")
        self.weather = D.Weather(kind=wk, wind_speed=float(cfg.get("wind_speed", 0.0)), wind_from_deg=float(cfg.get("wind_from_deg", 0.0)))
        self.opts = D.Options(tyre_temperature=True, roughness=cfg.get("roughness", "A") or None, kerbs=True)
        self.road = D.road_from_track(self.track, roughness=self.opts.roughness, kerbs=True)
        self.line = DR.racing_line(self.road, car_width=max(v.track_front, v.track_rear) + 0.25)
        self.corners = DR.find_corners(self.road, self.line)
        self.env = DR.envelope(v, self.weather)
        self.sim = D.VehicleSim(v, self.road, self.weather, self.opts)
        skill = cfg.get("skill") or "optimal"
        if skill not in DR.SKILLS:
            raise ValueError(f"unknown driver skill {skill!r}")
        # the automated driver: drives in "ai" mode; in "human" mode it supplies the reference speed plan
        self.drv = DR.Driver(self.sim, DR.SKILLS[skill if self.mode == "ai" else "optimal"], self.line, self.corners,
                             self.env, seed=int(cfg.get("seed", 0)))
        self.aids = {"abs": bool(cfg.get("abs", True)), "tc": bool(cfg.get("tc", False))}
        self.notes = [n for n in (note,) if n]
        if self.devices is not None and not ((dset.get("bindings") or {}).get("steer") or {}).get("device"):
            self.notes.append("No steering axis is calibrated: calibrate the wheel in the input settings.")
        self.reference = reference_lap(project, cfg.get("reference"))
        self.steer_guid = ((dset.get("bindings") or {}).get("steer") or {}).get("device")
        self.rotation = float(cfg.get("rotation_deg") or dset.get("device_rotation_deg", 900.0))
        self.ffb_cfg = dict(dset.get("ffb") or {})
        self.lock_rw = math.radians(v.max_steer_deg)
        self.ratio = max(float(v.steering_ratio), 1.0)
        self.lock_swa = math.degrees(self.lock_rw) * self.ratio
        self.a_pk_f = self.drv.a_pk[0]
        # state
        self.keys: dict = {}
        self.analog: dict = {}
        self.presses: list = []
        self.u = {"steer": 0.0, "throttle": 0.0, "brake": 0.0, "clutch": 0.0, "handbrake": 0.0}
        self.swa = 0.0
        self.swa_prev = 0.0
        self.req_gear = 1
        self.last_auto = 0.0
        self.prev_buttons: dict = {}
        self.wheel_angle = np.zeros(4)
        self.swtq_lp = 0.0
        self.ffb = 0.0
        self.ffb_clip = 0.0
        self.paused = False
        self.running = False
        self.lag_events = 0
        self.rt_factor = 1.0
        self.frame: dict = {}
        self.frame_id = 0
        self.outbox: list = []
        self.laps: list[dict] = []
        self._ai_laps: list = []
        self.best: float | None = None
        self.best_lap_curve: tuple | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._place_start()

    # ---------------------------------------------------------------- set-up
    def _place_start(self):
        L = self.road.length
        s0 = (L - 150.0) if self.road.closed else 0.0
        i0 = self.drv.station(s0)
        manual = self.mode == "human" and self.gearbox == "h_pattern" and not self.auto_clutch
        g0 = 0 if manual else 1
        self.sim.reset(s=s0, n=float(self.line.n[i0]), speed=0.0, gear=g0)
        self.req_gear = g0
        if self.cfg.get("tyres", "warm") == "warm":
            for w in range(4):
                tp = self.sim.TF if w < 2 else self.sim.TR
                self.sim.S[D.S_TT + w] = max(float(tp[D.TP_TOPT]) - 5.0, float(self.sim.S[D.S_TT + w]))
        self.drv.replan()
        self.lap_t0: float | None = None if self.road.closed else 0.0
        self.seen_laps = int(self.sim.S[D.S_LAPS])
        self.rows: list = []
        self.lap_valid = True
        self.lap_invalid_reason = ""
        self.lap_incidents = 0
        self.ev0 = len(self.drv.events)
        self.inc0 = self.drv.incidents

    def _terrain(self) -> dict | None:
        """The ground grid of a real track, for the view only."""
        path = self.track.meta.get("terrain_file")
        if not path:
            return None
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return {k: d[k] for k in ("x0", "y0", "dx", "nx", "ny", "z_dm")}

    def describe(self) -> dict:
        r, v = self.road, self.vehicle
        every = max(1, len(r.table) // 3000)
        geo = r.geometry(every, self.opts.kerb_width)
        ref = None
        if self.reference:
            k = max(1, len(self.reference["s"]) // 2000)
            ref = {"label": self.reference["label"], "time": self.reference["time"],
                   **{c: self.reference[c][::k] for c in ("s", "t", "x", "y")}}
        tf = v.tire_front
        return {"track": {**geo, "half_width": r.half_width, "kerb_width": self.opts.kerb_width, "kerb_height": self.opts.kerb_height,
                          "line_n": self.line.n[::every], "sections": r.meta.get("sections") or [], "terrain": self._terrain()},
                "corners": self.corners, "reference": ref, "mode": self.mode, "input": self.input, "gearbox": self.gearbox,
                "auto_clutch": self.auto_clutch, "skill": self.drv.skill.name, "aids": self.aids,
                "weather": {"kind": self.weather.kind, **{k: x for k, x in self.weather.spec().items() if isinstance(x, (int, float, str))}},
                "vehicle": {"id": self.vd.get("id"), "name": self.vd.get("name"), "source_model": self.vd.get("source_model"),
                            "wheelbase": v.wheelbase, "track_front": v.track_front, "track_rear": v.track_rear,
                            "weight_front": v.weight_front, "cg_height": v.cg_height, "wheel_radius": v.wheel_radius(),
                            "tyre_width": float(getattr(tf, "width", 0.0) or 0.0) or 0.225, "mass": v.mass,
                            "max_steer_deg": v.max_steer_deg, "steering_ratio": v.steering_ratio,
                            "redline": float(v.powertrain.unit.redline_rpm), "idle": float(getattr(v.powertrain.unit, "idle_rpm", 0.0)),
                            "gears": len(v.powertrain.gear_ratios), "driven": v.powertrain.driven_axle,
                            "tyre_window": {"front": [float(self.sim.TF[D.TP_TOPT]), float(self.sim.TF[D.TP_TWIN])],
                                            "rear": [float(self.sim.TR[D.TP_TOPT]), float(self.sim.TR[D.TP_TWIN])]},
                            "electric": bool(self.sim.P[D.P_EV] > 0.5)},
                "rotation_deg": self.rotation, "lock_swa_deg": self.lock_swa,
                "notes": self.notes + [INPUT_NOTES[self.input] if self.mode == "human" else
                                       f"The {self.drv.skill.name.lower()} automated driver is driving and learning the car."]
                         + ([FFB_NOTE] if self.input == "device" and self.mode == "human" else []),
                "limitations": list(D.LIMITATIONS) + [f"Track {k}: {v}" for k, v in (self.track.meta.get("accuracy") or {}).items()]
                + list(self.track.meta.get("attribution") or [])}

    # ---------------------------------------------------------------- inputs (from the websocket thread)
    def set_input(self, msg: dict):
        with self._lock:
            if "keys" in msg:
                self.keys = {k: bool(x) for k, x in (msg.get("keys") or {}).items()}
            if "analog" in msg:
                self.analog = {k: float(x) for k, x in (msg.get("analog") or {}).items() if isinstance(x, (int, float))}

    def press(self, key: str):
        with self._lock:
            self.presses.append(key)

    def command(self, cmd: str, msg: dict | None = None):
        if cmd == "pause":
            self.paused = True
        elif cmd == "resume":
            self.paused = False
        elif cmd == "reset":
            self.press("reset")
        elif cmd == "restart":
            with self._lock:
                self.presses.append("restart")

    # ---------------------------------------------------------------- thread
    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, name="veltr-drive", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self.devices is not None:
            self.devices.set_force(self.steer_guid, 0.0)
        self.running = False

    def drain(self) -> list:
        with self._lock:
            out, self.outbox = self.outbox, []
        return out

    def _emit(self, msg: dict):
        with self._lock:
            self.outbox.append(msg)

    def _run(self):
        sim = self.sim
        dt = sim.dt
        nctrl = max(int(round(self.drv.dt / dt)), 1)
        wall0 = time.perf_counter()
        sim0 = sim.t
        next_frame = 0.0
        rt_wall, rt_sim = wall0, sim0
        k = 0
        ai_u = {"steer": 0.0, "throttle": 0.0, "brake": 0.0, "gear": 1}
        try:
            while not self._stop.is_set():
                now = time.perf_counter()
                if self.paused:
                    wall0, sim0 = now, sim.t
                    rt_wall, rt_sim = now, sim.t
                    if self.devices is not None:
                        self.devices.set_force(self.steer_guid, 0.0)
                    self._make_frame()
                    time.sleep(0.01)
                    continue
                target = sim0 + (now - wall0) * self.time_scale
                behind = target - sim.t
                if behind > MAX_BEHIND_S * self.time_scale:  # the computer cannot keep up (or the thread was starved): slow down
                    self.lag_events += 1
                    wall0, sim0 = now, sim.t
                    continue
                if now >= next_frame:
                    next_frame = now + 1.0 / FRAME_HZ
                    if now - rt_wall >= 1.0:  # achieved speed against the wall clock, over the last second
                        self.rt_factor = (sim.t - rt_sim) / (now - rt_wall)
                        rt_wall, rt_sim = now, sim.t
                    self._make_frame()
                if behind < CHUNK * dt:
                    time.sleep(0.0007)
                    continue
                # one control chunk
                if self.mode == "ai":
                    if k % (nctrl // CHUNK or 1) == 0:
                        ai_u = self.drv.control()
                    u = {**ai_u, "auto_clutch": 1, "rev_match": 1 if self.drv.skill.rev_match else 0,
                         "abs": int(self.aids["abs"]), "tc": int(self.aids["tc"]), "h_pattern": 0}
                    self._handle_presses_ai()
                else:
                    u = self._human(CHUNK * dt)
                sim.step(CHUNK, **u)
                k += 1
                self.wheel_angle = (self.wheel_angle + sim.S[D.S_W:D.S_W + 4] * CHUNK * dt) % (2 * math.pi)
                if self.mode == "human" and self.devices is not None:
                    self._force(CHUNK * dt)
                self._lap_logic(u, k)
        except Exception as e:  # report and stop; never leave the wheel pushing
            import traceback
            self._emit({"type": "error", "message": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]})
        finally:
            if self.devices is not None:
                self.devices.set_force(self.steer_guid, 0.0)
            self.running = False

    # ---------------------------------------------------------------- human driving
    def _delta_limit(self, v: float) -> float:
        """The road-wheel angle that uses the front tyres' grip at speed ``v`` (keyboard and controller aid)."""
        if v < 3.0:
            return self.lock_rw
        ay = float(np.interp(v, self.env.v, self.env.ay))
        return min(self.lock_rw, math.atan(self.vehicle.wheelbase * ay / (v * v)) + 1.3 * self.a_pk_f)

    def _human(self, dt: float) -> dict:
        sim = self.sim
        v = sim.speed
        with self._lock:
            keys, analog, presses = dict(self.keys), dict(self.analog), self.presses
            self.presses = []
        dev: dict = {}
        if self.input == "device" and self.devices is not None:
            from .devices import read_controls
            dev = read_controls(self.devices.snapshot(), self.dset.get("bindings") or {})
            # button edges from the wheel or shifter
            for b in ("gear_up", "gear_down", "reset", "ignition", "pause"):
                if dev.get(b) and not self.prev_buttons.get(b):
                    presses.append(b)
            self.prev_buttons = {k: x for k, x in dev.items() if isinstance(x, bool)}
        u = self.u
        self.swa_prev = self.swa
        if self.input == "device":
            self.swa = dev.get("steer", 0.0) * self.rotation / 2.0
            u["steer"] = float(np.clip(math.radians(self.swa) / self.ratio, -self.lock_rw, self.lock_rw))
            u["throttle"] = dev.get("throttle", 0.0)
            u["brake"] = dev.get("brake", 0.0)
            u["clutch"] = dev.get("clutch", 0.0)
            u["handbrake"] = dev.get("handbrake", 0.0)
        elif self.input == "gamepad":
            gp = self.dset.get("gamepad") or {}
            x = float(analog.get("steer", 0.0))
            dz, gam = float(gp.get("deadzone", 0.06)), float(gp.get("gamma", 1.6))
            x = math.copysign((max(abs(x) - dz, 0.0) / (1 - dz)) ** gam, x)
            ss = float(gp.get("speed_sensitivity", 0.5))
            lim = (1 - ss) * self.lock_rw + ss * self._delta_limit(v)
            rate = math.radians(float(gp.get("steer_rate_dps", 400.0))) / self.ratio
            u["steer"] += float(np.clip(x * lim - u["steer"], -rate * dt, rate * dt))
            for c in ("throttle", "brake", "clutch", "handbrake"):
                u[c] = float(np.clip(analog.get(c, 0.0), 0.0, 1.0))
            self.swa = math.degrees(u["steer"]) * self.ratio
        else:
            kb = self.dset.get("keyboard") or {}
            want = (1.0 if keys.get("left") else 0.0) - (1.0 if keys.get("right") else 0.0)
            lim = self._delta_limit(v)
            rate = math.radians(float(kb.get("steer_rate_dps", 250.0) if want else kb.get("return_rate_dps", 400.0))) / self.ratio
            u["steer"] += float(np.clip(want * lim - u["steer"], -rate * dt, rate * dt))
            rise = max(float(kb.get("pedal_rise_s", 0.15)), 0.02)
            for c, key in (("throttle", "up"), ("brake", "down"), ("clutch", "clutch"), ("handbrake", "handbrake")):
                tgt = 1.0 if keys.get(key) else 0.0
                r = dt / rise if tgt > u[c] else 2 * dt / rise
                u[c] += float(np.clip(tgt - u[c], -r, r))
            self.swa = math.degrees(u["steer"]) * self.ratio
        # gears
        ng = int(sim.P[D.P_NGEAR])
        for p in presses:
            if p == "gear_up":
                if self.gearbox == "automatic":
                    self.req_gear = 1 if self.req_gear <= 0 and v < 1.0 else self.req_gear
                else:
                    self.req_gear = min(max(self.req_gear, sim.gear) + 1, ng) if self.req_gear != -1 else 0
            elif p == "gear_down":
                if self.gearbox == "automatic":
                    self.req_gear = -1 if v < 1.0 else self.req_gear
                else:
                    g = min(self.req_gear, sim.gear) if self.req_gear > 0 else self.req_gear
                    if g > 1:
                        self.req_gear = g - 1
                    elif v < 1.0:  # 1 -> neutral -> reverse only at a standstill
                        self.req_gear = max(g - 1, -1)
            elif p == "reset":
                self._recover()
            elif p == "restart":
                self._place_start()
                self.u = {"steer": 0.0, "throttle": 0.0, "brake": 0.0, "clutch": 0.0, "handbrake": 0.0}
                u = self.u
            elif p == "pause":
                self.paused = not self.paused
        if self.gearbox == "h_pattern":
            sel = [g for g in range(1, 8) if dev.get(f"g{g}") or keys.get(f"g{g}")]
            self.req_gear = -1 if (dev.get("gR") or keys.get("gR")) else (sel[0] if sel else 0)
        elif self.gearbox == "automatic" and self.req_gear > 0 and sim.t - self.last_auto > 0.1:
            self.last_auto = sim.t
            self.req_gear = sim.auto_gear(u["throttle"], u["brake"])
        return {"steer": u["steer"], "throttle": u["throttle"], "brake": u["brake"], "clutch": u["clutch"],
                "handbrake": u["handbrake"], "gear": self.req_gear,
                "auto_clutch": 1 if (self.auto_clutch or self.gearbox == "automatic") else 0,
                "rev_match": 1 if (self.auto_clutch and self.gearbox != "h_pattern") else 0,
                "abs": int(self.aids["abs"]), "tc": int(self.aids["tc"]), "h_pattern": 1 if self.gearbox == "h_pattern" else 0}

    def _handle_presses_ai(self):
        with self._lock:
            presses, self.presses = self.presses, []
        for p in presses:
            if p == "restart":
                self._place_start()
            elif p == "pause":
                self.paused = not self.paused

    def _recover(self):
        """Put the car back on the track, stopped, where it left it (the lap no longer counts)."""
        i = self.drv.station(float(self.sim.S[D.S_S]))
        self.sim.place(float(self.road.table[i, D.T_S]), float(self.line.n[i]), 0.0, gear=1)
        self.req_gear = 1 if not (self.gearbox == "h_pattern" and not self.auto_clutch) else 0
        self._invalidate("car put back on track")

    def _invalidate(self, why: str):
        if self.lap_valid:
            self.lap_valid = False
            self.lap_invalid_reason = why

    def _force(self, dt: float):
        from .devices import ffb_level
        O = self.sim.OUT
        swtq = float(O[D.O_SWTQ])
        a = dt / (dt + 1.0 / (2 * math.pi * 8.0))
        self.swtq_lp += a * (swtq - self.swtq_lp)
        rate = (self.swa - self.swa_prev) / dt
        lvl, clip = ffb_level(swtq, self.swa, rate, self.lock_swa, self.ffb_cfg, detail_nm=swtq - self.swtq_lp)
        self.ffb = lvl
        self.ffb_clip = 0.98 * self.ffb_clip + 0.02 * (1.0 if clip else 0.0)
        self.devices.set_force(self.steer_guid, lvl)

    # ---------------------------------------------------------------- laps
    def _lap_logic(self, u: dict, k: int):
        sim, road = self.sim, self.road
        S, O = sim.S, sim.OUT
        L = road.length
        s_now = float(S[D.S_S]) % L if road.closed else float(S[D.S_S])
        if self.mode == "human":
            if all(O[D.O_SURF + i] == D.SURF_GRASS for i in range(4)):
                self._invalidate("all four wheels off the track")
            if S[D.S_SPIN] > 0.5:
                S[D.S_SPIN] = 0.0
                self.lap_incidents += 1
                self._invalidate("spin")
                self._emit({"type": "incident", "kind": "spin", "s": s_now, "t": sim.t})
        done, lap_time = False, 0.0
        if road.closed:
            nl = int(S[D.S_LAPS])
            if nl > self.seen_laps:
                self.seen_laps = nl
                cross = float(S[D.S_LAPT])
                if self.lap_t0 is not None and self.rows:
                    done, lap_time = True, cross - self.lap_t0
                else:
                    self.lap_t0 = cross
                    self.rows = []
                    self.lap_valid = True
                    self.lap_incidents = 0
        elif s_now >= L - 3.0:
            done, lap_time = True, sim.t - self.lap_t0
        if done:
            self._finish_lap(lap_time)
            self.rows = []
            self.lap_valid = True
            self.lap_invalid_reason = ""
            self.lap_incidents = 0
            self.ev0 = len(self.drv.events)
            self.inc0 = self.drv.incidents
            if self.mode == "ai":
                self.drv.new_lap()
            if road.closed:
                self.lap_t0 = float(S[D.S_LAPT])
            else:
                sim.place(0.0, float(self.line.n[0]), 0.0, gear=1)
                self.req_gear = 1
                self.lap_t0 = sim.t
        if self.lap_t0 is not None and k % 5 == 0:  # every 10 ms
            self.rows.append([s_now] + DR._sample(self.drv, u))

    def _finish_lap(self, lap_time: float):
        if len(self.rows) < 20:
            return
        if self.mode == "ai":
            inc = self.drv.incidents - self.inc0
            valid = inc == 0
            mistakes = [e for e in self.drv.events[self.ev0:] if e["kind"] == "mistake"]
            belief = self.drv.belief.summary()
        else:
            inc, valid, mistakes, belief = self.lap_incidents, self.lap_valid, [], {}
        grid, data = DR._resample(self.rows, self.road.length, self.road.closed, 2.0)
        n = len(self.laps) + 1
        lap = DR.LapRecord(n, float(lap_time), valid, inc, mistakes, belief, self.sim.t, grid, data, [])
        try:
            meas = E.lap_measures(lap, self.vehicle, self.road, self.drv.zone, self.drv.phase)
        except Exception:  # measures are extra information; a lap is never lost for them
            meas = {}
        summary = {"lap": n, "time": float(lap_time), "valid": valid, "invalid_reason": "" if valid else self.lap_invalid_reason,
                   "incidents": inc, "mistakes": [m.get("mistake") for m in mistakes], "belief": belief,
                   "measures": {k: meas[k] for k in ("max_lat_g", "max_decel_g", "v_max_kmh", "beta_max", "rear_slide_s",
                                                    "lock_front_share", "lock_rear_share", "abs_share", "wheelspin_share",
                                                    "tyre_mean_c", "limiter_share") if k in meas}}
        if valid and (self.best is None or lap_time < self.best):
            self.best = float(lap_time)
            self.best_lap_curve = (grid.copy(), np.asarray(data["t"], float) - float(data["t"][0]))
        if self.mode == "ai":
            res = DR.DriveResult(self.drv.skill, self._ai_laps + [lap], [], self.drv.belief, self.corners,
                                 self.line, self.road.length, self.road.closed, 0.0, self.sim.t)
            summary["adaptation"] = DR.adaptation(res)
            self._ai_laps.append(lap)
        saved = None
        if self.cfg.get("save_laps", True):
            saved = self._save(summary, lap)
        summary["id"] = saved
        self.laps.append(summary)
        self._emit({"type": "lap", **summary, "best": self.best})

    def _save(self, summary: dict, lap: DR.LapRecord) -> str | None:
        try:
            lid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            d = drive_dir(self.project)
            meta = {"id": lid, "created": time.time(), "driver": "You" if self.mode == "human" else f"{self.drv.skill.name} (automated)",
                    "mode": self.mode, "skill": self.drv.skill.name if self.mode == "ai" else None,
                    "input": self.input if self.mode == "human" else None, "gearbox": self.gearbox, "aids": self.aids,
                    "vehicle": self.vd.get("id"), "vehicle_name": self.vd.get("name"), "track": self.cfg.get("track") or "handling",
                    "track_name": self.track.name, "weather": self.weather.kind, "road_length": self.road.length, **summary}
            write_json_atomic(os.path.join(d, lid + ".tel.json"),
                              jsonable({"s": lap.s, "units": DR.UNITS, "channels": {k: np.round(v, 4) for k, v in lap.data.items()}}), indent=None)
            write_json_atomic(os.path.join(d, lid + ".json"), jsonable(meta))
            return lid
        except OSError as e:
            self.notes.append(f"Lap not saved: {e}")
            return None

    # ---------------------------------------------------------------- frames
    def _make_frame(self):
        sim, road = self.sim, self.road
        S, O = sim.S, sim.OUT
        L = road.length
        s = float(S[D.S_S]) % L if road.closed else float(S[D.S_S])
        i = road.station(s)
        row = road.table[i]
        cur = (sim.t - self.lap_t0) if self.lap_t0 is not None else None
        delta = None
        ref = self.reference
        if cur is not None:
            if ref is not None:
                delta = cur - float(np.interp(s, ref["s"], ref["t"]))
            elif self.best_lap_curve is not None:
                delta = cur - float(np.interp(s, *self.best_lap_curve))
        f = {"type": "frame", "t": sim.t, "x": float(S[D.S_X]), "y": float(S[D.S_Y]), "z": float(row[D.T_Z]),
             "psi": float(S[D.S_PSI]), "roll": float(S[D.S_PHI]), "pitch": float(S[D.S_TH]), "heave": float(S[D.S_Z]),
             "bank": float(row[D.T_BK]), "grade": float(row[D.T_GR]), "s": s, "n": float(S[D.S_N]),
             "speed": float(O[D.O_V]), "rpm": float(O[D.O_RPM]), "gear": int(S[D.S_GEAR]), "req_gear": int(self.req_gear),
             "steer": float(O[D.O_STEER]), "swa": float(self.swa if self.mode == "human" else math.degrees(O[D.O_STEER]) * self.ratio),
             "throttle": float(O[D.O_THR]), "brake": float(O[D.O_BRK]), "clutch": float(O[D.O_CLUTCH]),
             "ax": float(O[D.O_AX]), "ay": float(O[D.O_AY]), "beta": float(O[D.O_BETA]), "r": float(S[D.S_R]),
             "wheel_angle": self.wheel_angle.tolist(), "zu": S[D.S_ZU:D.S_ZU + 4].tolist(),
             "tyre_c": O[D.O_TT:D.O_TT + 4].tolist(), "surface": O[D.O_SURF:D.O_SURF + 4].tolist(),
             "fz": O[D.O_FZ:D.O_FZ + 4].tolist(), "slip": np.degrees(O[D.O_ALPHA:D.O_ALPHA + 4]).tolist(),
             "kappa": O[D.O_KAPPA:D.O_KAPPA + 4].tolist(),
             "abs": bool(O[D.O_ABSACT] > 0.5), "tc": bool(O[D.O_TCACT] > 0.5), "limiter": bool(O[D.O_LIMIT] > 0.5),
             "grind": bool(O[D.O_GRIND] > 0.5), "stalled": bool(O[D.O_STALL] > 0.5),
             "swtq": float(O[D.O_SWTQ]), "ffb": self.ffb, "ffb_clip": self.ffb_clip,
             "lap": len(self.laps) + 1, "lap_time": cur, "lap_valid": self.lap_valid, "invalid_reason": self.lap_invalid_reason,
             "last": self.laps[-1]["time"] if self.laps else None, "best": self.best, "delta": delta,
             "target_v": float(self.drv.plan[self.drv.station(s)]), "paused": self.paused, "rt": self.rt_factor,
             "lag": self.lag_events}
        if self.mode == "ai":
            f["incident"] = self.drv.incident_until > 0
            f["mistake"] = self.drv.mistake["kind"] if self.drv.mistake else None
        self.frame = f
        self.frame_id += 1


# ---------------------------------------------------------------------- websocket
async def serve(ws, st):
    """The /api/drive/ws protocol. Client -> server: start, input, press, cmd, stop. Server -> client: status,
    ready, frame (60 per second), lap, incident, error."""
    from fastapi import WebSocketDisconnect
    loop = asyncio.get_running_loop()
    box: dict = {"session": None}

    async def send(msg):
        await ws.send_text(json.dumps(jsonable(msg)))

    async def pump():
        last = -1
        while True:
            await asyncio.sleep(1.0 / FRAME_HZ)
            sess = box["session"]
            if sess is None:
                continue
            for m in sess.drain():
                await send(m)
            if sess.frame_id != last and sess.frame:
                last = sess.frame_id
                await ws.send_text(json.dumps(sess.frame))

    task = asyncio.create_task(pump())
    try:
        while True:
            msg = await ws.receive_json()
            t = msg.get("type")
            sess = box["session"]
            if t == "start":
                if sess is not None:
                    box["session"] = None
                    await loop.run_in_executor(None, sess.stop)
                if st.project is None:
                    await send({"type": "error", "message": "open a project first"})
                    continue
                await send({"type": "status", "message": "Preparing the car and the track"})
                try:
                    devs = None
                    if (msg.get("input") or st.settings.get("drive", {}).get("input")) == "device":
                        from .devices import service
                        devs = await loop.run_in_executor(None, service)
                    sess = await loop.run_in_executor(None, lambda: DriveSession(st.project, msg, st.settings, devs))
                    # the first step compiles the physics kernel when its cache is cold (about ten seconds once)
                    await send({"type": "status", "message": "Starting the physics"})
                    await loop.run_in_executor(None, lambda: sess.sim.step(0))
                except Exception as e:
                    await send({"type": "error", "message": str(e)})
                    continue
                await send({"type": "ready", **sess.describe()})
                sess.start()
                box["session"] = sess
            elif sess is None:
                continue
            elif t == "input":
                sess.set_input(msg)
            elif t == "press":
                sess.press(str(msg.get("key")))
            elif t == "cmd":
                sess.command(str(msg.get("cmd")), msg)
            elif t == "stop":
                box["session"] = None
                await loop.run_in_executor(None, sess.stop)
                await send({"type": "stopped", "laps": sess.laps})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        task.cancel()
        sess = box["session"]
        if sess is not None:
            sess.stop()
