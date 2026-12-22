"""Steering wheels, pedals, shifters and game controllers for the driving simulator, through SDL2.

All SDL calls run on one thread (SDL's joystick and haptic functions are not meant to be called from several threads).
The rest of the app reads the latest snapshot of every device and posts the force-feedback level; the device thread
applies it. A watchdog drops the force to zero when the driving session stops posting, so a wheel never keeps
pushing after the simulation has stopped.

Calibration does not assume an axis layout: the user moves each control and the axis that moved most is bound to it,
with its measured rest and end values. This works for any wheel (Thrustmaster T300RS, Logitech, Fanatec ...), loose
pedal sets, shifters that are separate USB devices, and game controllers.
"""
from __future__ import annotations

import ctypes
import math
import sys
import threading
import time

AXIS_CONTROLS = ("steer", "throttle", "brake", "clutch", "handbrake")
BUTTON_CONTROLS = ("gear_up", "gear_down", "g1", "g2", "g3", "g4", "g5", "g6", "g7", "gR", "reset", "handbrake_button",
                   "ignition", "pause")
CONTROL_LABELS = {"steer": "Steering", "throttle": "Throttle", "brake": "Brake", "clutch": "Clutch", "handbrake": "Handbrake",
                  "gear_up": "Shift up", "gear_down": "Shift down", "g1": "Gear 1", "g2": "Gear 2", "g3": "Gear 3",
                  "g4": "Gear 4", "g5": "Gear 5", "g6": "Gear 6", "g7": "Gear 7", "gR": "Reverse", "reset": "Back on track",
                  "handbrake_button": "Handbrake (button)", "ignition": "Restart engine", "pause": "Pause"}
THRUSTMASTER_VID = 0x044F
KNOWN_WHEELS = {  # name fragments; the rotation is only a starting value: set it to match the wheel's own driver
    "t300": {"label": "Thrustmaster T300RS", "max_rotation_deg": 1080.0},
    "t150": {"label": "Thrustmaster T150", "max_rotation_deg": 1080.0},
    "tmx": {"label": "Thrustmaster TMX", "max_rotation_deg": 900.0},
    "t248": {"label": "Thrustmaster T248", "max_rotation_deg": 900.0},
    "g29": {"label": "Logitech G29", "max_rotation_deg": 900.0},
    "g923": {"label": "Logitech G923", "max_rotation_deg": 900.0},
    "g920": {"label": "Logitech G920", "max_rotation_deg": 900.0},
}
WATCHDOG_S = 0.25


def _known(name: str) -> dict | None:
    low = name.lower()
    for k, v in KNOWN_WHEELS.items():
        if k in low:
            return v
    return None


# ---------------------------------------------------------------------- mapping (pure functions, tested without SDL)
def axis_value(raw: float, b: dict) -> float:
    """A pedal or lever binding: 0 at its measured rest value, 1 at its measured full travel (either direction)."""
    rest, full = float(b.get("rest", -32768)), float(b.get("full", 32767))
    span = full - rest
    if abs(span) < 1.0:
        return 0.0
    x = (raw - rest) / span
    dz = float(b.get("deadzone", 0.02))
    x = (x - dz) / max(1.0 - 2 * dz, 1e-6)  # a small dead band at both ends so worn pedals still reach 0 and 1
    x = min(max(x, 0.0), 1.0)
    g = float(b.get("gamma", 1.0))
    return x ** g if g != 1.0 else x


def steer_value(raw: float, b: dict) -> float:
    """The steering binding: -1 at full right, 0 at the measured centre, +1 at full left (left positive, like the
    vehicle model). Left and right are calibrated separately, so an off-centre potentiometer still reads 0 straight."""
    left, centre, right = float(b.get("left", -32768)), float(b.get("centre", 0)), float(b.get("right", 32767))
    if (raw - centre) * (left - centre) > 0:
        x = (raw - centre) / (left - centre) if left != centre else 0.0
    else:
        x = -(raw - centre) / (right - centre) if right != centre else 0.0
    dz = float(b.get("deadzone", 0.0))
    if dz > 0:
        x = math.copysign(max(abs(x) - dz, 0.0) / (1 - dz), x)
    return min(max(x, -1.0), 1.0)


def read_controls(snap: dict, bindings: dict) -> dict:
    """Controls from the device snapshot: steer (-1..1, + left), throttle, brake, clutch, handbrake (0..1) and the
    pressed state of each bound button. Unbound or missing controls are left out."""
    out: dict = {}
    for name, b in bindings.items():
        if not isinstance(b, dict):
            continue
        dev = snap.get(b.get("device"))
        if dev is None:
            continue
        if b.get("axis") is not None and name in AXIS_CONTROLS:
            ax = dev["axes"]
            i = int(b["axis"])
            if i < len(ax):
                out[name] = steer_value(ax[i], b) if name == "steer" else axis_value(ax[i], b)
        elif b.get("button") is not None:
            bt = dev["buttons"]
            i = int(b["button"])
            if i < len(bt):
                out[name] = bool(bt[i])
        elif b.get("hat") is not None:
            hats = dev["hats"]
            i = int(b["hat"])
            if i < len(hats):
                out[name] = bool(hats[i] & int(b.get("mask", 0)))
    if "handbrake_button" in out:
        out["handbrake"] = max(out.get("handbrake", 0.0), 1.0 if out.pop("handbrake_button") else 0.0)
    return out


def ffb_level(swtq_nm: float, swa_deg: float, swa_rate_dps: float, lock_swa_deg: float, cfg: dict,
              detail_nm: float = 0.0) -> tuple[float, bool]:
    """Force-feedback level (-1..1, + pushes the wheel to the left) and whether it clipped.

    ``swtq_nm`` is the vehicle model's torque about the steering axes (tyre aligning moment and caster trail), at
    the steering wheel. The gain maps ``full_scale_nm`` of that torque to the device's full force. Damping and
    friction stand in for the steering system's own losses; the soft lock is a stiff spring past the car's steering
    lock, which is narrower than the wheel's rotation on most cars."""
    if not cfg.get("enabled", True):
        return 0.0, False
    fs = max(float(cfg.get("full_scale_nm", 8.0)), 0.1)
    f = float(cfg.get("gain", 0.7)) * (swtq_nm + float(cfg.get("road_detail", 0.5)) * detail_nm) / fs
    f -= float(cfg.get("damping", 0.08)) * swa_rate_dps / 360.0
    fr = float(cfg.get("friction", 0.02))
    if fr > 0 and abs(swa_rate_dps) > 1.0:
        f -= math.copysign(fr * min(abs(swa_rate_dps) / 20.0, 1.0), swa_rate_dps)
    if cfg.get("soft_lock", True) and lock_swa_deg > 0 and abs(swa_deg) > lock_swa_deg:
        over = abs(swa_deg) - lock_swa_deg
        f -= math.copysign(min(over / 4.0, 1.0) + 0.05 * swa_rate_dps / 100.0 * (1 if swa_deg * swa_rate_dps > 0 else 0), swa_deg)
    mf = float(cfg.get("min_force", 0.0))
    if mf > 0 and abs(f) > 1e-3:
        f = math.copysign(mf + (1 - mf) * abs(f), f)
    clipped = abs(f) > 1.0
    f = min(max(f, -1.0), 1.0)
    if cfg.get("invert", False):
        f = -f
    return f, clipped


# ---------------------------------------------------------------------- calibration
class Calibration:
    """Records how every axis and button moves while the user operates one control, then picks the one that moved."""

    def __init__(self, control: str, snap: dict):
        self.control = control
        self.rest = {g: {"axes": list(d["axes"]), "buttons": list(d["buttons"]), "hats": list(d["hats"])} for g, d in snap.items()}
        self.lo = {g: list(d["axes"]) for g, d in snap.items()}
        self.hi = {g: list(d["axes"]) for g, d in snap.items()}
        self.pressed: tuple | None = None
        self.started = time.time()

    def feed(self, snap: dict):
        for g, d in snap.items():
            if g not in self.lo:
                continue
            for i, a in enumerate(d["axes"][:len(self.lo[g])]):
                self.lo[g][i] = min(self.lo[g][i], a)
                self.hi[g][i] = max(self.hi[g][i], a)
            if self.pressed is None:
                for i, (b, b0) in enumerate(zip(d["buttons"], self.rest[g]["buttons"])):
                    if b and not b0:
                        self.pressed = (g, "button", i, 0)
                        break
                for i, (h, h0) in enumerate(zip(d["hats"], self.rest[g]["hats"])):
                    if h and h != h0 and self.pressed is None:
                        self.pressed = (g, "hat", i, int(h))

    def moved(self) -> list[dict]:
        out = []
        for g in self.lo:
            for i, (lo, hi) in enumerate(zip(self.lo[g], self.hi[g])):
                if hi - lo > 2000:
                    out.append({"device": g, "axis": i, "range": hi - lo, "rest": self.rest[g]["axes"][i], "lo": lo, "hi": hi})
        return sorted(out, key=lambda x: -x["range"])

    def result(self) -> dict | None:
        c = self.control
        if c in BUTTON_CONTROLS:
            if self.pressed is None:
                return None
            g, kind, i, mask = self.pressed
            return {"device": g, "button": i, "axis": None, "hat": None} if kind == "button" else \
                   {"device": g, "hat": i, "mask": mask, "axis": None, "button": None}
        m = self.moved()
        if not m:
            return None
        best = m[0]
        rest = best["rest"]
        if c == "steer":
            # the user turned to both locks: the measured ends; the centre is where the wheel was at the start
            return {"device": best["device"], "axis": best["axis"], "button": None, "hat": None, "left": best["lo"],
                    "centre": rest, "right": best["hi"], "deadzone": 0.0}
        full = best["hi"] if abs(best["hi"] - rest) >= abs(best["lo"] - rest) else best["lo"]
        return {"device": best["device"], "axis": best["axis"], "button": None, "hat": None, "rest": rest, "full": full,
                "deadzone": 0.02, "gamma": 1.0}


# ---------------------------------------------------------------------- the SDL thread
class DeviceService:
    def __init__(self, poll_hz: float = 500.0):
        self.poll_dt = 1.0 / poll_hz
        self.available = False
        self.error: str | None = None
        self.sdl_version = ""
        self._lock = threading.Lock()
        self._snap: dict = {}
        self._info: dict = {}
        self._joys: dict = {}  # guid -> (joystick, instance id, haptic or None, effect id, effect)
        self._cmds: list = []
        self._ffb_target: tuple | None = None  # (guid, level, time posted)
        self._ffb_test: tuple | None = None  # (guid, level, until)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self.calibration: Calibration | None = None
        self._thread = threading.Thread(target=self._run, name="veltr-devices", daemon=True)
        self._thread.start()
        self._ready.wait(5.0)

    # ------------------------------------------------------------ public API (any thread)
    def devices(self) -> list[dict]:
        with self._lock:
            return [dict(v) for v in self._info.values()]

    def snapshot(self) -> dict:
        with self._lock:
            return {g: {"axes": list(d["axes"]), "buttons": list(d["buttons"]), "hats": list(d["hats"])} for g, d in self._snap.items()}

    def set_force(self, guid: str | None, level: float):
        """Posted by the driving session every few milliseconds; the watchdog zeroes the force when it stops."""
        self._ffb_target = (guid, float(level), time.time()) if guid else None

    def test_force(self, guid: str, level: float, seconds: float = 0.6):
        self._ffb_test = (guid, float(level), time.time() + seconds)

    def start_calibration(self, control: str) -> None:
        if control not in AXIS_CONTROLS and control not in BUTTON_CONTROLS:
            raise ValueError(f"unknown control {control!r}")
        self.calibration = Calibration(control, self.snapshot())

    def finish_calibration(self) -> dict | None:
        cal, self.calibration = self.calibration, None
        return cal.result() if cal else None

    def calibration_status(self) -> dict | None:
        cal = self.calibration
        if cal is None:
            return None
        res = cal.result()
        return {"control": cal.control, "moved": cal.moved()[:3], "result": res, "seconds": time.time() - cal.started}

    def attach_virtual(self, kind: str = "wheel", axes: int = 4, buttons: int = 16, hats: int = 1) -> int:
        """A virtual SDL joystick (tests and demos without hardware). Returns its device index."""
        box: dict = {}
        ev = threading.Event()
        self._cmds.append(("virtual", (kind, axes, buttons, hats), box, ev))
        ev.wait(3.0)
        if "error" in box:
            raise RuntimeError(box["error"])
        return box.get("index", -1)

    def set_virtual(self, index: int, axis: int | None = None, value: int = 0, button: int | None = None, pressed: bool = False,
                    hat: int | None = None):
        ev = threading.Event()
        self._cmds.append(("set_virtual", (index, axis, value, button, pressed, hat), {}, ev))
        ev.wait(2.0)
        time.sleep(3 * self.poll_dt)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)

    # ------------------------------------------------------------ SDL thread
    def _run(self):
        try:
            import sdl2
            self.sdl = sdl2
        except Exception as e:  # PySDL2 missing or no SDL2 library
            self.error = f"SDL2 is not available ({type(e).__name__}: {e}). Keyboard and browser gamepad input still work."
            self._ready.set()
            return
        sdl2 = self.sdl
        # devices must keep reporting while the app window is not focused
        sdl2.SDL_SetHint(sdl2.SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, b"1")
        # SDL would otherwise take over Ctrl+C and SIGTERM (turning them into its own quit event), and Veltr would
        # no longer stop on them
        sdl2.SDL_SetHint(sdl2.SDL_HINT_NO_SIGNAL_HANDLERS, b"1")
        flags = sdl2.SDL_INIT_JOYSTICK | sdl2.SDL_INIT_EVENTS
        if sdl2.SDL_Init(flags | sdl2.SDL_INIT_HAPTIC) != 0 and sdl2.SDL_Init(flags) != 0:
            self.error = "SDL could not start its joystick system: " + sdl2.SDL_GetError().decode(errors="replace")
            self._ready.set()
            return
        v = sdl2.SDL_version()
        sdl2.SDL_GetVersion(ctypes.byref(v))
        self.sdl_version = f"{v.major}.{v.minor}.{v.patch}"
        self.available = True
        for i in range(sdl2.SDL_NumJoysticks()):
            self._open(i)
        self._ready.set()
        ev = sdl2.SDL_Event()
        last_ffb = 0.0
        try:
            while not self._stop.is_set():
                while sdl2.SDL_PollEvent(ctypes.byref(ev)):
                    if ev.type == sdl2.SDL_JOYDEVICEADDED:
                        self._open(ev.jdevice.which)
                    elif ev.type == sdl2.SDL_JOYDEVICEREMOVED:
                        self._close_instance(ev.jdevice.which)
                while self._cmds:
                    self._command(*self._cmds.pop(0))
                sdl2.SDL_JoystickUpdate()
                snap = {}
                for g, (js, _iid, _h, _e, _eff) in self._joys.items():
                    snap[g] = {"axes": [sdl2.SDL_JoystickGetAxis(js, a) for a in range(sdl2.SDL_JoystickNumAxes(js))],
                               "buttons": [sdl2.SDL_JoystickGetButton(js, b) for b in range(sdl2.SDL_JoystickNumButtons(js))],
                               "hats": [sdl2.SDL_JoystickGetHat(js, h) for h in range(sdl2.SDL_JoystickNumHats(js))]}
                with self._lock:
                    self._snap = snap
                cal = self.calibration
                if cal is not None:
                    cal.feed(snap)
                now = time.time()
                if now - last_ffb >= 0.004:  # force updates at 250 Hz
                    last_ffb = now
                    self._apply_force(now)
                time.sleep(self.poll_dt)
        finally:
            for g in list(self._joys):
                self._close(g)
            sdl2.SDL_Quit()

    def _guid(self, js, idx: int) -> str:
        sdl2 = self.sdl
        buf = ctypes.create_string_buffer(64)
        sdl2.SDL_JoystickGetGUIDString(sdl2.SDL_JoystickGetGUID(js), buf, 64)
        g = buf.value.decode()
        k, out = 1, g
        while out in self._joys:  # two identical devices
            k += 1
            out = f"{g}#{k}"
        return out

    def _open(self, idx: int):
        sdl2 = self.sdl
        js = sdl2.SDL_JoystickOpen(idx)
        if not js:
            return
        iid = sdl2.SDL_JoystickInstanceID(js)
        if any(v[1] == iid for v in self._joys.values()):
            return
        g = self._guid(js, idx)
        name = (sdl2.SDL_JoystickName(js) or b"").decode(errors="replace")
        jtype = sdl2.SDL_JoystickGetType(js)
        types = {sdl2.SDL_JOYSTICK_TYPE_WHEEL: "wheel", sdl2.SDL_JOYSTICK_TYPE_GAMECONTROLLER: "gamepad",
                 sdl2.SDL_JOYSTICK_TYPE_THROTTLE: "pedals", sdl2.SDL_JOYSTICK_TYPE_FLIGHT_STICK: "joystick"}
        vid, pid = sdl2.SDL_JoystickGetVendor(js), sdl2.SDL_JoystickGetProduct(js)
        known = _known(name)
        haptic, eid, eff, ffb_note = None, -1, None, ""
        if sdl2.SDL_JoystickIsHaptic(js) == 1:
            haptic = sdl2.SDL_HapticOpenFromJoystick(js)
            if haptic:
                caps = sdl2.SDL_HapticQuery(haptic)
                if caps & sdl2.SDL_HAPTIC_CONSTANT:
                    if caps & sdl2.SDL_HAPTIC_AUTOCENTER:
                        sdl2.SDL_HapticSetAutocenter(haptic, 0)  # the force comes from the tyre model, not a spring
                    if caps & sdl2.SDL_HAPTIC_GAIN:
                        sdl2.SDL_HapticSetGain(haptic, 100)
                    eff = sdl2.SDL_HapticEffect()
                    eff.type = sdl2.SDL_HAPTIC_CONSTANT
                    eff.constant.type = sdl2.SDL_HAPTIC_CONSTANT
                    eff.constant.direction.type = sdl2.SDL_HAPTIC_CARTESIAN
                    eff.constant.direction.dir[0] = 1
                    eff.constant.length = sdl2.SDL_HAPTIC_INFINITY
                    eff.constant.level = 0
                    eid = sdl2.SDL_HapticNewEffect(haptic, ctypes.byref(eff))
                    if eid >= 0:
                        sdl2.SDL_HapticRunEffect(haptic, eid, 1)
                    else:
                        ffb_note = "the device refused a constant-force effect: " + sdl2.SDL_GetError().decode(errors="replace")
                else:
                    ffb_note = "the device has no constant-force effect (rumble only)"
            else:
                ffb_note = "force feedback could not be opened: " + sdl2.SDL_GetError().decode(errors="replace")
        else:
            ffb_note = "the device reports no force feedback through SDL"
            if sys.platform == "darwin" and jtype == sdl2.SDL_JOYSTICK_TYPE_WHEEL:
                ffb_note += " (on macOS, wheel force feedback needs a force-feedback driver from the wheel's maker)"
        self._joys[g] = (js, iid, haptic if eid >= 0 else None, eid, eff)
        info = {"guid": g, "name": name, "type": types.get(jtype, "joystick"), "vendor": vid, "product": pid,
                "axes": sdl2.SDL_JoystickNumAxes(js), "buttons": sdl2.SDL_JoystickNumButtons(js), "hats": sdl2.SDL_JoystickNumHats(js),
                "ffb": eid >= 0, "ffb_note": ffb_note if eid < 0 else "", "known": known,
                "thrustmaster": vid == THRUSTMASTER_VID, "virtual": bool(sdl2.SDL_JoystickIsVirtual(idx))}
        with self._lock:
            self._info[g] = info

    def _close_instance(self, iid: int):
        for g, v in list(self._joys.items()):
            if v[1] == iid:
                self._close(g)

    def _close(self, g: str):
        sdl2 = self.sdl
        js, _iid, haptic, eid, _eff = self._joys.pop(g)
        if haptic:
            sdl2.SDL_HapticStopAll(haptic)
            sdl2.SDL_HapticClose(haptic)
        sdl2.SDL_JoystickClose(js)
        with self._lock:
            self._info.pop(g, None)
            self._snap.pop(g, None)

    def _apply_force(self, now: float):
        sdl2 = self.sdl
        want: dict = {}
        tgt = self._ffb_target
        if tgt and now - tgt[2] < WATCHDOG_S:
            want[tgt[0]] = tgt[1]
        test = self._ffb_test
        if test:
            if now < test[2]:
                want[test[0]] = test[1]
            else:
                self._ffb_test = None
        for g, (js, _iid, haptic, eid, eff) in self._joys.items():
            if haptic is None or eff is None:
                continue
            lvl = int(round(max(-1.0, min(1.0, want.get(g, 0.0))) * 32767))
            if lvl != eff.constant.level:
                eff.constant.level = lvl
                sdl2.SDL_HapticUpdateEffect(haptic, eid, ctypes.byref(eff))

    def _command(self, kind, args, box, ev):
        sdl2 = self.sdl
        try:
            if kind == "virtual":
                k, na, nb, nh = args
                t = {"wheel": sdl2.SDL_JOYSTICK_TYPE_WHEEL, "gamepad": sdl2.SDL_JOYSTICK_TYPE_GAMECONTROLLER}.get(k, sdl2.SDL_JOYSTICK_TYPE_UNKNOWN)
                idx = sdl2.SDL_JoystickAttachVirtual(t, na, nb, nh)
                if idx < 0:
                    box["error"] = sdl2.SDL_GetError().decode(errors="replace")
                else:
                    self._open(idx)
                    box["index"] = idx
            elif kind == "set_virtual":
                index, axis, value, button, pressed, hat = args
                for g, (js, iid, *_r) in self._joys.items():
                    if self._info.get(g, {}).get("virtual") and sdl2.SDL_JoystickGetDeviceInstanceID(index) == iid:
                        if axis is not None:
                            sdl2.SDL_JoystickSetVirtualAxis(js, axis, int(value))
                        if button is not None:
                            sdl2.SDL_JoystickSetVirtualButton(js, button, 1 if pressed else 0)
                        if hat is not None:
                            sdl2.SDL_JoystickSetVirtualHat(js, hat, int(value))
        except Exception as e:  # never kill the device thread
            box["error"] = str(e)
        finally:
            ev.set()


_service: DeviceService | None = None
_service_lock = threading.Lock()


def service() -> DeviceService:
    global _service
    with _service_lock:
        if _service is None:
            _service = DeviceService()
        return _service


def shutdown_service():
    global _service
    with _service_lock:
        if _service is not None:
            _service.close()
            _service = None
