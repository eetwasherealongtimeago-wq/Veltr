"""Interactive driving: input mapping, calibration, force feedback, the real-time session and its websocket."""
import math
import os
import time

import pytest

from veltr.app import devices as DV


# ------------------------------------------------------------------ mapping and force feedback (no hardware)
def test_pedal_and_steering_mapping():
    # a pedal that reads +32767 at rest and -32768 fully pressed (common on wheel bases)
    b = {"rest": 32767, "full": -32768, "deadzone": 0.0}
    assert DV.axis_value(32767, b) == 0.0 and DV.axis_value(-32768, b) == 1.0
    assert abs(DV.axis_value(0, b) - 0.5) < 0.01
    # dead band at both ends
    assert DV.axis_value(32000, {"rest": 32767, "full": -32768, "deadzone": 0.02}) == 0.0
    # steering with an off-centre potentiometer: left and right calibrated separately, left positive
    s = {"left": -30000, "centre": 1000, "right": 32000}
    assert DV.steer_value(1000, s) == 0.0
    assert DV.steer_value(-30000, s) == 1.0 and DV.steer_value(32000, s) == -1.0
    assert abs(DV.steer_value(-14500, s) - 0.5) < 1e-6


def test_read_controls_buttons_hats_and_missing_devices():
    snap = {"w": {"axes": [0, -32768, 32767], "buttons": [0, 1, 0], "hats": [4]}}
    bind = {"steer": {"device": "w", "axis": 0, "left": -32768, "centre": 0, "right": 32767},
            "throttle": {"device": "w", "axis": 1, "rest": 32767, "full": -32768, "deadzone": 0.0},
            "gear_up": {"device": "w", "button": 1, "axis": None},
            "gear_down": {"device": "w", "hat": 0, "mask": 4, "axis": None, "button": None},
            "brake": {"device": "unplugged", "axis": 0, "rest": 0, "full": 1}}
    c = DV.read_controls(snap, bind)
    assert c["steer"] == 0.0 and c["throttle"] == 1.0 and c["gear_up"] is True and c["gear_down"] is True
    assert "brake" not in c


def test_force_feedback_level():
    cfg = {"enabled": True, "gain": 1.0, "full_scale_nm": 10.0, "damping": 0.0, "friction": 0.0, "soft_lock": True,
           "min_force": 0.0, "road_detail": 0.0}
    # the model's torque passes through with the gain (a left turn self-aligns to the right: negative)
    f, clip = DV.ffb_level(-5.0, 90.0, 0.0, 450.0, cfg)
    assert abs(f + 0.5) < 1e-9 and not clip
    # beyond the car's lock a stiff spring pushes back towards it
    f2, _ = DV.ffb_level(0.0, 470.0, 0.0, 450.0, cfg)
    assert f2 < -0.9
    # clipping is reported, the level stays within the device's range
    f3, clip3 = DV.ffb_level(-30.0, 0.0, 0.0, 450.0, cfg)
    assert f3 == -1.0 and clip3
    # damping opposes the wheel's motion; invert flips the sign; disabled gives nothing
    f4, _ = DV.ffb_level(0.0, 0.0, 360.0, 450.0, {**cfg, "damping": 0.1})
    assert f4 < 0
    assert DV.ffb_level(-5.0, 0.0, 0.0, 450.0, {**cfg, "invert": True})[0] == 0.5
    assert DV.ffb_level(-5.0, 0.0, 0.0, 450.0, {**cfg, "enabled": False}) == (0.0, False)


# ------------------------------------------------------------------ SDL with a virtual wheel
@pytest.fixture()
def sdl_service(monkeypatch):
    pytest.importorskip("sdl2")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    svc = DV.DeviceService()
    if not svc.available:
        svc.close()
        pytest.skip(svc.error or "SDL unavailable")
    yield svc
    svc.close()


def test_virtual_wheel_calibration(sdl_service):
    svc = sdl_service
    idx = svc.attach_virtual("wheel", axes=4, buttons=12, hats=1)
    dev = next(d for d in svc.devices() if d["virtual"])
    assert dev["type"] == "wheel" and dev["axes"] == 4 and dev["buttons"] == 12
    # steering: turn to both locks from the centre
    svc.set_virtual(idx, axis=0, value=200)
    svc.start_calibration("steer")
    for val in (-32768, 32767, 200):
        svc.set_virtual(idx, axis=0, value=val)
    steer = svc.finish_calibration()
    assert steer["axis"] == 0 and steer["left"] == -32768 and steer["right"] == 32767 and steer["centre"] == 200
    # brake pedal on axis 2, resting at +32767
    svc.set_virtual(idx, axis=2, value=32767)
    svc.start_calibration("brake")
    svc.set_virtual(idx, axis=2, value=-32768)
    svc.set_virtual(idx, axis=2, value=32767)
    brake = svc.finish_calibration()
    assert brake["axis"] == 2 and brake["rest"] == 32767 and brake["full"] == -32768
    svc.start_calibration("gear_up")
    svc.set_virtual(idx, button=7, pressed=True)
    up = svc.finish_calibration()
    assert up["button"] == 7
    svc.set_virtual(idx, axis=0, value=-16000)
    svc.set_virtual(idx, axis=2, value=0)
    c = DV.read_controls(svc.snapshot(), {"steer": steer, "brake": brake, "gear_up": up})
    assert 0.45 < c["steer"] < 0.55 and 0.45 < c["brake"] < 0.55 and c["gear_up"] is True
    # a virtual wheel has no force feedback, and says so
    assert dev["ffb"] is False and dev["ffb_note"]


def test_calibration_without_movement_binds_nothing(sdl_service):
    sdl_service.attach_virtual("wheel", axes=2, buttons=2, hats=0)
    sdl_service.start_calibration("throttle")
    time.sleep(0.05)
    assert sdl_service.finish_calibration() is None


# ------------------------------------------------------------------ real-time session
@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from veltr.app.state import AppState
    from veltr.examples import create_example
    st = AppState(autosave=False)
    p = st.open_project(create_example("concept-gt", str(tmp_path / "projects")))
    yield st, p, next(iter(p.data["vehicles"]))
    st.shutdown()


class MockDevices:
    """Stands in for the SDL service: fixed raw values, records the force-feedback levels."""
    available = True
    error = None

    def __init__(self, raw):
        self.raw = raw
        self.forces = []

    def snapshot(self):
        return {"wheel": self.raw}

    def set_force(self, guid, level):
        self.forces.append((guid, level))


def _wait(pred, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_keyboard_session_accelerates_brakes_and_steers(project):
    from veltr.app import drive
    st, p, vid = project
    s = drive.DriveSession(p, {"vehicle": vid, "track": "oval", "mode": "human", "input": "keyboard", "gearbox": "automatic"}, st.settings)
    d = s.describe()
    assert d["vehicle"]["wheelbase"] > 2 and len(d["track"]["x"]) > 100 and any("input aids" in n for n in d["notes"])
    s.start()
    try:
        s.set_input({"keys": {"up": True}})
        assert _wait(lambda: s.frame.get("speed", 0) > 12.0, 8.0)
        f = s.frame
        assert f["gear"] >= 1 and f["throttle"] > 0.9 and 0.5 < f["rt"] < 1.5  # real time
        s.set_input({"keys": {"down": True, "left": True}})
        time.sleep(0.6)
        f2 = s.frame
        assert f2["brake"] > 0.9 and f2["steer"] > 0.01 and f2["speed"] < f["speed"]
        # the keyboard aid keeps the front tyres near their grip: well under full lock at speed
        assert f2["steer"] < math.radians(d["vehicle"]["max_steer_deg"])
        s.press("reset")
        assert _wait(lambda: s.frame.get("lap_valid") is False or s.frame.get("lap_time") is None, 2.0)
    finally:
        s.stop()


def test_wheel_session_maps_rotation_and_posts_force(project):
    from veltr.app import drive
    st, p, vid = project
    st.update_settings({"drive": {"bindings": {
        "steer": {"device": "wheel", "axis": 0, "left": -32768, "centre": 0, "right": 32767},
        "throttle": {"device": "wheel", "axis": 1, "rest": -32768, "full": 32767, "deadzone": 0.0},
        "brake": {"device": "wheel", "axis": 2, "rest": -32768, "full": 32767, "deadzone": 0.0}}}})
    # wheel turned a quarter of its travel to the left, light throttle
    mock = MockDevices({"axes": [-8192, -16384, -32768], "buttons": [0] * 10, "hats": [0]})
    s = drive.DriveSession(p, {"vehicle": vid, "track": "oval", "mode": "human", "input": "device", "gearbox": "sequential",
                               "rotation_deg": 900}, st.settings, devices=mock)
    s.start()
    try:
        assert _wait(lambda: s.frame.get("t", 0) > 1.5, 6.0)
        f = s.frame
        swa = 0.25 * 450.0
        assert abs(f["swa"] - swa) < 1.0
        lock = math.radians(s.vehicle.max_steer_deg)
        assert abs(f["steer"] - min(math.radians(swa) / s.vehicle.steering_ratio, lock)) < 0.01
        assert mock.forces and all(g == "wheel" for g, _ in mock.forces)
        assert all(-1.0 <= lv <= 1.0 for _, lv in mock.forces)
    finally:
        s.stop()
    assert mock.forces[-1][1] == 0.0  # no force once the session stops


def test_device_input_needs_a_device(project):
    from veltr.app import drive
    st, p, vid = project

    class Gone:
        available = False
        error = "SDL2 is not available"
    with pytest.raises(ValueError, match="SDL2"):
        drive.DriveSession(p, {"vehicle": vid, "mode": "human", "input": "device"}, st.settings, devices=Gone())


@pytest.mark.slow
def test_automated_lap_is_saved_and_listed(project):
    from veltr.app import drive
    st, p, vid = project
    s = drive.DriveSession(p, {"vehicle": vid, "track": "oval", "mode": "ai", "skill": "optimal", "time_scale": 25}, st.settings)
    s.start()
    try:
        assert _wait(lambda: len(s.laps) >= 1, 60.0)
    finally:
        s.stop()
    lap = s.laps[0]
    assert lap["valid"] and 20 < lap["time"] < 80 and lap["adaptation"]["status"]
    saved = drive.list_laps(p)
    assert saved and saved[0]["driver"].startswith("Optimal")
    full = drive.load_lap(p, saved[0]["id"])
    assert len(full["telemetry"]["s"]) == len(full["telemetry"]["channels"]["v"])
    ref = drive.reference_lap(p, {"lap": saved[0]["id"]})
    assert abs(ref["time"] - lap["time"]) < 1e-6 and ref["t"][0] == 0.0
    drive.delete_lap(p, saved[0]["id"])
    assert not drive.list_laps(p)


def test_drive_websocket(project):
    from fastapi.testclient import TestClient

    from veltr.app.server import create_app
    st, p, vid = project
    app = create_app(st, require_token=False)
    with TestClient(app) as c:
        with c.websocket_connect("/api/drive/ws") as ws:
            ws.send_json({"type": "start", "vehicle": vid, "track": "oval", "mode": "ai", "skill": "professional", "time_scale": 4})
            kinds, frames = [], []
            t0 = time.time()
            while time.time() - t0 < 60 and len(frames) < 20:
                m = ws.receive_json()
                kinds.append(m["type"])
                if m["type"] == "error":
                    pytest.fail(m["message"])
                if m["type"] == "ready":
                    assert m["vehicle"]["name"] and m["track"]["closed"] and len(m["track"]["x"]) > 100
                if m["type"] == "frame":
                    frames.append(m)
            assert "ready" in kinds and kinds.index("ready") < kinds.index("frame")
            assert frames[-1]["t"] > frames[0]["t"] and frames[-1]["speed"] > 0
            ws.send_json({"type": "stop"})
            while ws.receive_json()["type"] != "stopped":
                pass
        r = c.get("/api/drive/laps")
        assert r.status_code == 200 and isinstance(r.json(), list)
        assert c.get("/api/drive/laps/../../etc").status_code == 404


def test_drive_websocket_needs_the_token(project):
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from veltr.app.server import create_app
    st, _p, _vid = project
    with TestClient(create_app(st)) as c:
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/api/drive/ws") as ws:
                ws.receive_json()
        assert os.environ.get("VELTR_HOME")


def test_device_service_leaves_quit_signals_to_veltr(tmp_path):
    """SDL must not take over SIGTERM and Ctrl+C: Veltr still stops on them once the wheel service runs."""
    import signal
    import subprocess
    import sys
    import textwrap
    if not hasattr(signal, "SIGTERM") or sys.platform == "win32":
        pytest.skip("POSIX signals")
    script = tmp_path / "svc.py"
    script.write_text(textwrap.dedent("""
        import os, sys, time
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from veltr.app import devices as DV
        svc = DV.DeviceService()
        print("ready" if svc.available else "unavailable", flush=True)
        time.sleep(30)
    """))
    p = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    try:
        first = p.stdout.readline().strip()
        if first != "ready":
            pytest.skip("SDL unavailable")
        time.sleep(0.5)
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=5) != 0
    finally:
        if p.poll() is None:
            p.kill()
