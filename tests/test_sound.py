"""Engine sound loops: what file names say, the upload checks, editing and deleting loops (and their files),
and the "copy all stats" rows. The pitch analysis runs in the browser; it is checked by `npm test` in frontend/."""
import io
import os
import wave

import numpy as np
import pytest

from veltr.vehicle.sound import looks_like_audio, parse_loop_name


@pytest.mark.parametrize("name, rpm, throttle", [
    ("on_3000.wav", 3000, "on"),
    ("Engine 4500rpm decel.ogg", 4500, "off"),
    ("rpm_2500_off.wav", 2500, "off"),
    ("ext_on_4.5k.flac", 4500, "on"),
    ("loop 6000.mp3", 6000, "both"),
    ("coast_7200_44100.wav", 7200, "off"),  # a sample rate is not an engine speed
    ("power3000.wav", 3000, "on"),
    ("loop.wav", None, "both"),
    ("2000_4000.wav", None, "both"),  # two numbers: not guessed
])
def test_names(name, rpm, throttle):
    r = parse_loop_name(name)
    assert r["rpm"] == rpm and r["throttle"] == throttle


def test_idle_and_limiter_names():
    assert parse_loop_name("idle.wav")["idle"] and not parse_loop_name("idle.wav")["limiter"]
    assert parse_loop_name("Rev limiter on.wav")["limiter"]
    assert parse_loop_name("REDLINE.ogg")["limiter"]


def wav_bytes(freq=100.0, seconds=0.5, rate=22050) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    pcm = (0.4 * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return b.getvalue()


def test_audio_signatures():
    assert looks_like_audio(wav_bytes()[:16])
    assert looks_like_audio(b"OggS" + b"\0" * 12) and looks_like_audio(b"fLaC" + b"\0" * 12) and looks_like_audio(b"ID3\x04" + b"\0" * 12)
    assert looks_like_audio(b"\0\0\0\x20ftypM4A " + b"\0" * 4)
    assert not looks_like_audio(b"%PDF-1.7\n" + b"\0" * 7)
    assert not looks_like_audio(b"MZ" + b"\0" * 14)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VELTR_HOME", str(tmp_path / "home"))
    from fastapi.testclient import TestClient

    from veltr.app.server import create_app
    from veltr.app.state import AppState
    st = AppState(autosave=False)
    p = st.create_project("Sound", str(tmp_path / "projects"))
    yield TestClient(create_app(st, require_token=False)), p
    st.shutdown()


def upload(c, vid, *files):
    return c.post(f"/api/vehicles/{vid}/sounds", files=[("files", (n, b, "audio/wav")) for n, b in files])


def test_add_edit_delete_loops(client):
    c, p = client
    vid = c.post("/api/vehicles", json={"template": "coupe"}).json()["id"]
    r = upload(c, vid, ("on_2000.wav", wav_bytes(66.7)), ("off 5000rpm.wav", wav_bytes(166.7)), ("mystery.wav", wav_bytes(100)))
    assert r.status_code == 200, r.text
    snd = r.json()["sound"]
    assert snd["enabled"] and len(snd["loops"]) == 3
    a, b, m = snd["loops"]
    assert (a["rpm"], a["rpm_source"], a["throttle"]) == (2000, "name", "on")
    assert (b["rpm"], b["throttle"]) == (5000, "off")
    assert m["rpm"] is None and m["rpm_source"] is None and m["detected"] is None
    path = os.path.join(p.path, "sounds", a["file"])
    assert os.path.isfile(path)
    # the stored file is served back, byte for byte
    got = c.get(f"/api/sounds/{a['file']}")
    assert got.status_code == 200 and got.content == open(path, "rb").read()
    assert c.get("/api/sounds/..%2Fproject.json").status_code == 404

    # what the browser works out is stored, typed values are checked
    det = {"f0": 100.0, "harm": [3.0] * 24, "confidence": 0.7, "duration_s": 0.5}
    assert c.patch(f"/api/vehicles/{vid}/sounds/{m['id']}", json={"detected": det}).status_code == 200
    assert c.patch(f"/api/vehicles/{vid}/sounds/{m['id']}", json={"rpm": 10}).status_code == 400
    assert c.patch(f"/api/vehicles/{vid}/sounds/{m['id']}", json={"gain": 9}).status_code == 400
    assert c.patch(f"/api/vehicles/{vid}/sounds/{m['id']}", json={"throttle": "sideways"}).status_code == 400
    assert c.patch(f"/api/vehicles/{vid}/sounds/{m['id']}", json={"file": "x.wav"}).status_code == 400
    v = c.patch(f"/api/vehicles/{vid}/sounds/{a['id']}", json={"rpm": 2100, "rpm_source": "entered"}).json()
    assert v["sound"]["loops"][0]["rpm"] == 2100 and v["sound"]["loops"][2]["detected"]["f0"] == 100.0
    # clearing a typed value falls back to the file name
    v = c.patch(f"/api/vehicles/{vid}/sounds/{a['id']}", json={"rpm": None, "rpm_source": None}).json()
    assert (v["sound"]["loops"][0]["rpm"], v["sound"]["loops"][0]["rpm_source"]) == (2000, "name")

    # shown in "copy all stats"
    rows = c.get("/api/project/stats").json()["rows"]
    assert any(r[1] == "Engine sound loops" and r[2] == 3 for r in rows)
    vrows = c.get(f"/api/vehicles/{vid}/stats").json()["rows"]
    assert any(r[1] == "Loop speeds named or typed" and r[2] == "2000, 5000" for r in vrows)

    # a duplicated vehicle shares the files: deleting the loop from one keeps the file for the other
    dup = c.post(f"/api/entities/vehicles/{vid}/duplicate", json={}).json()["id"]
    assert c.delete(f"/api/vehicles/{vid}/sounds/{a['id']}").status_code == 200
    assert os.path.isfile(path)
    assert c.delete(f"/api/vehicles/{dup}/sounds/{a['id']}").status_code == 200
    assert not os.path.isfile(path)
    assert c.delete(f"/api/vehicles/{dup}/sounds/{a['id']}").status_code == 404
    # deleting a vehicle removes the files only it used
    left = [os.path.join(p.path, "sounds", x["file"]) for x in p.get("vehicles", vid)["sound"]["loops"]]
    assert c.delete(f"/api/entities/vehicles/{dup}").status_code == 200
    assert all(os.path.isfile(f) for f in left)
    assert c.delete(f"/api/entities/vehicles/{vid}").status_code == 200
    assert not any(os.path.isfile(f) for f in left)


def test_upload_refusals(client):
    c, _ = client
    vid = c.post("/api/vehicles", json={"template": "coupe"}).json()["id"]
    r = upload(c, vid, ("notes.txt", b"hello"))
    assert r.status_code == 400 and "not an audio file" in r.json()["detail"]
    r = upload(c, vid, ("fake.wav", b"%PDF-1.7 not audio at all"))
    assert r.status_code == 400 and "not audio" in r.json()["detail"]
    # one bad file refuses the whole upload: nothing half-added
    r = upload(c, vid, ("on_3000.wav", wav_bytes()), ("fake.mp3", b"MZ\x90\x00 an exe"))
    assert r.status_code == 400
    assert not (c.get("/api/project").json()["vehicles"][vid].get("sound") or {}).get("loops")
    assert upload(c, "v_missing", ("on_3000.wav", wav_bytes())).status_code == 404
