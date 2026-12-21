"""Engine sound loops: what a loop's file name says about it.

Engine sound is built the way driving games do it: a set of short recordings of the engine held at steady
speeds ("loops"), each played on repeat, pitched to the current engine speed and cross-faded with its
neighbours. Loop packs usually name the speed and the load in the file name ("on_3000.wav",
"Engine 4500rpm decel.ogg", "idle.wav", "limiter.wav"). This module reads that. When a name has no speed,
the browser estimates it from the recording's pitch (the firing frequency is rpm / 60 x cylinders / 2 for a
four-stroke engine) and the user can always type the value.
"""
from __future__ import annotations

import re

AUDIO_EXT = (".wav", ".mp3", ".ogg", ".oga", ".flac", ".m4a", ".aac", ".webm", ".opus")
MAX_BYTES = 60 * 1024 * 1024

_ON = {"on", "onload", "load", "loaded", "power", "accel", "acc", "throttle", "pull", "drive"}
_OFF = {"off", "offload", "decel", "dec", "coast", "coasting", "overrun", "lift", "engbrake", "noload"}
_IDLE = {"idle", "idling", "tickover"}
_LIMIT = {"limiter", "limit", "redline", "revlimit", "revlimiter", "cut"}
_NOISE_NUMBERS = {8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000}


def _tokens(name: str) -> list[str]:
    base = re.sub(r"\.[a-z0-9]{2,5}$", "", name.lower())
    base = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", base)  # on3000 -> on 3000, 3000rpm -> 3000 rpm
    return [t for t in re.split(r"[^a-z0-9.]+", base) if t]


def parse_loop_name(name: str) -> dict:
    """{"rpm": float | None, "throttle": "on" | "off" | "both", "idle": bool, "limiter": bool, "rpm_hint": str}."""
    toks = _tokens(name)
    joined = "".join(toks)
    out = {"rpm": None, "throttle": "both", "idle": any(t in _IDLE for t in toks), "limiter": any(t in _LIMIT for t in toks)
           or "revlimit" in joined, "rpm_hint": ""}
    if any(t in _OFF for t in toks) or "engine braking" in name.lower():
        out["throttle"] = "off"
    elif any(t in _ON for t in toks):
        out["throttle"] = "on"
    # explicit "rpm" next to a number wins
    for i, t in enumerate(toks):
        if t == "rpm":
            for j in (i - 1, i + 1):
                if 0 <= j < len(toks) and re.fullmatch(r"\d+(\.\d+)?", toks[j]):
                    v = float(toks[j])
                    if 100 <= v <= 30000:
                        out["rpm"], out["rpm_hint"] = v, f"{toks[j]} rpm"
                        return out
    # "4.5k" or "4 k"
    for i, t in enumerate(toks):
        if t == "k" and i > 0 and re.fullmatch(r"\d+(\.\d+)?", toks[i - 1]):
            v = float(toks[i - 1]) * 1000
            if 300 <= v <= 30000:
                out["rpm"], out["rpm_hint"] = v, f"{toks[i - 1]}k"
                return out
    nums = [float(t) for t in toks if re.fullmatch(r"\d{3,5}", t)]
    nums = [v for v in nums if 300 <= v <= 20000 and v not in _NOISE_NUMBERS]
    if len(nums) == 1:
        out["rpm"], out["rpm_hint"] = nums[0], f"{nums[0]:g}"
    return out


def looks_like_audio(head: bytes) -> bool:
    """Container signatures of the formats in AUDIO_EXT (so a renamed document is refused)."""
    return (head[:4] == b"RIFF" and head[8:12] in (b"WAVE", b"RF64")) or head[:4] in (b"OggS", b"fLaC", b"\x1aE\xdf\xa3") \
        or head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0) or head[4:8] == b"ftyp" \
        or head[:4] == b"RF64"


THROTTLE = ("on", "off", "both")
