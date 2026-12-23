"""Single clock shared by the mixer, final mux and encoded-file checks."""
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

SR = 48000


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timeline(sheet):
    fps, duration = float(sheet["fps"]), float(sheet["duration_s"])
    if not (math.isfinite(fps) and math.isfinite(duration) and fps > 0 and duration > 0):
        raise ValueError("invalid fps/duration_s")
    ids = set()
    events = []
    for raw in sheet.get("cues", []):
        c = raw.copy()
        key = c["id"]
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError(f"empty or duplicate cue id: {key}")
        ids.add(key)
        if c.get("visual") not in (None, "cut", "appear", "move", "land"):
            raise ValueError(f"{key}: unknown visual")
        if c.get("align", "auto") not in ("auto", "onset", "peak", "start", "end"):
            raise ValueError(f"{key}: unknown align")
        if c.get("weight", "support") not in ("support", "hero") or not c.get("sound"):
            raise ValueError(f"{key}: invalid weight/sound")
        frame = c.get("frame")
        if frame is not None and (not isinstance(frame, int) or frame < 0):
            raise ValueError(f"{key}: invalid frame")
        if "t" not in c and frame is None:
            raise ValueError(f"{key}: missing time")
        t = float(c["t"]) if "t" in c else frame / fps
        if frame is not None and abs(t - frame / fps) > 0.000051:
            raise ValueError(f"{key}: conflicting frame and t; set one time")
        if frame is not None:
            t = frame / fps
        if not (0 <= t < duration or (t == duration and c.get("align") == "end")):
            raise ValueError(f"{key}: outside timeline")
        c["time"] = t
        events.append(c)
    for item in [*sheet.get("voice", []), sheet.get("music"), sheet.get("original")]:
        if not item:
            continue
        if not 0 <= float(item.get("start_s", 0)) < duration:
            raise ValueError(f"audio outside timeline: {item['file']}")
    if sheet.get("original"):
        path = os.path.normcase(os.path.realpath(sheet["original"]["file"]))
        for other in [*sheet.get("voice", []), sheet.get("music")]:
            if other and os.path.normcase(os.path.realpath(other["file"])) == path:
                raise ValueError("original also used as music/voice: would double the track")
    for start, end in sheet.get("silence_ok", []):
        if not 0 <= start < end <= duration + 1e-6:
            raise ValueError("invalid planned silence")
    return sorted(events, key=lambda c: c["time"])


def streams(path):
    raw = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,start_time,duration,avg_frame_rate:format=duration",
                          "-of", "json", str(Path(path).resolve())],
                         capture_output=True, check=True)
    data = json.loads(raw.stdout)
    def first(kind):
        return next((s for s in data["streams"] if s["codec_type"] == kind), {})
    return first("video"), first("audio"), data.get("format", {})
