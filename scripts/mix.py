# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy", "soundfile", "pyloudnorm"]
# ///
"""Build the whole sound layer from one cue sheet. Needs ffmpeg on PATH.

  mix.py audio/cues.json [--out audio]

Writes audio/mix.wav (48 kHz stereo master), audio/stems/{music,voice,sfx}.wav
at master scale, and audio/mix-report.json (every event: file, time, gain,
what limited it). Run `mix.py --schema` to print the cue sheet format.

Use the verified production timeline. Auto anchoring follows the first
salient attack for short hits and the peak for swells. Explicit align wins.
The original stereo bed is optional; it is never extracted twice.
"""
import argparse, json, os, subprocess, sys, zlib
from functools import lru_cache
from pathlib import Path
from timeline import timeline, fingerprint, SR
from music_edit import music_clip
import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d
import soundfile as sf
import pyloudnorm as pyln

SCHEMA = """{
  "fps": 30,                       // picture frame rate
  "duration_s": 15.0,              // film length
  "energy": "punchy",              // punchy | calm (sets loudness and lifts)
  "lufs": -14,                     // optional override of the master target
  "kit": "audio/kit",              // library built by sfx.py kit (catalog.json)
  "room": {"decay_s": 0.6, "wet_db": -16},   // optional; false = dry
  "original": {"file": "video.mp4"}, // optional retained source track (already edited)
  "music": {"file": "audio/music.wav", "start_s": 0, "loop": true,
            "fade_out_s": 1.0, "fit_ending": false, "beats": "track.music-cues.json"},    // optional
  "voice": [{"file": "audio/vo.wav", "start_s": 0.5}],   // optional
  "duck_db": 10, "sfx_duck_db": 3, "lookahead_s": 0.05,                   // optional
  "silence_ok": [[14.2, 15.0]],    // optional: planned silence, for qa.py
  "cues": [
    {"id": "logo", "frame": 120, "sound": "thump+tap", "weight": "hero",
     "align": "peak", "pan": 0.0, "visual": "land",
     "stop_before": true, "build": true},
    {"id": "build", "frame": 120, "sound": "riser/fs-123-tension-riser-1",
     "align": "peak", "weight": "support"},
    {"id": "push", "frame": 64, "sound": "whoosh", "weight": "support",
     "align": "peak", "pan": -0.3, "visual": "move"},
    {"id": "own", "t": 7.2, "sound": "audio/candidates/glitch/ov-1a2b3c4d.wav",
     "pitch": -2},
    {"id": "accent", "t": 9.5, "sound": "synth:pluck", "note": 64}
  ]
}
sound: type | type/id from sfx.py browse | file path | "a+b" layers.
Choose each sound yourself with `sfx.py browse --type <type> --like "..."`;
heroes: "hit+boom" (or "thump+tap" for soft), a "riser" or "reverse"
peaking on the same frame. Types: hit boom riser reverse transition whoosh
swish glitch ui click key tick tap pop thump paper chime shimmer zap.
Exactly one frame or t (seconds); weight hero|support (default support); align
auto|onset|peak|end|start (default auto); pan -1..1 (clamped to +-0.6); visual
cut|move|land|appear is what qa.py checks against the picture."""


@lru_cache(maxsize=4)
def load(path, ch):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", os.path.abspath(path),
                          "-map", "0:a:0", "-ac", str(ch), "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.float32).reshape(-1, ch)
    if not len(y) or not np.isfinite(y).all():
        raise ValueError(f"empty or invalid track: {path}")
    return y


def lufs(x):
    if len(x) < round(0.4 * SR):
        return None
    v = pyln.Meter(SR).integrated_loudness(x)
    return float(v) if np.isfinite(v) else None


def level_gain(x, goal):
    measured = lufs(x)
    return 1.0 if measured is None else undb(min(24, goal - measured))


def anchor(x, peak, cue):
    mode = cue.get("align", "auto")
    if mode == "auto":
        typ = cue["sound"].split("+")[0].split("/")[0]
        mode = "onset" if typ in ("click", "key", "tick", "tap", "pop", "ui", "hit", "thump") else "peak"
    if mode != "onset":
        return mode, {"peak": peak, "start": 0, "end": len(x)}[mode]
    # First significant attack, not leading noise or the loudest later knock.
    win = min(len(x), max(1, round(.002 * SR)))
    rms = np.convolve(x*x, np.ones(win) / win, mode="same")
    return mode, int(np.flatnonzero(rms >= rms.max() * .063)[0])


def speech_control(voice, cfg, length):
    r = SR // 1000
    padded = np.pad(voice[:, 0], (0, length*r - len(voice)))
    rms = np.sqrt(np.mean(padded.reshape(-1, r)**2, axis=1))
    active = db(uniform_filter1d(rms, 40)) > -45
    ahead = max(0, min(length-1, round(1000*cfg.get("lookahead_s", .05))))
    if ahead:
        active = np.maximum(active, np.pad(active[ahead:], (0, ahead)))
    return active


def true_peak(x):
    os4 = signal.resample_poly(x, 4, 1, axis=0)
    return float(20 * np.log10(np.max(np.abs(os4)) + 1e-12))


def db(v): return 20 * np.log10(v + 1e-12)
def undb(d): return 10 ** (d / 20)


def band_rms(x, lo, hi):
    lo = max(20.0, lo); hi = min(SR / 2 - 100, hi)
    if len(x) < 64 or hi <= lo * 1.05: return 0.0
    sos = signal.butter(4, [lo, hi], "bandpass", fs=SR, output="sos")
    return float(np.sqrt(np.mean(signal.sosfilt(sos, x) ** 2)))


BANDS = [(125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]


def band_levels(x):
    return np.array([band_rms(x, lo, hi) for lo, hi in BANDS])


def active_window(xs, pk):
    """Window over the sound's own body: from 10 ms before its peak until it
    falls 20 dB, kept between 40 and 150 ms. Short clicks are judged on
    their own length, not diluted over 150 ms."""
    n = max(1, int(0.005 * SR)); seg = xs[pk: pk + int(0.3 * SR)]
    env = np.sqrt(np.convolve(seg * seg, np.ones(n) / n, mode="same"))
    below = np.where(env < env.max() * 0.1)[0] if len(env) else []
    below = [i for i in below if i > np.argmax(env)]
    dur = np.clip((below[0] if below else len(env)) / SR, 0.04, 0.15)
    return max(0, pk - int(0.01 * SR)), pk + int(dur * SR)


def centroid(x):
    s = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return float((f * s).sum() / (s.sum() + 1e-20))


def peak_offset(x):
    n = max(1, int(0.002 * SR))
    env = np.sqrt(np.convolve(x * x, np.ones(n) / n, mode="same"))
    return min(len(x)-1, int(np.argmax(env)))


def synth(kind, note, seed):
    f = 440.0 * 2 ** ((note - 69) / 12)
    rng = np.random.default_rng(seed)
    if kind == "pluck":          # Karplus-Strong string
        n = int(0.9 * SR); d = max(2, int(round(SR / f)))
        buf = rng.uniform(-1, 1, d); out = np.zeros(n)
        for i in range(n):
            out[i] = buf[i % d]
            buf[i % d] = 0.996 * 0.5 * (buf[i % d] + buf[(i + 1) % d])
        out = signal.sosfilt(signal.butter(2, 6000, "lowpass", fs=SR, output="sos"), out)
    elif kind == "bell":         # two-operator FM bell
        t = np.arange(int(1.6 * SR)) / SR
        idx = 2.0 * np.exp(-t / 0.4)
        out = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * 3.5 * f * t)) * np.exp(-t / 0.55)
    else:
        raise SystemExit(f"unknown synth sound: {kind}")
    out[:int(0.002 * SR)] *= np.linspace(0, 1, int(0.002 * SR))
    return out / (np.max(np.abs(out)) + 1e-12) * undb(-3)


class Kit:
    """Sounds from the library built by sfx.py. A cue's sound can be
    a type ("hit": rotates through that type's defaults in catalog.json, or
    all its files), a library id ("hit/kenney-impact-metal-heavy-2"), or a
    path to any audio file."""
    def __init__(self, root):
        self.root, self.count, self.cache = root, {}, {}
        p = os.path.join(root, "catalog.json")
        self.catalog = json.loads(Path(p).read_text(encoding="utf-8-sig")) if os.path.exists(p) else None

    def files(self, typ):
        if self.catalog and self.catalog["types"].get(typ, {}).get("defaults"):
            return [os.path.join(self.root, i + ".wav") for i in self.catalog["types"][typ]["defaults"]]
        d = os.path.join(self.root, typ)
        if not os.path.isdir(d): raise SystemExit(f"kit has no type '{typ}' in {self.root}")
        fs = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".wav"))
        if not fs: raise SystemExit(f"kit type '{typ}' is empty")
        return fs

    def resolve(self, token):
        if os.path.isfile(token): return [token]
        if "/" in token:
            f = os.path.join(self.root, token if token.endswith(".wav") else token + ".wav")
            if not os.path.isfile(f): raise SystemExit(f"no sound '{token}' in {self.root} (see sfx.py browse)")
            return [f]
        return self.files(token)

    def next(self, token, seed):
        fs = self.resolve(token)
        k = self.count.get(token, 0); self.count[token] = k + 1
        f = fs[k % len(fs)]
        if f not in self.cache:
            if f.lower().endswith(".wav"):
                raw, rate = sf.read(f, always_2d=True)
                y = raw.mean(axis=1)
                if rate != SR:
                    from math import gcd
                    d = gcd(rate, SR)
                    y = signal.resample_poly(y, SR // d, rate // d)
            else:
                y = load(f, 1)[:, 0]
            if len(y) < 8 or not np.isfinite(y).all() or np.max(np.abs(y)) < 1e-7:
                raise ValueError(f"empty, silent or invalid effect: {f}")
            self.cache[f] = y
        x = self.cache[f]
        ratio = 1 + np.random.default_rng(seed).uniform(-0.02, 0.02)   # +-2% pitch
        n = int(len(x) / ratio)
        return np.interp(np.arange(n) * ratio, np.arange(len(x)), x), f


def build_event(cue, kit):
    seed = zlib.crc32(str(cue["id"]).encode())
    snd = cue["sound"]
    if snd.startswith("synth:"):
        x = synth(snd.split(":")[1], cue.get("note", 64), seed); return x, [snd]
    layers, used = [], []
    for i, typ in enumerate([snd] if os.path.isfile(snd) else snd.split("+")):
        y, f = kit.next(typ.strip(), seed + i)
        layers.append((y * (1.0 if i == 0 else undb(-4)), peak_offset(y))); used.append(f)
    pk = max(p for _, p in layers)
    n = max(pk - p + len(y) for y, p in layers)
    x = np.zeros(n)
    for y, p in layers: x[pk - p: pk - p + len(y)] += y      # peaks coincide
    if cue.get("pitch"):                                      # semitones, e.g. to sit in the music's key
        r = 2 ** (float(cue["pitch"]) / 12)
        x = np.interp(np.arange(int(len(x) / r)) * r, np.arange(len(x)), x)
    return x, used


def room(sfx, decay_s, wet_db, seed=7):
    """One short shared room for every sound effect, so recordings from
    different places sound like one scene: decorrelated stereo tail,
    12 ms pre-delay, 250 Hz-7 kHz, RT60 = decay_s."""
    rng = np.random.default_rng(seed)
    n = int(decay_s * SR); t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-6.91 * t / decay_s)[:, None]
    ir = signal.sosfilt(signal.butter(2, [250, 7000], "bandpass", fs=SR, output="sos"), ir, axis=0)
    ir = np.vstack([np.zeros((int(0.012 * SR), 2)), ir / np.sqrt(np.sum(ir ** 2, axis=0))])
    wet = np.stack([signal.fftconvolve(sfx.mean(axis=1), ir[:, ch])[: len(sfx)] for ch in (0, 1)], axis=1)
    return sfx + wet * undb(wet_db)


def one_pole(target, att_s, rel_s, rate=1000):
    """Smooth a control-rate gain curve: falls with att_s, rises with rel_s."""
    a_att, a_rel = np.exp(-1 / (att_s * rate)), np.exp(-1 / (rel_s * rate))
    out = np.empty_like(target); g = target[0]
    for i, v in enumerate(target):
        a = a_att if v < g else a_rel
        g = a * g + (1 - a) * v; out[i] = g
    return out


def to_audio_rate(ctrl, n, rate=1000):
    return np.interp(np.arange(n) / SR, np.arange(len(ctrl)) / rate, ctrl)


def hp_build(seg):
    """High-pass rising 40 -> 300 Hz across the segment, morphing smoothly."""
    cuts = np.geomspace(40, 300, 16)
    vers = [signal.sosfilt(signal.butter(2, c, "highpass", fs=SR, output="sos"), seg, axis=0) for c in cuts]
    pos = np.linspace(0, len(cuts) - 1, len(seg))
    k = np.minimum(pos.astype(int), len(cuts) - 2); w = (pos - k)[:, None]
    out = np.empty_like(seg)
    for j in range(len(cuts) - 1):
        m = k == j
        out[m] = (1 - w[m]) * vers[j][m] + w[m] * vers[j + 1][m]
    return out


def limiter(x, ceiling_db):
    os4 = signal.resample_poly(x, 4, 1, axis=0)
    pk = np.max(np.abs(os4), axis=1)
    pk = pk[: len(x) * 4].reshape(-1, 4).max(axis=1) if len(pk) >= len(x) * 4 else np.pad(pk, (0, len(x) * 4 - len(pk))).reshape(-1, 4).max(axis=1)
    need = np.minimum(1.0, undb(ceiling_db) / (pk + 1e-12))
    g = minimum_filter1d(need, size=int(0.010 * SR))
    g = uniform_filter1d(g, size=int(0.005 * SR))
    return x * g[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cues", nargs="?"); ap.add_argument("--out", default="audio")
    ap.add_argument("--schema", action="store_true")
    a = ap.parse_args()
    if a.schema or not a.cues: print(SCHEMA); return
    load.cache_clear()
    C = json.loads(Path(a.cues).read_text(encoding="utf-8-sig"))
    cues = timeline(C)
    warnings = []
    join = None
    fps, T = float(C["fps"]), float(C["duration_s"]); N = int(round(T * SR))
    calm = C.get("energy", "punchy") == "calm"
    target = C.get("lufs", -18 if calm else -14)
    lift = {"support": 3.0 if calm else 3.5, "hero": 4.0 if calm else 5.0}
    if not np.isfinite(target) or not -70 < target < 0:
        raise ValueError("invalid loudness target")
    original = np.zeros((N, 2))
    if C.get("original"):
        src = C["original"]
        pos = round(src.get("start_s", 0)*SR)
        y = load(src["file"], 2)
        if len(y) + pos > N + .05*SR and not src.get("trim"):
            raise ValueError("original longer than timeline: edit first or specify trim")
        original[pos:pos+len(y)] = y[:N-pos]
    marks = []
    # voice
    voice = np.zeros((N, 2))
    for v in C.get("voice", []):
        y = load(v["file"], 1)[:, 0]; s = int(v.get("start_s", 0) * SR)
        if len(y) + s > N + .05*SR and not v.get("trim"):
            raise ValueError("voice exceeds timeline: edit first or specify trim")
        y = y[: max(0, N - s)]; voice[s:s + len(y)] += y[:, None]
    if np.any(voice): voice *= level_gain(voice, -16)

    # music
    music = np.zeros((N, 2))
    ctrl = np.ones(int(T * 1000) + 1)                        # music gain, 1 kHz control rate
    active = speech_control(voice, C, len(ctrl)) if np.any(voice) else None
    if C.get("music"):
        m = C["music"]; y = load(m["file"], 2); s = int(m.get("start_s", 0) * SR)
        y, join = music_clip(y, N - s, m)
        if m.get("fit_ending") and not join:
            warnings.append("no suitable musical join; plain fade used")
        music[s:s+len(y)] = y
        music *= level_gain(music, -23 if calm else -20)
        for c in cues:
            t = c["time"]
            if c.get("build"):
                a0, a1 = int(max(0, t - 2.0) * SR), int(t * SR)
                if a1 - a0 > SR // 10: music[a0:a1] = hp_build(music[a0:a1])
            if c.get("stop_before"):
                ctrl[int(max(0, t - 0.4) * 1000): int(t * 1000)] = np.minimum(ctrl[int(max(0, t - 0.4) * 1000): int(t * 1000)], undb(-24))
        if active is not None:
            duck = np.where(active, undb(-C.get("duck_db", 10)), 1.0)
            ctrl = np.minimum(ctrl, one_pole(duck, 0.032, 0.3))
        ctrl = one_pole(ctrl, 0.02, 0.02)
        music *= to_audio_rate(ctrl, N)[:, None]
    bed = music + voice + original
    bed_mono = bed.mean(axis=1)

    # sound effects
    kit = Kit(C.get("kit", "audio/kit"))
    events = []
    for c in cues:
        x, used = build_event(c, kit)
        p = peak_offset(x)
        al, pivot = anchor(x, p, c)
        s = round(c["time"] * SR) - pivot
        a0, a1 = max(0, s), min(N, s+len(x))
        if a1 <= a0:
            raise ValueError(f"{c['id']}: effect outside timeline")
        # Use only the audible portion. A late start can legitimately clip a tail.
        part = x[a0-s:a1-s]
        if not np.any(part):
            raise ValueError(f"{c['id']}: silent or outside timeline")
        if len(part) != len(x):
            warnings.append(f"{c['id']}: effect cut at boundary; check by ear")
        local_peak = peak_offset(part)
        pkt = a0 + local_peak
        start_win, end_win = active_window(part, local_peak)
        w0, w1 = a0+start_win, min(a1, a0+end_win)
        window = part[start_win:end_win]
        # audible = it stands out in at least one band that carries >= 10% of
        # its energy (partial masking). Solve the smallest gain that lifts the
        # easiest such band by the target.
        e_b = band_levels(window); m_b = np.maximum(band_levels(bed_mono[w0:w1]), undb(-60))
        share = e_b ** 2 / (np.sum(e_b ** 2) + 1e-20)
        weight = c.get("weight", "support")
        need = np.where(share >= 0.1, m_b * np.sqrt(10 ** (lift[weight] / 10) - 1) / (e_b + 1e-12), np.inf)
        if weight == "hero":     # a hero hit must stand out where most of its energy is
            k = int(np.argmax(share)); why = "main-band target (hero)"
        else:                    # support sounds: just clearly audible, in their easiest band
            k = int(np.argmin(need)); why = "best-band target"
        # Include the local cross-term: a click can cancel part of the bed
        # even when the separate band RMS values look adequate.
        lo, hi = BANDS[k]
        common = band_rms(window + bed_mono[w0:w1], lo, hi)
        cross = (common**2 - e_b[k]**2 - band_rms(bed_mono[w0:w1], lo, hi)**2) / 2
        angle = (float(np.clip(c.get("pan",0.),-.6,.6))+1)*np.pi/4
        pan_gain = (np.sin(angle) + np.cos(angle)) / 2
        required = m_b[k]**2 * (10**(lift[weight]/10) - 1)
        g = float((np.sqrt(cross**2 + e_b[k]**2*required) - cross)
                  / (max(e_b[k]**2,1e-20)*pan_gain))
        if e_b[k] < 1e-10:  # a sub-frame tail cannot support a band estimate
            g = 1.0; why = "short edge"
        bed_rms = float(np.sqrt(np.mean(bed_mono[w0:w1] ** 2))) if w1 > w0 else 0.0
        e28 = band_rms(window, 2000, 8000)
        m28 = max(band_rms(bed_mono[w0:w1], 2000, 8000), bed_rms * undb(-20), undb(-60))
        # a hero whose body sits below 2 kHz keeps its body: the 2-8 kHz cap
        # would hold the whole hit down for the sake of its bright edge
        body_hero = weight == "hero" and BANDS[k][1] <= 2000
        if e28 > 0 and not body_hero:
            cap = 9 if weight == "hero" else 6                       # 2-8 kHz lift cap, dB
            g28 = m28 * np.sqrt(10 ** (cap / 10) - 1) / e28
            if g28 < g: g, why = g28, "2-8 kHz cap"
        # local bed peak: +-0.15 s, or +-1 s for hero hits so a dead stop
        # before the hit doesn't clamp the hit it is there to set up
        reach = int((1.0 if weight == "hero" else 0.15) * SR)
        lw0, lw1 = max(0, pkt - reach), min(N, pkt + reach)
        bed_pk = max(np.max(np.abs(bed_mono[lw0:lw1])) if lw1 > lw0 else 0.0, undb(-26))
        gp = bed_pk * undb(8 if weight == "hero" else 6) / (np.max(np.abs(x)) + 1e-12)
        if gp < g: g, why = gp, "peak cap"
        events.append(dict(id=c["id"], sound=c["sound"], files=used, weight=weight, align=al,
                           cue_s=c["time"], anchor_sample=s+pivot, peak_s=round(pkt / SR, 4), start=s, x=x,
                           pan=float(np.clip(c.get("pan", 0.0), -0.6, 0.6)), gain_db=float(db(g)), trim_db=float(c.get("gain_db", 0)), limited_by=why,
                           band_hz=[int(lo), int(hi)], win_s=[round(w0 / SR, 4), round(w1 / SR, 4)],
                           visual=c.get("visual")))
    last = {}
    for ev in events:
        key = tuple(ev["files"])
        if key in last and ev["cue_s"] - last[key] < .5:
            warnings.append(f"{ev['id']}: repeated recording, check for doubling")
        last[key] = ev["cue_s"]
    groups = {}
    for ev in events: groups.setdefault((ev["sound"], ev["weight"]), []).append(ev["gain_db"])
    last_peak = -9.0
    for ev in sorted(events, key=lambda e: e["peak_s"]):
        med = float(np.median(groups[(ev["sound"], ev["weight"])]))
        ev["gain_db"] = float(np.clip(ev["gain_db"], med - 2, med + 2))
        if ev["peak_s"] - last_peak < 0.15 and ev["weight"] != "hero": ev["gain_db"] += db(0.6); ev["limited_by"] += " + cluster x0.6"
        last_peak = ev["peak_s"]
    sfx = np.zeros((N, 2))
    for ev in events:
        # Apply explicit per-cue trim only after automatic balancing.
        ev["gain_db"] += ev.pop("trim_db")
        x = ev.pop("x") * undb(ev["gain_db"]); s = ev.pop("start")
        a0, a1 = max(0, s), min(N, s + len(x))
        th = (ev["pan"] + 1) * np.pi / 4
        sfx[a0:a1, 0] += x[a0 - s:a1 - s] * np.cos(th); sfx[a0:a1, 1] += x[a0 - s:a1 - s] * np.sin(th)
        # Keep a short matched-filter reference per cue for encoded-file QA.
        mid = round(ev["peak_s"] * SR)
        lo, hi = max(a0, mid - 1200), min(a1, mid + 3600)
        wave = x[lo-s:hi-s] * ((np.cos(th)+np.sin(th)) / 2)
        ev["mark_offset"] = lo
        marks.append(wave)
        ev["gain_db"] = round(ev["gain_db"], 2)
    rm = C.get("room", {})
    if rm is not False and np.any(sfx):
        sfx = room(sfx, float(rm.get("decay_s", 0.6)), float(rm.get("wet_db", -16)))

    sfx_duck = C.get("sfx_duck_db", 3)
    if active is not None and sfx_duck and np.any(sfx):
        # Only duck moments which can actually mask speech, not every small tap.
        def presence(track):
            y = signal.sosfilt(signal.butter(2, [200, 5000], fs=SR, btype="bandpass", output="sos"),
                               track.mean(axis=1))
            ms = np.pad(y, (0, len(ctrl)*48 - len(y))).reshape(-1,48)
            return db(np.sqrt(np.maximum(0, uniform_filter1d(np.mean(ms*ms,axis=1), 130))))
        pressure = presence(sfx) - presence(voice)
        loss = np.clip((pressure+10)*.5, 0, sfx_duck)
        floor = np.where(active, undb(-loss), 1.)
        duck_env = to_audio_rate(one_pole(floor, .018, .16), N)
        sfx *= duck_env[:, None]
        for ev, ref in zip(events, marks):
            lo = ev["mark_offset"]
            ref *= duck_env[lo:lo+len(ref)]

    # Limit the stems with the same gain curve as the master. Do not chase
    # a numeric loudness target on silence or on clips below the meter window.
    mix = bed + sfx
    gain = level_gain(mix, target)
    for attempt in range(4):
        out = limiter(mix * gain, -2.)
        L = lufs(out)
        if attempt == 3 or L is None or abs(L-target) <= .3 or gain >= undb(24):
            break
        gain = min(undb(24), gain * undb(target-L))
    if true_peak(out) > -1.95:
        out = limiter(out, -2.)
    i = np.argmax(abs(mix), axis=1)
    idx = np.arange(N)
    base = mix[idx, i]
    scale = np.divide(out[idx, i], base, out=np.full(N, float(gain)), where=abs(base)>1e-10)
    os.makedirs(os.path.join(a.out, "stems"), exist_ok=True)
    sf.write(os.path.join(a.out, "mix.wav"), out.astype(np.float32), SR, subtype="PCM_24")
    for name, st in (("music", music), ("voice", voice), ("sfx", sfx), ("original", original)):
        sf.write(os.path.join(a.out, "stems", name + ".wav"), (st * scale[:,None]).astype(np.float32), SR, subtype="FLOAT")
    for ev, ref in zip(events, marks):
        lo = ev["mark_offset"]
        ref *= scale[lo:lo+len(ref)]
    np.savez(os.path.join(a.out, "marks.npz"), *(ref.astype(np.float32) for ref in marks))
    if kit.catalog:
        used = {os.path.normcase(os.path.abspath(f)) for ev in events for f in ev["files"] if not f.startswith("synth:")}
        credits = [f"{r['id']}: {r['credit']}" for r in kit.catalog["sounds"]
                   if os.path.normcase(os.path.abspath(os.path.join(kit.root, r["file"]))) in used]
        if credits:
            (Path(a.out)/"sound-sources.txt").write_text("\n".join(credits)+"\n", encoding="utf-8")
    loudness = lufs(out)
    rep = dict(cues_file=os.path.abspath(a.cues), cues_sha256=fingerprint(a.cues), fps=fps, duration_s=T,
               target_lufs=target, master_lufs=None if loudness is None else round(loudness, 2),
               master_true_peak_db=round(true_peak(out), 2), master_gain_db=round(float(db(gain)), 2),
               events=events, warnings=warnings, music_join=join)
    with open(os.path.join(a.out, "mix-report.json"), "w", encoding="utf-8") as fp:
        json.dump(rep, fp, indent=1, ensure_ascii=False, allow_nan=False)
    print(f"mix.wav  {rep['master_lufs']} LUFS  TP {rep['master_true_peak_db']} dBTP  events {len(events)}")
    for warning in warnings:
        print("review:", warning, file=sys.stderr)
    for ev in events:
        print(f"  {ev['id']:12s} {ev['sound']:14s} {ev['weight']:7s} peak {ev['peak_s']:7.3f}s  gain {ev['gain_db']:6.1f} dB  ({ev['limited_by']})")


if __name__ == "__main__":
    main()
