"""Optional beat-aligned music edit. A missing or weak match keeps the plain fade."""
import json
from pathlib import Path
import numpy as np
from timeline import SR


def fit_ending(audio, need, music):
    """Join compatible beats to retain the real ending, without retiming picture."""
    grid = music.get("beats")
    if not grid or need < 3 * SR or len(audio) - need < SR:
        return audio[:need], None
    if isinstance(grid, str):
        doc = json.loads(Path(grid).read_text(encoding="utf-8-sig"))
        if doc.get("source", {}).get("filename") not in (None, Path(music["file"]).name):
            raise ValueError("beat grid belongs to different music")
        grid = doc["beats"]
    beats = np.asarray(sorted({round(float(x["time"] if isinstance(x, dict) else x) * SR) for x in grid}))
    if len(beats) < 4:
        return audio[:need], None
    # Compare harmonic energy classes on each side of the cut. Limit work to
    # the best length matches. Fade only the last fractional beat if needed.
    delta = len(audio) - need
    candidates = []
    for a in beats:
        if not 0.28 * need < a < 0.80 * need:
            continue
        k = np.searchsorted(beats, a + delta, side="right") - 1
        if k >= 0 and 0 <= a + delta - beats[k] <= int(0.12 * SR):
            candidates.append((int(a + delta - beats[k]), int(a), int(beats[k])))
    n = SR // 3
    hz = np.fft.rfftfreq(n, 1 / SR)
    keep = (hz >= 65) & (hz < 3000)
    bins = np.rint(12 * np.log2(hz[keep] / 440)).astype(int) % 12
    def features(mid):
        x = audio[mid-n:mid+n].mean(axis=1).reshape(2, n)
        mag = abs(np.fft.rfft(x * np.hanning(n), axis=1))[:, keep]
        z = np.array([np.bincount(bins, weights=row, minlength=12) for row in mag])
        return (z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-10),
                10 * np.log10(np.mean(x*x) + 1e-12))
    best = None
    for err, a, b in sorted(candidates)[:32]:
        left, ldb = features(a)
        right, rdb = features(b)
        score = np.sum(left * right) / 2 - abs(ldb-rdb) / 36 - err / SR
        if min(ldb, rdb) > -60 and score >= 0.70 and (best is None or score > best[0]):
            best = score, a, b
    if best is None:
        return audio[:need], None
    score, a, b = best
    w = int(.025 * SR)
    ramp = np.linspace(0, np.pi / 2, w)[:, None]
    bridge = audio[a-w:a] * np.cos(ramp) + audio[b-w:b] * np.sin(ramp)
    result = np.concatenate([audio[:a-w], bridge, audio[b:b+need-a]])
    return result, dict(at_s=a/SR, entry_s=b/SR, score=round(float(score), 3))


def music_clip(audio, need, music):
    if not len(audio):
        raise ValueError("empty music track")
    join = None
    if music.get("fit_ending"):
        audio, join = fit_ending(audio, need, music)
    if music.get("loop") and len(audio) < need:
        # Short overlap per seam, no discontinuous tile.
        out = np.empty((need, 2))
        end = len(audio)
        out[:end] = audio
        w = min(int(.015 * SR), end // 4)
        ramp = np.linspace(0, 1, w)[:, None]
        while end < need:
            if w:
                out[end-w:end] = out[end-w:end] * (1-ramp) + audio[:w] * ramp
            count = min(need-end, len(audio)-w)
            out[end:end+count] = audio[w:w+count]
            end += count
        audio = out
    out = audio[:need].copy()
    fade_in = min(len(out) // 2, int(.005 * SR))
    fade_out = min(len(out) - fade_in, max(0, round(music.get("fade_out_s", 1.) * SR)))
    if fade_in:
        out[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    if fade_out:
        out[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None]
    return out, join
