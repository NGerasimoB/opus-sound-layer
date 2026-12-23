# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy", "soundfile", "pyloudnorm", "matplotlib"]
# ///
"""Verify the encoded file and timing against cues, master and stems.
Exit 0: measurements passed; 1: failed; 2: insufficient evidence.
Use --plot to save a diagnostic sheet when needed.
"""
from pathlib import Path
from timeline import timeline, streams, fingerprint, SR
from sound_check import offsets, cue_evidence, correlation_at, weakest_phrase
import argparse, json, os, re, subprocess, sys
import numpy as np
from scipy import signal
import soundfile as sf
import pyloudnorm as pyln

BANDS = [(125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]


def decode_audio(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", path, "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def motion_curve(path, fps):
    w, h = 160, 90
    command = ["ffmpeg", "-v", "error", "-xerror", "-i", path, "-map", "0:v:0", "-an",
               "-vf", f"fps={fps},scale={w}:{h},format=gray", "-f", "rawvideo", "-"]
    result, previous = [], None
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        while True:
            data = proc.stdout.read(w*h*32)
            if not data:
                break
            frames = np.frombuffer(data, np.uint8).reshape(-1,w*h).astype(np.float32)
            if previous is None:
                previous = frames[:1]
            result.extend(np.abs(np.diff(frames, axis=0, prepend=previous)).mean(axis=1))
            previous = frames[-1:].copy()
        if proc.wait():
            raise RuntimeError("could not decode picture")
    return np.asarray(result)


def picture_check(kind, f, m):
    n = len(m)
    if f < 1 or f >= n: return False, "cue outside the video"
    if kind == "cut":
        lo, hi = max(1, f - 1), min(n, f + 2)
        i = lo + int(np.argmax(m[lo:hi]))
        base = np.median(m[max(1, f - 15):min(n, f + 15)]) + 1.0
        return m[i] > 4 * base and m[i] > 6.0, f"largest change at frame {i} ({m[i]:.1f} vs local {base:.1f})"
    if kind == "move":
        lo, hi = max(1, f - 3), min(n, f + 4)
        i = lo + int(np.argmax(m[lo:hi]))
        ok = m[i] >= m[max(1, i - 1)] and m[i] >= m[min(n - 1, i + 1)] and m[i] > 0.5
        return ok and abs(i - f) <= 3, f"motion peak at frame {i}"
    if kind == "land":
        pre = m[max(1, f - 15):max(2, f - 1)]
        if len(pre) == 0 or pre.max() < 0.5: return False, "no motion before the landing"
        thr = max(0.25, 0.05 * pre.max())            # moving has effectively stopped
        for i in range(max(1, f - 6), min(n, f + 7)):
            if m[i] <= thr and m[i - 1] > thr:
                return abs(i - f) <= 2, f"motion stops at frame {i}"
        return False, "motion does not stop near the cue"
    if kind == "appear":
        lo, hi = max(1, f - 1), min(n, f + 2)
        i = lo + int(np.argmax(m[lo:hi]))
        base = np.median(m[max(1, f - 15):min(n, f + 15)])
        return m[i] >= 0.3 and m[i] >= 3 * (base + 0.1), f"change at frame {i} ({m[i]:.2f} vs local {base:.2f})"
    return True, "no visual check"


def band_rms(x, lo, hi):
    lo = max(20.0, lo); hi = min(SR / 2 - 100, hi)
    if len(x) < 64 or hi <= lo * 1.05: return 0.0
    return float(np.sqrt(np.mean(signal.sosfilt(signal.butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), x) ** 2)))


def loud(x, meter):
    if len(x) < int(0.4 * SR): return -70.0
    v = meter.integrated_loudness(x)
    return float(v) if np.isfinite(v) else -70.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--audio", default="audio")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args(); A = a.audio
    folder = Path(A)
    report_file = folder / "qa-report.json"
    # Invalidate a previous verdict before the first fallible measurement.
    report_file.write_text('{"passed":false,"status":"incomplete"}', encoding="utf-8")
    rep = json.loads((folder/"mix-report.json").read_text(encoding="utf-8"))
    sheet = Path(rep["cues_file"])
    if not sheet.exists():
        sheet = folder/"cues.json"
    if rep.get("cues_sha256") != fingerprint(sheet):
        raise ValueError("stale mix: cue sheet changed; rebuild before verification")
    cues = json.loads(sheet.read_text(encoding="utf-8-sig"))
    events = timeline(cues)
    fps, target = rep["fps"], rep["target_lufs"]
    mix, rate = sf.read(folder/"mix.wav", dtype="float32")
    st = {}
    for k in ("music", "voice", "sfx", "original"):
        st[k], stem_rate = sf.read(folder/"stems"/(k+".wav"), dtype="float32")
        if stem_rate != SR or st[k].shape != mix.shape:
            raise ValueError("inconsistent stem size or sample rate")
    if rate != SR or len(mix) != round(rep["duration_s"]*SR):
        raise ValueError("master format/duration mismatch")
    video, audio, fmt = streams(a.video)
    if not video or not audio:
        raise ValueError("final file needs both video and audio")
    final = decode_audio(a.video)
    if not len(final):
        raise ValueError("empty audio")
    meter = pyln.Meter(SR)
    res = []
    review = []

    def add(check, ok, detail, hard=True):
        status = "uncertain" if ok is None else ("pass" if ok else ("FAIL" if hard else "warn"))
        res.append(dict(check=check, status=status, detail=detail))
        if status != "pass":
            review.append(f"{check}: {detail}")

    add("events", [c["id"] for c in events] == [e["id"] for e in rep["events"]],
        f"{len(rep['events'])}/{len(events)} planned cues in mix")
    T = rep["duration_s"]
    vt = float(video.get("duration", fmt.get("duration", 0)))
    at = float(audio.get("duration", len(final)/SR))
    add("picture length", abs(vt-T) <= 1/fps+.001 if vt else None, f"video {vt:.4f}s vs {T:.4f}s")
    add("audio length", abs(at-T) <= .035 and abs(len(final)/SR-T) <= .05,
        f"track {at:.4f}s, decoded {len(final)/SR:.4f}s vs {T:.4f}s")
    mono_mix, mono_fin = mix.mean(axis=1), final.mean(axis=1)
    points = offsets(mono_mix, mono_fin)
    shifts = [p[1] for p in points]
    pts = round(SR*(float(audio.get("start_time",0))-float(video.get("start_time",0))))
    planned = cues.get("silence_ok", [])
    all_quiet = any(a0 <= .001 and b0 >= T-.001 for a0,b0 in planned)
    quiet = all_quiet and np.max(abs(final)) < .0001 and np.max(abs(mix)) < .0001 and not events
    if not quiet:
        worst = max((abs(v+pts) for v in shifts), default=None)
        add("offset", worst <= 48 if points else None,
            f"PTS {pts} samples; reliable windows [time, lag, confidence]: {points}")
        if len(shifts) > 1:
            spread = max(shifts) - min(shifts)
            trend = "steady"
            if spread > 48:
                trend = "variable delay"
                if len(points) >= 3:
                    values = np.asarray(shifts)
                    r = np.corrcoef([p[0] for p in points], values)[0,1]
                    if abs(r) >= .95:
                        trend = "growing delay" if r > 0 else "decreasing delay"
            add("drift", spread <= 48, f"{trend}: offset spread {spread/SR*1000:.2f} ms")
        elif T >= 8:
            add("drift", None, "not enough reliable windows to measure drift")
    for note in rep.get("warnings", []):
        add("review", False, note, hard=False)

    # Check voice/original continuity in the actual export. A good global
    # correlation does not rule out a missing phrase between its windows.
    if shifts and max(map(abs,shifts)) <= 48:
        delay = int(round(np.median(shifts)))
        lo = max(0,-delay)
        end = min(len(mono_mix), len(mono_fin)-delay)
        n = SR//5
        size = (end-lo)//n*n
        if size:
            ref = mono_mix[lo:lo+size].reshape(-1,n)
            out = mono_fin[lo+delay:lo+delay+size].reshape(-1,n)
            # Local normalized correlation: allow ordinary AAC errors.
            energy = np.sum(ref*ref,axis=1)
            match = np.sum(ref*out,axis=1)/np.sqrt(energy*np.sum(out*out,axis=1)+1e-15)
            gaps = np.flatnonzero((energy/n > 1.e-6) & (match < .40))
            add("content", not len(gaps), f"master mismatch at {(gaps[:5]*.2).round(2).tolist()}s"
                if len(gaps) else "no missing high-energy intervals")
    # loudness on the encoded file
    I = loud(final, meter)
    tp = max(20 * np.log10(np.max(np.abs(signal.resample_poly(
        final[max(0,s-100):s+5*SR+100], 4, 1, axis=0))) + 1e-12)
             for s in range(0, len(final), 5*SR))
    if not quiet:
        add("loudness", abs(I-target) <= 1.0 if len(final) >= .4*SR and rep["master_lufs"] is not None else None,
            f"integrated {I:.2f} LUFS, target {target}" if rep["master_lufs"] is not None else "LUFS not measurable")
    add("true peak", tp <= -1.0, f"{tp:.2f} dBTP (limit -1.0)")
    motion = motion_curve(a.video, fps) if a.plot or any(c.get("visual") for c in events) else []
    for c in events:
        if c.get("visual"):
            f = int(round(c["time"] * fps))
            ok, why = picture_check(c["visual"], f, motion)
            if f == 0:
                ok, why = None, "first frame has no predecessor, inspect visually"
            add(f"picture {c['id']}", ok, f"{c['visual']} at frame {f}: {why}", hard=c.get("weight")=="hero")

    # Per-cue evidence in the decoded final, not only in the SFX stem.
    original = st["original"].mean(axis=1)
    with np.load(folder/"marks.npz", allow_pickle=False) as marks:
        for j, ev in enumerate(rep["events"]):
            key = f"{ev['id']} at {ev['cue_s']:.3f}s"
            pos = ev["mark_offset"]
            wav = marks[f"arr_{j}"]
            lag = min(points, key=lambda p:abs(p[0]-ev["cue_s"]))[1] if points else 0
            loss = cue_evidence(mono_mix, mono_fin, wav, pos, lag)
            state = None if loss is None or .35 < abs(loss) < .65 else abs(loss) <= .35
            add(f"encoded {key}", state, "effect masked by codec noise" if loss is None else f"effect residual {loss:.2f}")
            if abs(correlation_at(original, wav, pos)) > .65:
                add(f"duplicate {key}", False, "effect already present in original audio")
            if ev["align"] != "peak":
                add(f"sync {key}", abs(ev["anchor_sample"]-round(ev["cue_s"]*SR)) <= 1,
                    f"anchor: {ev['align']}, encoded alignment checked separately")

    # per event: sync and audibility from the stems
    sfx = st["sfx"].mean(axis=1); bed = (st["music"] + st["voice"] + st["original"]).mean(axis=1)
    n = max(1, int(0.002 * SR)); env = np.sqrt(np.convolve(sfx * sfx, np.ones(n) / n, mode="same"))
    for ev in rep["events"]:
        hero = ev["weight"] == "hero"; p = int(ev["peak_s"] * SR)
        if ev["align"] == "peak":
            lo, hi = max(0, p - int(0.06 * SR)), min(len(env), p + int(0.06 * SR))
            found = lo + int(np.argmax(env[lo:hi])); err = abs(found - p) / SR * fps
            add(f"sync {ev['id']}", err <= (1 if hero else 2), f"peak {err:.2f} frames from its cue")
        w0, w1 = int(ev["win_s"][0] * SR), min(len(sfx), int(ev["win_s"][1] * SR))
        best, band = -99.0, None
        fx_b = [band_rms(sfx[w0:w1], lo, hi) for lo, hi in BANDS]
        tot = sum(v * v for v in fx_b) + 1e-20
        for (lo, hi), e in zip(BANDS, fx_b):
            if e * e / tot < 0.1: continue                 # band must carry >= 10% of the sound
            b = max(band_rms(bed[w0:w1], lo, hi), 10 ** (-60 / 20))
            lift = 20 * np.log10(band_rms(bed[w0:w1] + sfx[w0:w1], lo, hi) / b + 1e-12)
            if lift > best: best, band = lift, (lo, hi)
        add(f"audible {ev['id']}", best >= 1.5, f"stands out by {best:.1f} dB in {band[0]}-{band[1]} Hz over music+voice" if band else "no energy")
        if hero:   # a hero hit must also stand out where most of its energy is
            k = int(np.argmax(fx_b)); lo, hi = BANDS[k]
            b = max(band_rms(bed[w0:w1], lo, hi), 10 ** (-60 / 20))
            ml = 20 * np.log10(band_rms(bed[w0:w1] + sfx[w0:w1], lo, hi) / b + 1e-12)
            add(f"hero body {ev['id']}", ml >= 3.0, f"main band {lo}-{hi} Hz lifted {ml:.1f} dB (needs 3)")

    # voice clarity and music continuity, 400 ms blocks every 100 ms
    step, blk = int(0.1 * SR), int(0.4 * SR)
    starts = range(0, len(bed) - blk + 1, step)
    if np.any(st["voice"]) and np.any(st["music"]):
        gaps = []
        for s in starts:
            lv = loud(st["voice"][s:s + blk], meter)
            if lv > -40:
                gaps.append(lv - loud(st["music"][s:s + blk], meter))
        if gaps:
            g = float(np.median(gaps)); add("voice", g >= 8, f"music sits {g:.1f} LU under the voice (median while speaking)")
        weakest = weakest_phrase(st["voice"], st["music"])
        if weakest is not None:
            t0, margin = weakest
            add("speech/music", margin >= 3, f"weakest voiced section at {t0:.2f}s ({margin:.1f} dB)", False)
            review.append(f"{t0:.2f}s: check voice against music")
    if np.any(st["voice"]) and np.any(st["sfx"]):
        for ev in rep["events"]:
            s = max(0, min(len(bed)-blk, round(ev["peak_s"]*SR)-blk//2))
            lv = loud(st["voice"][s:s+blk], meter)
            if lv > -40:
                diff = lv-loud(st["sfx"][s:s+blk], meter)
                if diff < 6:
                    add("speech", False, f"{ev['id']} at {ev['peak_s']:.3f}s: speech only {diff:.1f} LU over SFX; listen", False)
    if np.any(st["music"]):
        stops = [(c.get("t", c.get("frame", 0) / fps) - 1.5, c.get("t", c.get("frame", 0) / fps) + 0.5) for c in cues["cues"] if c.get("stop_before")]
        L3 = [(s / SR, loud(st["music"][s:s + 3 * SR], meter)) for s in range(0, len(bed) - 3 * SR, SR // 2)]
        if L3:
            med = float(np.median([l for _, l in L3]))
            dips = [t for t, l in L3 if l < med - 12 and not any(a0 <= t + 1.5 <= a1 for a0, a1 in stops + list(planned)) and t + 3 < len(bed) / SR - 1.5]
            add("music", not dips, f"median {med:.1f} LUFS short-term; unplanned dips at {[round(t, 1) for t in dips]}")

    # silence
    # Check the already decoded stream instead of decoding the file a second time.
    step_sil = SR // 100
    high = np.maximum.reduceat(np.max(np.abs(final), axis=1), np.arange(0,len(final),step_sil))
    silent = high < 10**(-50/20)
    edges = np.diff(np.r_[0, silent.astype(int), 0])
    spans = [(s*.01, min(e*.01, len(final)/SR)) for s,e in
             zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)) if e-s >= 50]
    bad = [(round(float(s),2),round(float(e),2)) for s,e in spans
           if not any(s >= a0-.1 and e <= a1+.1 for a0,a1 in planned)]
    add("silence", not bad, f"unplanned silence: {bad}" if bad else "no unexpected silence")
    if len(final) >= .1*SR:
        nwin = SR//10
        stereo = np.sum(final[:len(final)//nwin*nwin].reshape(-1,nwin,2)**2, axis=(1,2)) / 2
        summed = np.sum(mono_fin[:len(final)//nwin*nwin].reshape(-1,nwin)**2,axis=1)
        lost = np.flatnonzero((stereo > nwin*1e-6) & (summed < stereo*10**(-12/10)))
        add("mono", len(lost)==0, f"strong mono loss at {(lost[:5]*.1).round(1).tolist()}s" if len(lost) else "no strong loss", False)

    if rep.get("music_join"):
        review.append(f"Confirm music transition at {rep['music_join']['at_s']:.3f}s by ear")
    if a.plot:
        # picture for the reviewer
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        t = np.arange(len(mono_fin)) / SR
        fig, ax = plt.subplots(3, 1, figsize=(14, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 2, 0.8]))
        ax[0].plot(t[::20], mono_fin[::20], lw=0.4, color="k"); ax[0].set_ylabel("final")
        ax[1].specgram(mono_fin, NFFT=1024, Fs=SR, noverlap=768, cmap="magma", vmin=-130); ax[1].set_ylim(0, 12000); ax[1].set_ylabel("Hz")
        ax[2].plot(np.arange(len(motion)) / fps, motion, color="tab:blue", lw=0.8); ax[2].set_ylabel("picture motion")
        for ev in rep["events"]:
            col = "red" if ev["weight"] == "hero" else "0.55"
            for k in range(3): ax[k].axvline(ev["peak_s"], color=col, lw=0.7, alpha=0.8)
            ax[0].text(ev["peak_s"], ax[0].get_ylim()[1], ev["id"], fontsize=6, rotation=90, va="top", ha="right")
        ax[2].set_xlabel("seconds"); fig.tight_layout(); png = os.path.join(A, "qa.png"); fig.savefig(png, dpi=80); plt.close(fig)
    fails = [r for r in res if r["status"] == "FAIL"]; warns = [r for r in res if r["status"] == "warn"]
    uncertain = [r for r in res if r["status"] == "uncertain"]
    verdict = "failed" if fails else "unverified" if uncertain else "passed"
    if rep["events"]:
        sample = [rep["events"][0], rep["events"][-1]]
        sample.extend(e for e in rep["events"] if e["weight"] == "hero")
        review.extend(f"{e['cue_s']:.3f}s: {e['id']} ({e['align']})" for e in sample)
    report_file.write_text(json.dumps(dict(passed=verdict=="passed", status=verdict, results=res,
                          listen=list(dict.fromkeys(review))), indent=1, ensure_ascii=False), encoding="utf-8")
    for r in res:
        if r["status"] != "pass":
            print(f"{r['status']:9s} {r['check']}: {r['detail']}")
    print(f"{verdict.upper()}: {len(fails)} failed, {len(uncertain)} uncertain, {len(warns)} warnings")
    sys.exit(1 if fails else 2 if uncertain else 0)


if __name__ == "__main__":
    main()
