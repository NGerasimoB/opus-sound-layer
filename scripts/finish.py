"""Mux once, without discarding an existing recording by accident, then verify."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from timeline import streams, fingerprint


def mux(source, audio_dir, out, replace=False):
    source, folder, out = Path(source).resolve(), Path(audio_dir).resolve(), Path(out).resolve()
    if out.exists():
        raise ValueError("output already exists; use a new revision")
    rep = json.loads((folder/"mix-report.json").read_text(encoding="utf-8"))
    sheet = Path(rep["cues_file"])
    if not sheet.exists():
        sheet = folder/"cues.json"
    if rep.get("cues_sha256") != fingerprint(sheet):
        raise ValueError("cue sheet changed; rebuild mix")
    plan = json.loads(sheet.read_text(encoding="utf-8-sig"))
    video, audio, fmt = streams(source)
    if not video:
        raise ValueError("picture track missing")
    duration = float(video.get("duration",fmt.get("duration",0)))
    if not duration or abs(duration - rep["duration_s"]) > 1/rep["fps"]+.001:
        raise ValueError("picture and sound have different lengths; check timeline")
    if audio and not replace:
        retained = plan.get("original") or {}
        if not retained or Path(retained["file"]).resolve() != source:
            raise ValueError("source has audio: retain it as original or explicitly confirm replacement")
        delay = float(audio.get("start_time",0))-float(video.get("start_time",0))
        if abs(delay - retained.get("start_s",0)) > .001:
            raise ValueError("source track offset differs from original.start_s; align first")
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg","-nostdin","-n","-hide_banner","-v","error",
                    "-i",str(source),"-i",str(folder/"mix.wav"),
                    "-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac",
                    "-b:a","256k","-movflags","+faststart",str(out)], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("output")
    p.add_argument("--audio", default="audio")
    p.add_argument("--replace-audio", action="store_true",
                   help="only for intended replacement, e.g. a complete remix from stems")
    a = p.parse_args()
    try:
        mux(a.video, a.audio, a.output, a.replace_audio)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))
    sys.exit(subprocess.call([sys.executable, "-B", str(Path(__file__).with_name("qa.py")),
                              a.output, "--audio", a.audio]))
