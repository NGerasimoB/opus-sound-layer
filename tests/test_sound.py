"""Offline regression fixtures, no downloads and no user recordings."""
import contextlib
import io
import json
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mix, qa, sfx
from music_edit import fit_ending
from sound_check import offsets, weakest_phrase
from timeline import SR, timeline
from finish import mux

KIT = Path.home()/".codex/tools/media-tools/sound-kit"


class SoundTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="sound-regression-")
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.track = self.dir/"исходник.wav"
        self.noise = np.random.default_rng(250).normal(0,.05,5*SR)
        sf.write(self.track, self.noise, SR, subtype="PCM_24")
        self.sheet = self.dir/"cues.json"

    def render(self, seconds, cues, **opts):
        plan = dict(fps=30,duration_s=seconds,cues=cues,kit=str(KIT),room=False)
        if not opts:
            opts["voice"] = [{"file":str(self.track), "trim":True}]
        plan.update(opts)
        self.sheet.write_text(json.dumps(plan,ensure_ascii=False),encoding="utf-8")
        with patch.object(sys,"argv",["mix.py",str(self.sheet),"--out",str(self.dir)]), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            mix.main()
        return json.loads((self.dir/"mix-report.json").read_text(encoding="utf-8"))

    def video(self, seconds, source=None, af=None):
        out = self.dir/"out.mp4"
        pic = f"color=black:s=160x90:r=30:d={seconds},drawbox=0:0:iw:ih:color=white:t=fill:enable='gte(t,2)'"
        subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-f","lavfi","-i",pic,
                        "-i",str(source or self.dir/"mix.wav"),"-map","0:v","-map","1:a",
                        "-c:v","libx264","-preset","ultrafast","-crf","18","-c:a","aac","-b:a","256k",
                        *(["-af",af] if af else []),str(out)], check=True)
        return out

    def check(self, out, code):
        with patch.object(sys,"argv",["qa.py",str(out),"--audio",str(self.dir)]), \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as result:
            qa.main()
        report = json.loads((self.dir/"qa-report.json").read_text(encoding="utf-8"))
        fails = [r["check"] for r in report["results"] if r["status"] in ("FAIL","uncertain")]
        self.assertEqual(result.exception.code,code,report["results"])
        self.assertEqual(report["passed"],not code)
        return fails

    def test_bad_timings_ids_and_visual_are_blocked(self):
        c = dict(id="a",frame=60,sound="tap")
        for cues in ([dict(c,t=1.)],[dict(c,frame=120)],[c,c],[dict(c,visual="apear")],
                     [dict(c,align="typo")],[dict(c,frame=-1)]):
            with self.assertRaises(ValueError):
                timeline(dict(cues=cues,fps=30,duration_s=4))
        self.assertEqual(timeline(dict(cues=[dict(c,t=2)],fps=30,duration_s=4))[0]["time"],2)

    def test_rate_conversion_on_external_effects(self):
        lengths=[]
        for rate in (24000,44100,48000):
            path=self.dir/f"звук {rate}.wav"
            sf.write(path,.1*np.sin(2*np.pi*440*np.arange(rate)/rate),rate)
            x,_=mix.Kit(str(self.dir)).next(str(path),seed=100)
            lengths.append(len(x))
        self.assertEqual(len(set(lengths)),1)
        self.assertLess(abs(lengths[0]/SR-1),.021)

    def test_names_and_russian_lookup(self):
        self.assertNotEqual(sfx.slug("Щелчок"),sfx.slug("Удар"))
        choices=[]
        for query in ("тяжёлый металл","heavy metal"):
            with contextlib.redirect_stdout(io.StringIO()) as text:
                sfx.browse(str(KIT),"hit",query,2,None,None,None)
            choices.append(text.getvalue())
        self.assertEqual(choices[0],choices[1])
        self.assertIn("heavy-metal",choices[0])
        sfx.write_catalog(str(self.dir),[],["# Test","","Audio"],[])
        paths=[]
        for name in ("Щелчок","Удар"):
            path=self.dir/(name+".wav")
            sf.write(path,np.sin(2*np.pi*180*np.arange(20000)/SR)*np.exp(-np.arange(20000)/1500),SR)
            paths.append(str(path))
        with contextlib.redirect_stdout(io.StringIO()):
            sfx.add_files(paths,"tap",str(self.dir),[],"test")
        self.assertEqual(len(sfx.read_catalog(str(self.dir))["sounds"]),2)
        with self.assertRaises(SystemExit):
            sfx.add_files(paths,"tap",str(self.dir),[],"test")
        with self.assertRaises(SystemExit):
            sfx.build_library(str(Path(sfx.HERE)/"library.json"),str(self.dir))

    def test_short_signal_fade_and_edges(self):
        for n in (.25,.4,.8):
            rep=self.render(n,[],music={"file":str(self.track)})
            self.assertLessEqual(rep["master_gain_db"],24.01)
            self.assertEqual(sf.info(self.dir/"mix.wav").frames,round(SR*n))
        rep=self.render(1.,[dict(t=.995,id="tail",sound="whoosh",align="start")])
        self.assertTrue(rep["warnings"])
        self.assertEqual(len(rep["events"]),1)
        with self.assertRaises(ValueError):
            self.render(1,[],voice=[{"file":str(self.track)}])

    def test_attack_and_peak(self):
        x=np.zeros(SR); x[100:340]=.65; x[21000:23000]=1
        self.assertLess(mix.anchor(x,21100,{"sound":"hit"})[1],500)
        self.assertEqual(mix.anchor(x,21100,{"sound":"riser"})[1],21100)
        self.assertEqual(mix.anchor(x,21100,{"sound":"hit","align":"peak"})[1],21100)

    def test_known_absence_in_encoded_track_and_stale_sheet(self):
        self.render(4,[dict(id="click",frame=60,sound="click",visual="cut")])
        self.check(self.video(4),0)
        failed=self.check(self.video(4,self.dir/"stems/voice.wav"),1)
        self.assertTrue(any(name.startswith("encoded click") for name in failed))
        self.sheet.write_text("{}",encoding="utf-8")
        with self.assertRaises(ValueError):
            self.check(self.dir/"out.mp4",1)

    def test_short_delayed_clip(self):
        self.render(1,[])
        self.check(self.video(1),0)
        self.assertIn("offset",self.check(self.video(1,af="adelay=80:all=1,atrim=duration=1"),1))

    def test_timing_and_lost_tail(self):
        self.render(4,[dict(id="перелистнули",frame=60,sound="hit",weight="hero",visual="cut")])
        self.check(self.video(4),0)
        self.assertIn("offset",self.check(self.video(4,af="adelay=80:all=1,atrim=duration=4"),1))
        self.assertIn("audio length",self.check(self.video(4,af="atrim=duration=3.6"),1))
        self.assertIn("content",self.check(self.video(4,af="volume=enable='between(t,1.18,1.42)':volume=0"),1))

    def test_music_in_speech_pause_is_not_masking(self):
        voice = np.zeros((SR,2))
        music = np.ones_like(voice) * .3
        voice[SR//2:] = .1
        music[SR//2:] = .02
        self.assertGreater(weakest_phrase(voice,music)[1],12)
        music[SR//2:] = .2
        self.assertLess(weakest_phrase(voice,music)[1],0)
        self.assertIsNone(weakest_phrase(voice*0,music))

    def test_drift_vs_ambiguous(self):
        signal=np.random.default_rng(97).normal(0,.1,SR*12)
        stretched=resample_poly(signal,5001,5000)[:len(signal)]
        points=offsets(signal,stretched)
        self.assertGreaterEqual(len(points),3)
        self.assertGreater(points[-1][1]-points[0][1],48)
        self.assertFalse(offsets(np.zeros(SR),np.zeros(SR)))
        tone=np.sin(2*np.pi*500*np.arange(SR)/SR)
        self.assertFalse(offsets(tone,tone))

    def test_original_protection_and_non_overwrite(self):
        self.render(4,[])
        base=self.video(4)
        dest=self.dir/"kept.mp4"
        with self.assertRaisesRegex(ValueError,"retain"):
            mux(base,self.dir,dest)
        self.assertFalse(dest.exists())
        self.render(4,[],original={"file":str(base)})
        mux(base,self.dir,dest)
        self.check(dest,0)
        with self.assertRaisesRegex(ValueError,"exists"):
            mux(base,self.dir,dest)
        with self.assertRaises(ValueError):
            self.render(4,[],original={"file":str(base)},voice=[{"file":str(base)}])

    def test_music_match_or_fallback(self):
        x=np.sin(2*np.pi*330*np.arange(8*SR)/SR)[:,None]
        y,mark=fit_ending(x,5*SR,{"beats":[.5*i for i in range(1,16)]})
        self.assertEqual(len(y),5*SR)
        self.assertTrue(mark)
        self.assertIsNone(fit_ending(x,5*SR,{})[1])

    def test_planned_silence_and_insufficient_evidence(self):
        self.render(1,[],silence_ok=[[0,1]])
        self.check(self.video(1),0)
        self.render(1,[],silence_ok=[])
        self.assertIn("silence",self.check(self.video(1),1))
        self.render(.32,[])
        self.assertIn("loudness",self.check(self.video(.32),2))


if __name__ == "__main__":
    unittest.main()
