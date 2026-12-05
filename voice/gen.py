"""Chip voice generator (Chatterbox, open source). Runs in GitHub Actions.

For every jobs/<id>.json without out/<id>/voice.wav, writes:
  out/<id>/voice.wav     24 kHz mono, natural pauses between sentences
  out/<id>/timing.json   {"sr","duration","segments":[{key,text,start,end,sentences:[{text,start,end}]}],"pills"}
  (same timing format the 716 kit's render.py reads)

Job file:
{"id":"2026-12-06-rules","voice":{"ref":"refs/chip_ref_deep.wav","exaggeration":0.6,"cfg":0.4},
 "lines":[["hook","Okay! Bills Sunday rules."],["r1","Rule one. Wings before kickoff."]],
 "pills":{"hook":"THE RULES","r1":"RULE #1"}}
voice.ref may be omitted (Chatterbox's built-in voice). exaggeration 0.25-2.0 (higher = more animated),
cfg 0.2-0.8 (lower = slower, more deliberate pacing).
"""
import glob, json, os, random, re, sys, traceback

import numpy as np
import soundfile as sf
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_model = None


def model():
    global _model
    if _model is None:
        from chatterbox.tts import ChatterboxTTS
        torch.set_num_threads(os.cpu_count() or 4)
        _model = ChatterboxTTS.from_pretrained(device="cpu")
    return _model


def trim(x, sr, thr=0.01, pad=0.04):
    idx = np.where(np.abs(x) > thr)[0]
    if not len(idx):
        return x
    a = max(0, idx[0] - int(pad * sr)); b = min(len(x), idx[-1] + int(pad * sr))
    return x[a:b]


SPOKEN_FIXES = [  # display text stays the same; this is only what Chip says
    (r"@716afterdark", "seven, one, six After Dark"),
    (r"\b716\b", "seven, one, six"),
    (r"\bWNY\b", "Western New York"),
    (r"\bBUF\b", "Buffalo"),
]


def spoken(text):
    for rx, rep in SPOKEN_FIXES:
        text = re.sub(rx, rep, text, flags=re.I)
    return text


DEFAULT_VOICE = {"exaggeration": 0.6, "cfg": 0.4}  # Tommy's pick (Dec 2026): voice A = Chatterbox built-in voice


def say(text, v):
    text = spoken(text)
    m = model()
    kw = {"exaggeration": float(v.get("exaggeration", 0.6)), "cfg_weight": float(v.get("cfg", 0.4))}
    if v.get("temperature"):
        kw["temperature"] = float(v["temperature"])
    ref = v.get("ref")
    if ref:
        kw["audio_prompt_path"] = os.path.join(ROOT, ref)
    wav = m.generate(text, **kw)
    return wav.squeeze(0).cpu().numpy().astype(np.float32), m.sr


def run_job(path):
    job = json.load(open(path))
    jid = job.get("id") or os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(ROOT, "out", jid)
    if os.path.exists(os.path.join(out, "voice.wav")):
        return
    os.makedirs(out, exist_ok=True)
    v = job.get("voice") or dict(DEFAULT_VOICE)
    random.seed(7)
    sr = 24000
    lead = float(job.get("lead", 0.05))
    audio = [np.zeros(int(lead * sr), np.float32)]
    t = lead
    segs = []
    for key, text in job["lines"]:
        sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
        seg = {"key": key, "text": text, "start": t, "sentences": []}
        for i, s in enumerate(sents):
            a, sr = say(s, v)
            a = trim(a, sr)
            seg["sentences"].append({"text": s, "start": t, "end": t + len(a) / sr})
            audio.append(a); t += len(a) / sr
            if i < len(sents) - 1:
                words = len(s.split())
                p = 0.40 if words <= 3 else (0.34 if s.endswith("?") else 0.24)
                p *= random.uniform(0.9, 1.1)
                audio.append(np.zeros(int(p * sr), np.float32)); t += p
        seg["end"] = t; segs.append(seg)
        p = float(job.get("gap", 0.42)) * random.uniform(0.9, 1.1)
        audio.append(np.zeros(int(p * sr), np.float32)); t += p
    audio.append(np.zeros(int(0.6 * sr), np.float32))
    full = np.concatenate(audio)
    peak = float(np.max(np.abs(full)) or 1.0)
    full = full / peak * 0.89
    sf.write(os.path.join(out, "voice.wav"), full, sr)
    json.dump({"sr": sr, "duration": len(full) / sr, "segments": segs, "pills": job.get("pills", {}),
               "voice": v}, open(os.path.join(out, "timing.json"), "w"), indent=1)
    print("done", jid, round(len(full) / sr, 1), "s")


if __name__ == "__main__":
    failed = 0
    for p in sorted(glob.glob(os.path.join(ROOT, "jobs", "*.json"))):
        try:
            run_job(p)
        except Exception as e:
            failed += 1
            jid = os.path.splitext(os.path.basename(p))[0]
            os.makedirs(os.path.join(ROOT, "out", jid), exist_ok=True)
            open(os.path.join(ROOT, "out", jid, "error.txt"), "w").write(traceback.format_exc())
            print("FAILED", jid, e)
    sys.exit(0)
