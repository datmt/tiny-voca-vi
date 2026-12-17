#!/usr/bin/env python3
"""Render validation sentences four ways from the trained 2-voice model, to find where the
'auto-tuned' quality comes from: real recording; full text-only inference; real durations;
real durations + real pitch/voicing/energy. Also prints pitch-variation statistics."""
import sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "refs/tiny-voca/src"):
    sys.path.insert(0, str(ROOT / p))
from tiny_voca_vi.model import TinyVocaVi, ViModelConfig

out = ROOT / "artifacts/voxcpm_2voice_oracle"; out.mkdir(parents=True, exist_ok=True)
ck = torch.load(ROOT / "artifacts/voxcpm_2voice/ckpt_026000.pt", weights_only=False)
m = TinyVocaVi(ViModelConfig.from_dict(ck["config"])); m.load_state_dict(ck["model"]); m = m.cuda().eval()
stats = {}
EXTRA = set(sys.argv[1:])  # extra sentence ids to render
def wav(name, w, n):
    w = w[0, : n * 256].float().cpu().numpy(); pk = float(np.abs(w).max())
    sf.write(out / name, w * (0.98 / pk) if pk > 0.98 else w, 24000)
def pstats(lf, vo):
    lf = np.asarray(lf)[np.asarray(vo)]
    return (float(lf.std()), float(np.abs(np.diff(lf)).mean())) if len(lf) > 5 else None
with torch.inference_mode():
    for vid, voice in enumerate(("male1", "female2")):
        val = torch.load(ROOT / f"data/voxcpm_{voice}/val_aligned.pt", weights_only=False)
        for j, x in enumerate(val):
            L = lambda k: x[k].long()[None].cuda()
            p, t, sp, d = L("phoneme_ids"), L("tone_ids"), L("syl_pos"), L("durations")
            lens = torch.tensor([p.shape[1]]).cuda(); v = torch.tensor([vid]).cuda()
            n = int(x["frames"]); tgt = x["prosody"].float()[None].cuda()
            hid, tm = m.encode(p, t, sp, lens, v)
            # A: full text-only inference
            dur = m.predict_durations(hid, tm, t)
            fr, fm, fl = m.expand(hid, dur, tm, v); ph, pr = m.predict_prosody(fr, fm)
            ac = m.decode(ph, m.hard_prosody(pr), fm)
            wA = m.vocoder(ac, fl, fm, f0=m.frequency(pr[..., 0]), voicing_prob=torch.sigmoid(pr[..., 1]))
            stats.setdefault(voice, {"real": [], "pred": []})
            s1 = pstats(x["prosody"][:, 0].numpy(), x["prosody"][:, 1].numpy() > .5)
            s2 = pstats(pr[0, :, 0].float().cpu().numpy(), pr[0, :, 1].float().cpu().numpy() > 0)
            if s1 and s2: stats[voice]["real"].append(s1); stats[voice]["pred"].append(s2)
            if j % 30 != 0 and x["id"] not in EXTRA: continue
            fid = x["id"]
            sf.write(out / f"{fid}_real.wav", x["wave_int16"].astype(np.float32) / 32767, 24000)
            wav(f"{fid}_A_text_only.wav", wA, int(fl[0]))
            # B: real durations, predicted pitch
            fr, fm, fl = m.expand(hid, d, tm, v); ph, pr = m.predict_prosody(fr, fm)
            ac = m.decode(ph, m.hard_prosody(pr), fm)
            wav(f"{fid}_B_real_durations.wav", m.vocoder(ac, fl, fm, f0=m.frequency(pr[..., 0]), voicing_prob=torch.sigmoid(pr[..., 1])), n)
            # C: real durations + real pitch/voicing/energy
            ac = m.decode(ph, tgt, fm)
            wav(f"{fid}_C_real_pitch.wav", m.vocoder(ac, fl, fm, f0=m.frequency(tgt[..., 0]), voicing_prob=tgt[..., 1]), n)
for voice, d in stats.items():
    r, q = np.median(np.array(d["real"]), 0), np.median(np.array(d["pred"]), 0)
    print(f"{voice}: pitch std real {r[0]:.3f} vs predicted {q[0]:.3f} | frame-to-frame change real {r[1]:.4f} vs predicted {q[1]:.4f}  (clips {len(d['real'])})")
