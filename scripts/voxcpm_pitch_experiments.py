#!/usr/bin/env python3
"""Two listening experiments on the v0.2.3 voices.
1. Pitch-shift sweep 0..+4 semitones through the released ONNX file.
2. Pitch variation: small smooth random wobble or per-frame jitter added to the predicted pitch that drives the
   vocoder (PyTorch model; the acoustic conditioning is left as predicted)."""
import sys
from pathlib import Path
import numpy as np, onnxruntime as ort, soundfile as sf, torch
from scipy.ndimage import gaussian_filter1d
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "refs/tiny-voca/src")]
from tiny_voca_vi.model import TinyVocaVi, ViModelConfig
from tiny_voca_vi.g2p import phonemize, stress_features

out = ROOT / "artifacts/voxcpm_2voice_pitch"; out.mkdir(parents=True, exist_ok=True)
VOICES = [(0, "male"), (1, "female")]
TEXTS = {"ha_noi": "Hôm nay thời tiết Hà Nội mát mẻ, nắng nhẹ và không có mưa.",
         "hoan_kiem": "Mỗi ngày em đều dậy sớm chạy bộ quanh hồ Hoàn Kiếm khoảng ba mươi phút.",
         "sau_thanh": "Tiếng Việt có sáu thanh điệu rất rõ ràng, đặc biệt là thanh ngã và thanh nặng."}
SHIFTS = [0, 1, 2, 3, 4]
def save(name, w):
    pk = float(np.abs(w).max()); sf.write(out / name, w * (0.98 / pk) if pk > 0.98 else w, 24000)

# 1. ONNX sweep
sess = ort.InferenceSession(str(ROOT / "artifacts/voxcpm_2voice/release/tiny-voca-vi-v0.2.3-hnvocos-fp16.onnx"), providers=["CPUExecutionProvider"])
for vid, vn in VOICES:
    for k, t in TEXTS.items():
        u = phonemize(t)
        for s in SHIFTS:
            feed = {"phoneme_ids": np.array([u.phoneme_ids], np.int64), "tone_ids": np.array([u.tone_ids], np.int64),
                    "syl_pos": np.array([u.syl_pos], np.int64), "voice_id": np.array([vid], np.int64),
                    "speed": np.array([1.0], np.float32), "pitch_shift": np.array([float(s)], np.float32),
                    "pause": np.array([1.0], np.float32), "stress": np.array([stress_features(u)], np.float32)}
            save(f"sweep_{vn}_{k}_{s}.wav", sess.run(None, feed)[0][0])

# 2. pitch variation (PyTorch)
ck = torch.load(ROOT / "artifacts/voxcpm_2voice/ckpt_026000.pt", weights_only=False)
m = TinyVocaVi(ViModelConfig.from_dict(ck["config"])); m.load_state_dict(ck["model"]); m = m.cuda().eval()
VARIANTS = [("base", None), ("wobble15", ("slow", 15)), ("wobble30", ("slow", 30)), ("jitter8", ("fast", 8))]
def delta(kind, cents, n, rng):
    z = rng.standard_normal(n)
    if kind == "slow":
        z = gaussian_filter1d(z, 3.0)       # about 5 Hz wobble
    z = z / z.std()
    return torch.tensor(z * cents / 1200 * np.log(2), dtype=torch.float32)
with torch.inference_mode():
    for vid, vn in VOICES:
        for k, t in TEXTS.items():
            u = phonemize(t); L = lambda a: torch.tensor([a], dtype=torch.long).cuda()
            p, tn, sp = L(u.phoneme_ids), L(u.tone_ids), L(u.syl_pos); lens = torch.tensor([p.shape[1]]).cuda(); v = torch.tensor([vid]).cuda()
            hid, tm = m.encode(p, tn, sp, lens, v); dur = m.predict_durations(hid, tm, tn)
            fr, fm, fl = m.expand(hid, dur, tm, v); ph, pr = m.predict_prosody(fr, fm)
            ac = m.decode(ph, m.hard_prosody(pr), fm)
            for name, spec in VARIANTS:
                lf = pr[..., 0].clone()
                if spec: lf = lf + delta(*spec, lf.shape[1], np.random.default_rng(7)).cuda()[None]
                w = m.vocoder(ac, fl, fm, f0=m.frequency(lf), voicing_prob=torch.sigmoid(pr[..., 1]))
                save(f"var_{vn}_{k}_{name}.wav", w[0, : int(fl[0]) * 256].float().cpu().numpy())

# page
def table(title, note, cols, key):
    rows = ""
    for vid, vn in VOICES:
        for k, t in TEXTS.items():
            cells = "".join(f"<td><audio controls preload='none' src='{key}_{vn}_{k}_{c}.wav'></audio></td>" for c, _ in cols)
            rows += f"<tr><td>{vn}</td><td>{t}</td>{cells}</tr>"
    head = "".join(f"<th>{n}</th>" for _, n in cols)
    return f"<h2>{title}</h2><p>{note}</p><table><thead><tr><th>Voice</th><th>Text</th>{head}</tr></thead><tbody>{rows}</tbody></table>"
html = ("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>Pitch experiments</title>"
        "<style>body{font-family:system-ui;margin:20px}table{border-collapse:collapse;width:100%;margin-bottom:30px}th,td{border:1px solid #ddd;padding:6px;font-size:13px;text-align:left}audio{width:150px}</style>"
        "<h1>Auto-tune experiments (v0.2.3)</h1>"
        + table("1. Pitch shift sweep", "Released ONNX file. Columns are semitones added to the pitch.", [(str(s), f"+{s} st" if s else "0 (default)") for s in SHIFTS], "sweep")
        + table("2. Pitch variation", "PyTorch model (same as the earlier listening page, so its default may differ slightly from the ONNX). wobble = slow random pitch drift of the given size in cents; jitter8 = 8 cents of per-frame random change.",
                [("base", "baseline"), ("wobble15", "wobble 15 cents"), ("wobble30", "wobble 30 cents"), ("jitter8", "jitter 8 cents")], "var"))
(out / "index.html").write_text(html, encoding="utf-8")
print("PITCH EXPERIMENTS DONE", len(list(out.glob("*.wav"))), "wavs")
