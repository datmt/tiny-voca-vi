#!/usr/bin/env python3
"""Weight-only quantisation test on the v0.2.3 two-voice model (PyTorch, simulated: weights are rounded and expanded back).
Formats: int8 (per output channel), int4 and FP4/E2M1 (groups of 32 along the input dimension, one FP16 scale per group).
Scores: log-mel distance to the FP16 output with real durations (validation clips), PhoWhisper CER and tone accuracy on the
release eval set, and a listening page."""
import copy, html, json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch, jiwer, torchaudio
from scipy.signal import resample_poly
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "refs/tiny-voca/src")]
from tiny_voca_vi.model import TinyVocaVi, ViModelConfig
from tiny_voca_vi.g2p import phonemize
import voxcpm_train_2voice as T
out = ROOT / "artifacts/voxcpm_2voice_quant"; out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
ck = torch.load(ROOT / "artifacts/voxcpm_2voice/ckpt_026000.pt", weights_only=False, map_location="cpu")
base = TinyVocaVi(ViModelConfig.from_dict(ck["config"])); base.load_state_dict(ck["model"]); base.eval()
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6]); FP4 = torch.cat([-FP4.flip(0)[:-1], FP4])
def q_int8(w):
    r = w.reshape(w.shape[0], -1); s = r.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
    return ((r / s).round().clamp(-127, 127) * s).reshape(w.shape)
def grouped(w, fn, g=32):
    r = w.reshape(w.shape[0], -1); n = r.shape[1]; pad = (-n) % g
    r = torch.nn.functional.pad(r, (0, pad)).reshape(r.shape[0], -1, g)
    s = (r.abs().amax(-1, keepdim=True).clamp_min(1e-8)).half().float()
    q = fn(r, s)
    return q.reshape(w.shape[0], -1)[:, :n].reshape(w.shape)
def q_int4(w): return grouped(w, lambda r, s: ((r / (s / 7)).round().clamp(-8, 7) * (s / 7)))
def q_fp4(w):
    def f(r, s):
        x = r / (s / 6); idx = (x.unsqueeze(-1) - FP4).abs().argmin(-1); return FP4[idx] * (s / 6)
    return grouped(w, f)
def quantised(fmt, skip_vocoder=False):
    m = copy.deepcopy(base); fn = {"int8": q_int8, "int4": q_int4, "fp4": q_fp4}[fmt]; n = tot = 0
    for name, mod in m.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d, nn.ConvTranspose1d)) and not (skip_vocoder and name.startswith("vocoder")):
            with torch.no_grad(): mod.weight.copy_(fn(mod.weight.data.float()))
            n += mod.weight.numel()
    tot = sum(p.numel() for p in m.parameters())
    return m.eval(), n, tot
VARIANTS = [("fp16", None, False), ("int8", "int8", False), ("int4", "int4", False), ("fp4", "fp4", False),
            ("int4_keep_vocoder", "int4", True), ("fp4_keep_vocoder", "fp4", True)]
models = {}
for name, fmt, skip in VARIANTS:
    if fmt is None: models[name] = (base, 0, sum(p.numel() for p in base.parameters()))
    else: models[name] = quantised(fmt, skip)
    print(name, "quantised weights", models[name][1], "of", models[name][2], flush=True)

mel = torchaudio.transforms.MelSpectrogram(24000, 1024, 1024, 256, n_mels=80)
logmel = lambda w: torch.log(mel(w).clamp_min(1e-5))
res = {n: {} for n, *_ in VARIANTS}
# 1. mel distance with real durations (validation clips)
with torch.inference_mode():
    for vid, voice in enumerate(("male1", "female2")):
        val = torch.load(ROOT / f"data/voxcpm_{voice}/val_aligned.pt", weights_only=False)[:40]
        ref = {}
        for name, _, _ in VARIANTS:
            m = models[name][0]; ds = []
            for j, x in enumerate(val):
                L = lambda k: x[k].long()[None]
                p, t, sp, d = L("phoneme_ids"), L("tone_ids"), L("syl_pos"), L("durations")
                v = torch.tensor([vid]); hid, tm = m.encode(p, t, sp, torch.tensor([p.shape[1]]), v)
                fr, fm, fl = m.expand(hid, d, tm, v); ph, pr = m.predict_prosody(fr, fm)
                ac = m.decode(ph, m.hard_prosody(pr), fm)
                w = m.vocoder(ac, fl, fm, f0=m.frequency(pr[..., 0]), voicing_prob=torch.sigmoid(pr[..., 1]))[0, : int(fl[0]) * 256].float()
                if name == "fp16": ref[j] = w
                else:
                    a, b = logmel(w), logmel(ref[j]); n = min(a.shape[-1], b.shape[-1]); ds.append(float((a[..., :n] - b[..., :n]).abs().mean()))
            if name != "fp16": res[name][f"mel_dist_{voice}"] = round(float(np.mean(ds)), 4)
# 2. ASR scores (free running)
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
dev = "cuda"
try:
    asr = AutoModelForSpeechSeq2Seq.from_pretrained("vinai/PhoWhisper-medium", dtype=torch.float16).to(dev).eval()
except Exception as e:
    print("GPU unavailable, ASR on CPU:", str(e)[:80]); dev = "cpu"; asr = AutoModelForSpeechSeq2Seq.from_pretrained("vinai/PhoWhisper-medium", dtype=torch.float32).eval()
proc = AutoProcessor.from_pretrained("vinai/PhoWhisper-medium"); dt = torch.float16 if dev == "cuda" else torch.float32
items = json.loads((ROOT / "artifacts/spike_c_mai_anh/report.json").read_text(encoding="utf-8"))["items"]
def synth(m, text, vid):
    u = phonemize(text); L = lambda x: torch.tensor([x]).long()
    with torch.inference_mode():
        w, _, fl = m.synthesize(L(u.phoneme_ids), L(u.tone_ids), L(u.syl_pos), torch.tensor([len(u.phoneme_ids)]), torch.tensor([vid]))
    return w[0, : int(fl[0]) * 256].float().numpy()
for name, _, _ in VARIANTS:
    m = models[name][0]
    for vid, vn in enumerate(("male", "female")):
        gen, ok = [], []
        for it in items:
            w = synth(m, it["text"], vid); pk = np.abs(w).max(); w = w * (0.98 / pk) if pk > 0.98 else w
            x = proc(resample_poly(w, 2, 3).astype(np.float32), sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode(): ids = asr.generate(x.input_features.to(dev, dt), language="vi", task="transcribe", max_new_tokens=128)
            hyp = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            if it["category"] == "general": gen.append(float(jiwer.cer(T.norm_cer(it["text"]), T.norm_cer(hyp))))
            else:
                hw = T.norm_cer(hyp).split(); ok.append(bool(hw) and T.extract_tone(hw[-1]) == it["target_tone"])
        res[name][f"cer_{vn}"] = round(float(np.mean(gen)), 4); res[name][f"tone_acc_{vn}"] = round(float(np.mean(ok)), 4)
    print(name, json.dumps(res[name]), flush=True)
# 3. listening clips
TEXTS = {"ho_hoan_kiem": "Mỗi ngày em đều dậy sớm chạy bộ quanh hồ Hoàn Kiếm khoảng ba mươi phút.",
         "sau_thanh": "Tiếng Việt có sáu thanh điệu rất rõ ràng, đặc biệt là thanh ngã và thanh nặng.",
         "su_tu": "Hình ảnh sư tử càng thêm mạnh mẽ sống động.",
         "ngu_sac": "Trên đỉnh đầu sư tử, hai bên thêu một cặp dơi bằng tơ ngũ sắc đang tung cánh bay lượn."}
for vid, vn in enumerate(("male", "female")):
    for k, t in TEXTS.items():
        for name, _, _ in VARIANTS:
            w = synth(models[name][0], t, vid); pk = np.abs(w).max(); sf.write(out / f"{vn}_{k}_{name}.wav", w * (0.98 / pk) if pk > 0.98 else w, 24000)
bits = {"fp16": 16, "int8": 8, "int4": 4.5, "fp4": 4.5, "int4_keep_vocoder": None, "fp4_keep_vocoder": None}
for name, _, _ in VARIANTS:
    n, tot = models[name][1], models[name][2]
    b = bits[name] if bits[name] else 4.5
    res[name]["quantised_params"] = n; res[name]["approx_weight_MB"] = round(((tot - n) * 16 + n * (b if name != "fp16" else 16)) / 8 / 1e6, 2)
res["fp16"]["approx_weight_MB"] = round(models["fp16"][2] * 2 / 1e6, 2)
(out / "report.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
rows = ["<tr><th>variant</th>" + "".join(f"<th>{k}</th>" for k in res["int8"]) + "</tr>"]
for n in res: rows.append(f"<tr><td>{n}</td>" + "".join(f"<td>{res[n].get(k, '-')}</td>" for k in res["int8"]) + "</tr>")
aud = []
for vn in ("male", "female"):
    aud.append(f"<h2>{vn}</h2><table><tr><th>sentence</th>" + "".join(f"<th>{n}</th>" for n, *_ in VARIANTS) + "</tr>")
    for k, t in TEXTS.items(): aud.append(f"<tr><td>{html.escape(t)}</td>" + "".join(f'<td><audio controls preload="none" src="{vn}_{k}_{n}.wav"></audio></td>' for n, *_ in VARIANTS) + "</tr>")
    aud.append("</table>")
(out / "index.html").write_text("""<!doctype html><meta charset=utf-8><title>Quantisation test</title>
<style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse;margin-bottom:20px}td,th{border:1px solid #ccc;padding:5px 7px}audio{width:150px}</style>
<h1>Weight-only quantisation of v0.2.3 (simulated)</h1><p>mel_dist: mean absolute log-mel difference to fp16, real durations (0 = identical). Sizes count learned weights only; the 4.2 MB of fixed tables are not included.</p>
<table>""" + "".join(rows) + "</table>" + "".join(aud), encoding="utf-8")
print("QUANT DONE")
