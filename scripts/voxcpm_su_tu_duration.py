#!/usr/bin/env python3
"""Duration experiment for the 'su tu' pause (v0.2.3, PyTorch model). In the one sentence that sounds right, 'tu' is 23 frames
and 'su' 12-14; in the others 'su' is 16-19 and 'tu' 14-18. Variants override the durations of that pair only."""
import html, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "refs/tiny-voca/src")]
from tiny_voca_vi.model import TinyVocaVi, ViModelConfig
from tiny_voca_vi.g2p import phonemize
out = ROOT / "artifacts/voxcpm_2voice_sutu"; out.mkdir(parents=True, exist_ok=True)
TEXTS = {
 "su_tu_comma": "Khi lá cờ bay, hình ảnh sư tử càng thêm mạnh mẽ sống động.",
 "su_tu": "Hình ảnh sư tử càng thêm mạnh mẽ sống động.",
 "line3": "Lá cờ bên phải thêu một con sư tử bằng chỉ vàng đang nhe nanh múa vuốt, thần thái dũng mãnh.",
 "ok_sentence": "Trên đỉnh đầu sư tử, hai bên thêu một cặp dơi bằng tơ ngũ sắc đang tung cánh bay lượn.",
}
# (su vowel target, tu vowel target); None keeps the prediction
VARIANTS = [("base", None, None), ("su12", 12, None), ("su12_tu20", 12, 20), ("su10_tu22", 10, 22)]
ck = torch.load(ROOT / "artifacts/voxcpm_2voice/ckpt_026000.pt", weights_only=False)
m = TinyVocaVi(ViModelConfig.from_dict(ck["config"])); m.load_state_dict(ck["model"]); m = m.cuda().eval()
PAT = ["s", "ɯ", "<sp>", "t", "ɯ"]
def render(text, vid, su, tu):
    u = phonemize(text); L = lambda x: torch.tensor([x]).long().cuda()
    p, t, sp = L(u.phoneme_ids), L(u.tone_ids), L(u.syl_pos); lens = torch.tensor([p.shape[1]]).cuda(); v = torch.tensor([vid]).cuda()
    with torch.inference_mode():
        hid, tm = m.encode(p, t, sp, lens, v); dur = m.predict_durations(hid, tm, t)
        if su or tu:
            for i in range(len(u.symbols) - 4):
                if u.symbols[i:i + 5] == PAT:
                    if su: dur[0, i + 1] = su
                    if tu: dur[0, i + 4] = tu
        fr, fm, fl = m.expand(hid, dur, tm, v); ph, pr = m.predict_prosody(fr, fm)
        ac = m.decode(ph, m.hard_prosody(pr), fm)
        w = m.vocoder(ac, fl, fm, f0=m.frequency(pr[..., 0]), voicing_prob=torch.sigmoid(pr[..., 1]))
    return w[0, : int(fl[0]) * 256].float().cpu().numpy()
for vid, vn in ((0, "male"), (1, "female")):
    for k, t in TEXTS.items():
        for name, su, tu in VARIANTS:
            w = render(t, vid, su, tu); pk = float(np.abs(w).max())
            sf.write(out / f"{vn}_{k}_{name}.wav", w * (0.98 / pk) if pk > 0.98 else w, 24000)
rows = []
for vn in ("male", "female"):
    rows.append(f"<h2>{vn}</h2><table><tr><th>sentence</th>" + "".join(f"<th>{n}</th>" for n, _, _ in VARIANTS) + "</tr>")
    for k, t in TEXTS.items():
        rows.append(f"<tr><td>{html.escape(t)}</td>" + "".join(f'<td><audio controls preload="none" src="{vn}_{k}_{n}.wav"></audio></td>' for n, _, _ in VARIANTS) + "</tr>")
    rows.append("</table>")
(out / "index.html").write_text("""<!doctype html><meta charset=utf-8><title>sư tử durations</title>
<style>body{font:15px system-ui;margin:24px;max-width:1100px}table{border-collapse:collapse;margin-bottom:24px}td,th{border:1px solid #ccc;padding:6px 8px}td:first-child{max-width:380px}audio{width:200px}</style>
<h1>sư tử: vowel durations</h1>
<p>Frames are 10.7 ms. <b>base</b>: as predicted (sư 12-19, tử 14-23 frames; the sentence you called fine has tử at 23). <b>su12</b>: sư vowel 12 frames. <b>su12_tu20</b>: sư 12, tử 20. <b>su10_tu22</b>: sư 10, tử 22. Only these two vowels change.</p>
""" + "\n".join(rows), encoding="utf-8")
print("DONE", len(list(out.glob("*.wav"))))
