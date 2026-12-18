#!/usr/bin/env python3
"""Voicing-floor experiment on the v0.2.3 voices (PyTorch model, no minimum pauses).
Inside vowel tokens the predicted voicing probability that drives the vocoder is raised to a floor, to test whether
mid-vowel voicing dips (creaky nang/hoi/nga tones) cause the audible 'pause' in words such as 'su tu' and 'huynh de'."""
import html, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "refs/tiny-voca/src")]
from tiny_voca_vi.model import TinyVocaVi, ViModelConfig
from tiny_voca_vi.g2p import phonemize

out = ROOT / "artifacts/voxcpm_2voice_voicing"; out.mkdir(parents=True, exist_ok=True)
VOICES = [(0, "male"), (1, "female")]
TEXTS = {
 "su_tu_comma": "Khi lá cờ bay, hình ảnh sư tử càng thêm mạnh mẽ sống động.",
 "su_tu": "Hình ảnh sư tử càng thêm mạnh mẽ sống động.",
 "huynh_de": "Sử tiêu đầu, hôm nay phải xách được đầu heo rừng về cho huynh đệ đánh chén một trận túy lúy nhé!",
 "huynh_de_short": "Hai người là huynh đệ tương tàn.",
 "han_tu": "Phía trong cổng bày hai chiếc trường kỷ, tám hán tử chia ra ngồi hai bên.",
 "dai_bang": "Đừng nói là gà rừng, dẫu đại bàng cũng bị phát roi này của thiếu tiêu đầu đánh bổ nhào!",
 "ngu_sac": "Trên đỉnh đầu sư tử, hai bên thêu một cặp dơi bằng tơ ngũ sắc đang tung cánh bay lượn.",
 "ha_noi": "Hôm nay thời tiết Hà Nội mát mẻ, nắng nhẹ và không có mưa.",
}
VARIANTS = [("base", None), ("floor80", 0.80), ("floor97", 0.97)]
VOWELS = set("aeiouɛɔəɯɤɐ")
ck = torch.load(ROOT / "artifacts/voxcpm_2voice/ckpt_026000.pt", weights_only=False)
m = TinyVocaVi(ViModelConfig.from_dict(ck["config"])); m.load_state_dict(ck["model"]); m = m.cuda().eval()

def render(text, vid, floor):
    u = phonemize(text); L = lambda x: torch.tensor([x]).long().cuda()
    p, t, sp = L(u.phoneme_ids), L(u.tone_ids), L(u.syl_pos); lens = torch.tensor([p.shape[1]]).cuda(); v = torch.tensor([vid]).cuda()
    with torch.inference_mode():
        hid, tm = m.encode(p, t, sp, lens, v); dur = m.predict_durations(hid, tm, t)
        fr, fm, fl = m.expand(hid, dur, tm, v); ph, pr = m.predict_prosody(fr, fm)
        ac = m.decode(ph, m.hard_prosody(pr), fm)
        vp = torch.sigmoid(pr[..., 1])
        if floor is not None:
            ends = dur[0].cumsum(0).cpu().numpy(); starts = ends - dur[0].cpu().numpy()
            for k, s in enumerate(u.symbols):
                if s[0] in VOWELS and ends[k] > starts[k]:
                    vp[0, int(starts[k]):int(ends[k])] = vp[0, int(starts[k]):int(ends[k])].clamp_min(floor)
        w = m.vocoder(ac, fl, fm, f0=m.frequency(pr[..., 0]), voicing_prob=vp)
    return w[0, : int(fl[0]) * 256].float().cpu().numpy()

for vid, vn in VOICES:
    for k, t in TEXTS.items():
        for name, fl in VARIANTS:
            w = render(t, vid, fl); pk = float(np.abs(w).max())
            sf.write(out / f"{vn}_{k}_{name}.wav", w * (0.98 / pk) if pk > 0.98 else w, 24000)

rows = []
for vn in ("male", "female"):
    rows.append(f"<h2>{vn}</h2><table><tr><th>sentence</th>" + "".join(f"<th>{n}</th>" for n, _ in VARIANTS) + "</tr>")
    for k, t in TEXTS.items():
        rows.append(f"<tr><td>{html.escape(t)}</td>" + "".join(f'<td><audio controls preload="none" src="{vn}_{k}_{n}.wav"></audio></td>' for n, _ in VARIANTS) + "</tr>")
    rows.append("</table>")
(out / "index.html").write_text("""<!doctype html><meta charset=utf-8><title>Voicing floor</title>
<style>body{font:15px system-ui;margin:24px;max-width:1100px}table{border-collapse:collapse;margin-bottom:24px}td,th{border:1px solid #ccc;padding:6px 8px;vertical-align:middle}td:first-child{max-width:380px}audio{width:230px}</style>
<h1>Voicing floor inside vowels</h1>
<p><b>base</b>: model as is (PyTorch, so no minimum pauses at punctuation). <b>floor80</b>: voicing probability inside vowels is at least 0.80. <b>floor97</b>: at least 0.97 (vowels fully voiced). Pitch, durations and the acoustic features are unchanged. Listen for the pause in <i>sư tử</i>, <i>huynh đệ</i>, <i>hán tử</i>, and whether the nặng/hỏi/ngã syllables lose their natural creak.</p>
""" + "\n".join(rows), encoding="utf-8")
print("VOICING DONE", len(list(out.glob("*.wav"))), "wavs")
