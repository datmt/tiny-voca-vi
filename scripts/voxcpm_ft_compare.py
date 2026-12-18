#!/usr/bin/env python3
"""Compare v0.2.3 with the coverage fine-tune: duration error on held-out clips (new coverage set and the original validation set),
the 'su tu' vowel lengths, and a listening page."""
import html, json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "refs/tiny-voca/src")]
from tiny_voca_vi.model import TinyVocaVi, ViModelConfig
from tiny_voca_vi.g2p import phonemize
out = ROOT / "artifacts/voxcpm_2voice_v024/compare"; out.mkdir(parents=True, exist_ok=True)
def load(p):
    ck = torch.load(p, weights_only=False, map_location="cpu"); m = TinyVocaVi(ViModelConfig.from_dict(ck["config"])); m.load_state_dict(ck["model"]); return m.eval()
M = {"v0.2.3": load(ROOT / "artifacts/voxcpm_2voice/ckpt_026000.pt"), "finetuned": load(ROOT / "artifacts/voxcpm_2voice_v024/ckpt_final.pt")}
V = set("aeiouɛɔəɯɤɐ")
def pred_dur(m, x, vid):
    L = lambda k: x[k].long()[None]
    p, t, sp = L("phoneme_ids"), L("tone_ids"), L("syl_pos")
    with torch.inference_mode():
        hid, tm = m.encode(p, t, sp, torch.tensor([p.shape[1]]), torch.tensor([vid])); return m.predict_durations(hid, tm, t)[0].numpy()
rep = {}
for tag, sets in (("coverage_val (unseen pairs)", {0: "voxcpm_cov_male1", 1: "voxcpm_cov_female2"}), ("original_val", {0: "voxcpm_male1", 1: "voxcpm_female2"}),
                  ("sutu_val", {0: "voxcpm_sutu_male1", 1: "voxcpm_sutu_female2"})):
    for vid, d in sets.items():
        val = torch.load(ROOT / f"data/{d}/val_aligned.pt", weights_only=False)
        for name, m in M.items():
            vow, tot = [], []
            for x in val:
                u = phonemize(x["text"]); real = x["durations"].numpy()
                if len(u.symbols) != len(real): continue
                pd = pred_dur(m, x, vid)
                for k, s in enumerate(u.symbols):
                    if s[0] in V and k + 1 < len(u.symbols) and u.symbols[k + 1] == "<sp>": vow.append(abs(int(pd[k]) - int(real[k])))
                tot.append(abs(int(pd.sum()) - int(real.sum())) / max(1, int(real.sum())))
            rep.setdefault(f"{tag} {'male' if vid == 0 else 'female'}", {})[name] = {"word_final_vowel_MAE_frames": round(float(np.mean(vow)), 2), "length_error_pct": round(100 * float(np.mean(tot)), 2), "n_vowels": len(vow)}
PAT = ["s", "ɯ", "<sp>", "t", "ɯ"]
TEXTS = {"su_tu_comma": "Khi lá cờ bay, hình ảnh sư tử càng thêm mạnh mẽ sống động.", "su_tu": "Hình ảnh sư tử càng thêm mạnh mẽ sống động.",
         "line3": "Lá cờ bên phải thêu một con sư tử bằng chỉ vàng đang nhe nanh múa vuốt, thần thái dũng mãnh.",
         "ok_sentence": "Trên đỉnh đầu sư tử, hai bên thêu một cặp dơi bằng tơ ngũ sắc đang tung cánh bay lượn.",
         "huynh_de": "Sử tiêu đầu, hôm nay phải xách được đầu heo rừng về cho huynh đệ đánh chén một trận túy lúy nhé!",
         "han_tu": "Phía trong cổng bày hai chiếc trường kỷ, tám hán tử chia ra ngồi hai bên.",
         "dai_bang": "Đừng nói là gà rừng, dẫu đại bàng cũng bị phát roi này của thiếu tiêu đầu đánh bổ nhào!",
         "control": "Hôm nay thời tiết Hà Nội mát mẻ, nắng nhẹ và không có mưa."}
vow = {}
def render(m, text, vid):
    u = phonemize(text); L = lambda x: torch.tensor([x]).long()
    with torch.inference_mode():
        w, d, fl = m.synthesize(L(u.phoneme_ids), L(u.tone_ids), L(u.syl_pos), torch.tensor([len(u.phoneme_ids)]), torch.tensor([vid]))
    d = d[0].numpy()
    for i in range(len(u.symbols) - 4):
        if u.symbols[i:i + 5] == PAT: vow[text] = (int(d[i + 1]), int(d[i + 4]))
    return w[0, : int(fl[0]) * 256].float().numpy()
rows = []
for vid, vn in ((0, "male"), (1, "female")):
    rows.append(f"<h2>{vn}</h2><table><tr><th>sentence</th><th>v0.2.3</th><th>finetuned</th><th>sư / tử frames (old → new)</th></tr>")
    for k, t in TEXTS.items():
        cells, fr = [], {}
        for name, m in M.items():
            w = render(m, t, vid); pk = float(np.abs(w).max()); sf.write(out / f"{vn}_{k}_{name}.wav", w * (0.98 / pk) if pk > 0.98 else w, 24000)
            cells.append(f'<td><audio controls preload="none" src="{vn}_{k}_{name}.wav"></audio></td>'); fr[name] = vow.get(t)
        info = f"{fr['v0.2.3']} → {fr['finetuned']}" if fr["v0.2.3"] else "-"
        rows.append(f"<tr><td>{html.escape(t)}</td>{''.join(cells)}<td>{info}</td></tr>")
        if fr["v0.2.3"]: rep.setdefault("su_tu_vowel_frames", {})[f"{vn}:{k}"] = {"v0.2.3": fr["v0.2.3"], "finetuned": fr["finetuned"]}
    rows.append("</table>")
(out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
(out / "index.html").write_text("""<!doctype html><meta charset=utf-8><title>Coverage fine-tune</title><style>body{font:14px system-ui;margin:24px;max-width:1100px}table{border-collapse:collapse;margin-bottom:20px}td,th{border:1px solid #ccc;padding:5px 8px}audio{width:210px}</style>
<h1>v0.2.3 against the coverage fine-tune</h1><p>PyTorch path (no minimum pauses at commas). The sentences are not in the fine-tune data.</p>""" + "".join(rows) + "<pre>" + html.escape(json.dumps(rep, ensure_ascii=False, indent=1)) + "</pre>", encoding="utf-8")
print(json.dumps(rep, ensure_ascii=False, indent=1))
