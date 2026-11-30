#!/usr/bin/env python3
"""v0.2.1: align + extract features for p-rich clips; drop clips where the teacher did not actually say p."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch, torchfcpe
from scipy.signal import resample_poly
from torchaudio.functional import forced_align
ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "scripts", "refs/tiny-voca/src"):
    sys.path.insert(0, str(ROOT / p))
from tiny_voca.losses import SpectralLoss
from tiny_voca_vi.align import AlignConfig, VietnameseCTCAligner
from tiny_voca_vi.g2p import ALIGNER_MAP, PHONE_SET, phonemize
from v02_prepare_voice import extract_acoustics


def p_margins(al, w, u):
    """CTC log-prob of p minus the best confusable consonant, per p onset (None if unaligned)."""
    vb, lab, isp = al.vocab, [], []
    for s, q in zip(u.symbols, u.syl_pos):
        if s in PHONE_SET:
            for k in ALIGNER_MAP[s]:
                lab.append(vb[k]); isp.append(s == "p" and q == 0)
    x = al.feature_extractor(resample_poly(w, 2, 3).astype(np.float32), sampling_rate=16000, return_tensors="pt").input_values.to(al.device)
    with torch.inference_mode():
        lp = torch.log_softmax(al.model(x).logits, -1).float().cpu()
    path, sc = forced_align(lp, torch.tensor([lab]), blank=al.blank_id)
    hit, prev = [], al.blank_id
    for f, l in enumerate(path[0].tolist()):
        if l != al.blank_id and l != prev:
            hit.append(f)
        prev = l
    if len(hit) != len(lab):
        return None, None
    out = []
    for j, f in enumerate(hit):
        if isp[j]:
            z = lp[0, max(0, f - 2): f + 3].max(0).values
            out.append(float(z[vb["p"]] - max(z[vb[c]] for c in ("b", "t", "k", "f", "h", "m", "v"))))
    return out, float(sc.mean())


if __name__ == "__main__":
    D = ROOT / "data/v021_quynh_anh_p"
    rows = [json.loads(l) for l in (D / "raw_manifest.jsonl").read_text().splitlines()]
    al = VietnameseCTCAligner(device="cuda", cfg=AlignConfig())
    sl, fc = SpectralLoss(24000).to("cuda"), torchfcpe.spawn_bundled_infer_model(device="cuda")
    keep, st = [], {"total": len(rows), "align_fail": 0, "bad_pause": 0, "weak_p": 0, "low_score": 0}
    for r in rows:
        w, _ = sf.read(r["wav"], dtype="float32"); u = phonemize(r["text"])
        try:
            d, info = al.align_utterance(w, u); pm, sc = p_margins(al, w, u)
        except Exception:
            st["align_fail"] += 1; continue
        if pm is None or not 40 <= info["frames"] <= 1400 or len(u.phoneme_ids) > 256:
            st["align_fail"] += 1; continue
        if info["has_bad_sp_pause"]:
            st["bad_pause"] += 1; continue
        if min(pm, default=0) < 0:
            st["weak_p"] += 1; continue
        if sc < -2.5:
            st["low_score"] += 1; continue
        keep.append({"id": r["id"], "text": r["text"], "voice": "Quỳnh Anh", "phoneme_ids": torch.tensor(u.phoneme_ids, dtype=torch.int16),
                     "tone_ids": torch.tensor(u.tone_ids, dtype=torch.int8), "syl_pos": torch.tensor(u.syl_pos, dtype=torch.int8),
                     "durations": torch.tensor(d, dtype=torch.int16), "frames": info["frames"], "duration_sec": r["duration_sec"],
                     **extract_acoustics(w, info["frames"], sl, fc, "cuda")})
    perm = np.random.default_rng(7).permutation(len(keep)); nv = 40
    torch.save([keep[i] for i in perm[nv:]], D / "train_aligned.pt"); torch.save([keep[i] for i in perm[:nv]], D / "val_aligned.pt")
    st.update(kept=len(keep), train_h=round(sum(keep[i]["duration_sec"] for i in perm[nv:]) / 3600, 2))
    print(json.dumps(st))
