#!/usr/bin/env python3
"""Phase B.1: Audition all 5 remaining Apache-2.0 Northern female presets in VieNeu-TTS v3 Turbo
on 5 diverse sentences + score with PhoWhisper-medium + emit HTML audition page."""

import json
import re
import time
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

VOICES = [
    ("Trúc Ly", "Nữ · Bắc · Tự nhiên"),
    ("Ngọc Huyền", "Nữ · Bắc · Tự nhiên"),
    ("Ngọc Linh", "Nữ · Bắc · Kể chuyện"),
    ("Đoan Trang", "Nữ · Bắc · Tự nhiên"),
    ("Quỳnh Anh", "Nữ · Bắc · Đọc truyện"),
    ("Mai Anh", "Nữ · Bắc · Tin tức (v0.1 baseline)"),
]

SENTENCES = [
    ("news", "Tổng Bí thư, Chủ tịch nước Tô Lâm khẳng định Việt Nam ủng hộ và tin tưởng Campuchia sẽ tổ chức thành công Hội nghị cấp cao Pháp ngữ lần thứ hai mươi."),
    ("rhythm", "Mỗi ngày, em đều dậy sớm, chạy bộ quanh hồ Hoàn Kiếm khoảng ba mươi phút."),
    ("casual", "Chào bạn! Hôm nay bạn có khỏe không? Cuối tuần này mình đi uống cà phê ở phố cổ nhé!"),
    ("question", "Bạn đã kiểm tra lại bản báo cáo tài chính quý ba và gửi cho anh ấy chưa?"),
    ("tones", "Tiếng Việt có sáu thanh điệu rất rõ ràng: ma, mà, má, mả, mã, mạ; đặc biệt là thanh ngã và thanh nặng."),
]


def norm_cer(t: str) -> str:
    t = unicodedata.normalize("NFC", t.lower())
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    return re.sub(r"\s+", " ", t).strip()


def main():
    out_dir = Path("/home/dat/data/code/viii/artifacts/v02_voice_audition")
    wav_dir = out_dir / "wav_24k"
    wav_dir.mkdir(parents=True, exist_ok=True)

    from vieneu import Vieneu
    tts = Vieneu()
    sr = getattr(tts, "sample_rate", 48000)
    _ = tts.infer("Xin chào.", voice="Mai Anh", apply_watermark=False)

    records = []
    t0 = time.perf_counter()
    for v_idx, (voice, desc) in enumerate(VOICES):
        v_slug = f"v{v_idx}"
        row = {"voice": voice, "desc": desc, "slug": v_slug, "clips": []}
        for s_key, text in SENTENCES:
            a = np.asarray(tts.infer(text, voice=voice, apply_watermark=False), dtype=np.float32).squeeze()
            a24 = resample_poly(a, 1, sr // 24000).astype(np.float32) if sr == 48000 else a
            peak = float(np.max(np.abs(a24)))
            if peak > 0.95:
                a24 = a24 * (0.95 / peak)
            fname = f"{v_slug}_{s_key}.wav"
            sf.write(wav_dir / fname, a24, 24000)
            row["clips"].append({"key": s_key, "text": text, "file": fname, "dur_s": round(len(a24) / 24000.0, 2)})
        records.append(row)
    print(f"Generated {len(VOICES) * len(SENTENCES)} audition clips in {time.perf_counter() - t0:.1f}s")
    del tts
    torch.cuda.empty_cache()

    # Score CER with PhoWhisper-medium
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained("vinai/PhoWhisper-medium")
    asr = AutoModelForSpeechSeq2Seq.from_pretrained("vinai/PhoWhisper-medium", dtype=torch.float16).to(device).eval()

    for row in records:
        cers = []
        for c in row["clips"]:
            w24, _ = sf.read(wav_dir / c["file"], dtype="float32")
            w16 = resample_poly(w24, 2, 3).astype(np.float32)
            inp = proc(w16, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                ids = asr.generate(inp.input_features.to(device=device, dtype=torch.float16), language="vi", task="transcribe", max_new_tokens=128)
            hyp = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            cer = float(jiwer.cer(norm_cer(c["text"]), norm_cer(hyp)))
            c["asr"] = hyp
            c["cer"] = round(cer, 4)
            cers.append(cer)
        row["mean_cer"] = round(float(np.mean(cers)), 4)
        print(f"  {row['voice']:14s} ({row['desc']:32s}) | mean CER = {row['mean_cer']*100:.2f}%")

    (out_dir / "report.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build clean comparison matrix (Sentence rows x Voice columns)
    headers = "".join(f"<th>{r['voice']}<br><small>{r['desc']}<br>CER {r['mean_cer']*100:.2f}%</small></th>" for r in records)
    body_rows = []
    for s_idx, (s_key, text) in enumerate(SENTENCES):
        cells = ""
        for r in records:
            c = r["clips"][s_idx]
            cells += f"<td><audio controls preload='none' src='wav_24k/{c['file']}'></audio><br><small>{c['dur_s']}s · CER {c['cer']*100:.1f}%</small></td>"
        body_rows.append(f"<tr><td><b>{s_key}</b><br><small>{text}</small></td>{cells}</tr>")

    html = (
        "<!doctype html><meta charset='utf-8'><title>Phase B.1: Younger Northern Female Voice Audition</title>"
        "<style>body{font-family:system-ui;margin:20px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ddd;padding:8px;text-align:left;font-size:13px;vertical-align:top}"
        "th{background:#f4f4f4}audio{width:190px}</style>"
        "<h1>Phase B.1: Northern Female Voice Audition (Apache-2.0 VieNeu-TTS v3 Turbo)</h1>"
        "<p>Compare all 5 Northern female presets against v0.1 <b>Mai Anh</b> to pick our second (younger) voice.</p>"
        f"<table><thead><tr><th>Sentence</th>{headers}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"
    )
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
