#!/usr/bin/env python3
"""Day 0 / Spike C: Audit VieNeu-TTS v3 Turbo teacher quality, speed, and PhoWhisper ceiling on GB10."""

import argparse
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

# 6-tone minimal-pair sets where all 6 syllables are real Vietnamese words.
TONE_SETS = [
    ("ma", ["ma", "mà", "má", "mả", "mã", "mạ"]),
    ("ba", ["ba", "bà", "bá", "bả", "bã", "bạ"]),
    ("la", ["la", "là", "lá", "lả", "lã", "lạ"]),
    ("ta", ["ta", "tà", "tá", "tả", "tã", "tạ"]),
    ("bo", ["bo", "bò", "bó", "bỏ", "bõ", "bọ"]),
    ("mơ", ["mơ", "mờ", "mớ", "mở", "mỡ", "mợ"]),
]
TONE_NAMES = ["ngang", "huyền", "sắc", "hỏi", "ngã", "nặng"]

# Stop-coda minimal pairs (sắc vs nặng with -p, -t, -c, -ch).
STOP_CODA_PAIRS = [
    ("mát", "sắc"), ("mạt", "nặng"),
    ("bác", "sắc"), ("bạc", "nặng"),
    ("cấp", "sắc"), ("cập", "nặng"),
    ("tốt", "sắc"), ("tột", "nặng"),
    ("sách", "sắc"), ("sạch", "nặng"),
    ("khóc", "sắc"), ("khọc", "nặng"),
]

# General & spoken-normalized Northern Vietnamese sentences.
GENERAL_SENTENCES = [
    "Hôm nay thời tiết Hà Nội mát mẻ, nắng nhẹ và không có mưa.",
    "Giá cổ phiếu hôm nay tăng bốn phẩy năm phần trăm, đạt một nghìn hai trăm năm mươi điểm.",
    "Chuyến tàu khởi hành lúc tám giờ ba mươi phút sáng tại ga Hà Nội.",
    "Bạn đã kiểm tra lại bản báo cáo tài chính quý ba chưa?",
    "Mỗi ngày em đều dậy sớm chạy bộ quanh hồ Hoàn Kiếm khoảng ba mươi phút.",
    "Xin lỗi, anh có thể nói chậm lại một chút để tôi ghi chép được không?",
    "Ngày hai mươi chín tháng mười một năm hai nghìn không trăm hai mươi sáu.",
    "Chiếc áo này có giá năm trăm năm mươi nghìn đồng, đã bao gồm thuế.",
    "Tiếng Việt có sáu thanh điệu rất rõ ràng, đặc biệt là thanh ngã và thanh nặng.",
    "Sau cơn mưa rào buổi chiều, bầu không khí trở nên trong lành và dễ chịu hơn hẳn.",
    "Công nghệ trí tuệ nhân tạo đang thay đổi cách con người làm việc và học tập mỗi ngày.",
    "Mùa thu ở miền Bắc có gió heo may, hoa sữa thơm nồng trên từng góc phố cổ.",
    "Đề nghị quý khách giữ trật tự và tắt chuông điện thoại trước khi buổi họp bắt đầu.",
    "Họ đã thảo luận kỹ lưỡng suốt hai tiếng đồng hồ nhưng vẫn chưa đi đến thống nhất.",
    "Nếu không có gì thay đổi, cuối tuần này cả nhà sẽ về quê thăm ông bà ngoại.",
    "Những người bạn cũ gặp lại nhau sau mười năm xa cách, ai nấy đều rưng rưng xúc động.",
    "Quá trình xử lý âm thanh trên trình duyệt đòi hỏi mô hình phải thật nhỏ gọn và nhanh.",
    "Ngôi nhà cũ nằm nép mình dưới tán cây bàng già bên con đường nhỏ yên tĩnh.",
    "Anh ấy luôn giữ thái độ bình tĩnh và lắng nghe cẩn thận trước khi đưa ra quyết định.",
    "Hãy bảo đảm rằng tất cả các tệp tin quan trọng đều đã được sao lưu an toàn.",
]


def extract_tone(word: str) -> str:
    """Classify a single Vietnamese syllable's orthographic tone from NFD combining marks."""
    nfd = unicodedata.normalize("NFD", word.lower())
    if "\u0300" in nfd:
        return "huyền"
    if "\u0301" in nfd:
        return "sắc"
    if "\u0309" in nfd:
        return "hỏi"
    if "\u0303" in nfd:
        return "ngã"
    if "\u0323" in nfd:
        return "nặng"
    return "ngang"


def normalize_for_cer(text: str) -> str:
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_eval_items():
    items = []
    idx = 0
    for family, words in TONE_SETS:
        for word, tone in zip(words, TONE_NAMES):
            items.append({
                "id": f"tone_{idx:03d}_{family}_{tone}",
                "category": "tone_minimal_pair",
                "text": f"Từ tiếp theo là {word}.",
                "target_word": word,
                "target_tone": tone,
            })
            idx += 1
    for word, tone in STOP_CODA_PAIRS:
        items.append({
            "id": f"stop_{idx:03d}_{word}",
            "category": "stop_coda_pair",
            "text": f"Từ tiếp theo là {word}.",
            "target_word": word,
            "target_tone": tone,
        })
        idx += 1
    for i, sent in enumerate(GENERAL_SENTENCES):
        items.append({
            "id": f"gen_{i:03d}",
            "category": "general",
            "text": sent,
            "target_word": None,
            "target_tone": None,
        })
    return items


def resample_to(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    from math import gcd
    g = gcd(orig_sr, target_sr)
    return resample_poly(audio, target_sr // g, orig_sr // g).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default=None, help="Preset voice name (auto-select Northern female if omitted)")
    parser.add_argument("--list-voices", action="store_true", help="Only list preset voices and exit")
    parser.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/spike_c"))
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on items for quick smoke test")
    args = parser.parse_args()

    from vieneu import Vieneu

    print("Loading VieNeu-TTS...")
    t0 = time.perf_counter()
    tts = Vieneu()
    print(f"Loaded VieNeu-TTS in {time.perf_counter() - t0:.2f}s (sample_rate={getattr(tts, 'sample_rate', 'unknown')})")

    voices = tts.list_preset_voices()
    print("\n=== Preset Voices ===")
    for label, vid in voices:
        print(f"  label={label!r:40s} id={vid!r}")

    if args.list_voices:
        return

    # Pick Northern female voice if not specified
    chosen_voice = args.voice
    if chosen_voice is None:
        for label, vid in voices:
            low = f"{label} {vid}".lower()
            if ("north" in low or "bắc" in low or "bac" in low or "hà nội" in low) and ("female" in low or "nữ" in low or "nu" in low):
                chosen_voice = vid
                break
        if chosen_voice is None:
            chosen_voice = voices[0][1]
    print(f"\nSelected voice: {chosen_voice!r}")

    items = build_eval_items()
    if args.limit > 0:
        items = items[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out_dir / "wav_24k"
    wav_dir.mkdir(exist_ok=True)

    # Warm-up
    _ = tts.infer("Xin chào.", voice=chosen_voice)

    # Generate all clips
    print(f"\nGenerating {len(items)} clips...")
    gen_start = time.perf_counter()
    total_audio_sec = 0.0
    sr_native = getattr(tts, "sample_rate", 48000)

    for item in items:
        t_clip = time.perf_counter()
        audio = tts.infer(item["text"], voice=chosen_voice)
        elapsed = time.perf_counter() - t_clip
        audio = np.asarray(audio, dtype=np.float32).squeeze()
        dur = len(audio) / sr_native
        total_audio_sec += dur
        audio_24k = resample_to(audio, sr_native, 24000)
        peak = float(np.max(np.abs(audio_24k))) if audio_24k.size else 0.0
        rms = float(np.sqrt(np.mean(audio_24k ** 2))) if audio_24k.size else 0.0
        wav_path = wav_dir / f"{item['id']}.wav"
        sf.write(wav_path, audio_24k, 24000)
        item.update({
            "wav_24k": str(wav_path),
            "duration_sec": round(dur, 3),
            "gen_sec": round(elapsed, 3),
            "peak": round(peak, 4),
            "rms": round(rms, 5),
            "clipped": peak > 0.995,
            "too_quiet": rms < 0.005,
        })

    total_gen_sec = time.perf_counter() - gen_start
    rtf = total_gen_sec / max(total_audio_sec, 1e-6)
    print(f"Generated {len(items)} clips ({total_audio_sec:.1f}s audio) in {total_gen_sec:.1f}s (RTF={rtf:.3f})")
    print(f"Estimated time to synthesize 10h audio (single-stream): {10.0 * rtf * 60:.1f} min")

    # Free TTS before loading PhoWhisper if desired
    del tts
    torch.cuda.empty_cache()

    print(f"\nLoading ASR: {args.asr_model}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.asr_model)
    asr = AutoModelForSpeechSeq2Seq.from_pretrained(args.asr_model, torch_dtype=dtype).to(device).eval()

    print("Transcribing generated clips...")
    for item in items:
        wav_24k, sr = sf.read(item["wav_24k"], dtype="float32")
        wav_16k = resample_to(wav_24k, sr, 16000)
        inputs = processor(wav_16k, sampling_rate=16000, return_tensors="pt")
        feats = inputs.input_features.to(device=device, dtype=dtype)
        with torch.inference_mode():
            pred_ids = asr.generate(feats, language="vi", task="transcribe", max_new_tokens=128)
        hyp = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        ref_norm = normalize_for_cer(item["text"])
        hyp_norm = normalize_for_cer(hyp)
        cer = jiwer.cer(ref_norm, hyp_norm)
        item["asr_text"] = hyp
        item["cer"] = round(float(cer), 4)

        if item["target_word"] is not None:
            hyp_words = hyp_norm.split()
            last_word = hyp_words[-1] if hyp_words else ""
            item["asr_target_word"] = last_word
            item["exact_word_match"] = last_word == normalize_for_cer(item["target_word"])
            item["asr_target_tone"] = extract_tone(last_word) if last_word else None
            item["tone_match"] = item["asr_target_tone"] == item["target_tone"]

    # Summarize
    gen_items = [x for x in items if x["category"] == "general"]
    pair_items = [x for x in items if x["category"] in ("tone_minimal_pair", "stop_coda_pair")]
    per_tone = {}
    for tone in TONE_NAMES:
        subset = [x for x in pair_items if x["target_tone"] == tone]
        if subset:
            per_tone[tone] = {
                "n": len(subset),
                "tone_acc": round(sum(x["tone_match"] for x in subset) / len(subset), 4),
                "word_acc": round(sum(x["exact_word_match"] for x in subset) / len(subset), 4),
            }

    summary = {
        "voice": chosen_voice,
        "asr_model": args.asr_model,
        "native_sr": sr_native,
        "total_clips": len(items),
        "total_audio_sec": round(total_audio_sec, 2),
        "total_gen_sec": round(total_gen_sec, 2),
        "rtf": round(rtf, 4),
        "est_10h_minutes": round(10.0 * rtf * 60.0, 1),
        "clipped_count": sum(x["clipped"] for x in items),
        "too_quiet_count": sum(x["too_quiet"] for x in items),
        "general_cer_mean": round(float(np.mean([x["cer"] for x in gen_items])), 4) if gen_items else None,
        "general_cer_median": round(float(np.median([x["cer"] for x in gen_items])), 4) if gen_items else None,
        "general_filter_yield_cer_lt_0_10": round(sum(x["cer"] < 0.10 for x in gen_items) / max(len(gen_items), 1), 4),
        "minimal_pair_tone_acc": round(sum(x["tone_match"] for x in pair_items) / max(len(pair_items), 1), 4),
        "minimal_pair_word_acc": round(sum(x["exact_word_match"] for x in pair_items) / max(len(pair_items), 1), 4),
        "per_tone": per_tone,
    }

    report = {"summary": summary, "items": items}
    report_path = args.out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also emit a lightweight HTML listening page
    rows = []
    for x in items:
        flag = ""
        if x["target_word"]:
            flag = "OK" if x["tone_match"] else f"MISMATCH ({x['target_tone']} -> {x['asr_target_tone']})"
        rows.append(
            f"<tr><td>{x['id']}</td><td>{x['text']}</td><td>{x['asr_text']}</td>"
            f"<td>{x['cer']:.3f}</td><td>{flag}</td>"
            f"<td><audio controls preload='none' src='wav_24k/{x['id']}.wav'></audio></td></tr>"
        )
    html = (
        "<!doctype html><meta charset='utf-8'><title>Spike C: VieNeu-TTS Teacher Audit</title>"
        "<style>body{font-family:system-ui;margin:20px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ddd;padding:6px;text-align:left}tr:nth-child(even){background:#f9f9f9}</style>"
        f"<h1>Spike C: VieNeu-TTS Teacher Audit ({chosen_voice})</h1>"
        f"<pre>{json.dumps(summary, ensure_ascii=False, indent=2)}</pre>"
        "<table><thead><tr><th>ID</th><th>Input</th><th>PhoWhisper ASR</th><th>CER</th><th>Tone</th><th>Audio</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    (args.out_dir / "index.html").write_text(html, encoding="utf-8")

    print("\n=== SPIKE C SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    mismatches = [x for x in pair_items if not x["tone_match"]]
    if mismatches:
        print(f"\nTone mismatches ({len(mismatches)}):")
        for x in mismatches:
            print(f"  {x['id']}: ref={x['target_word']}({x['target_tone']}) | asr={x['asr_text']!r} ({x['asr_target_tone']})")


if __name__ == "__main__":
    main()
