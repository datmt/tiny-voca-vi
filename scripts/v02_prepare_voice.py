#!/usr/bin/env python3
"""v0.2 Voice Data Pipeline (per voice):
1. Collect fresh punctuated Vietnamese sentences from wikimedia/wikipedia (20231101.vi, CC BY-SA 4.0)
   plus curated tone-rich & conversational/question sentences.
2. Synthesize target hours with VieNeu-TTS v3 Turbo (Apache-2.0, apply_watermark=False),
   resample 48 kHz -> 24 kHz, peak-normalize <= 0.95.
3. Optional batched PhoWhisper-medium CER filter (drops teacher slips > cer_max).
4. Offline CTC forced alignment (facebook/wav2vec2-lv-60-espeak-cv-ft) + automated bad-pause filter
   + GPU torchfcpe F0 & Slaney log-mel extraction."""

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchfcpe
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refs/tiny-voca/src"))
from tiny_voca.losses import SpectralLoss
from tiny_voca_vi.align import AlignConfig, VietnameseCTCAligner
from tiny_voca_vi.g2p import CODA_RULES, ONSET_RULES, phonemize, strip_tone

VI_ALLOWED_RE = re.compile(r"^[A-Za-zÀ-ỹà-ỹ\s,\.;:\?\!—]+$")
NUCLEUS_SET = {
    "i", "y", "ê", "e", "ư", "ơ", "â", "a", "ă", "u", "ô", "o",
    "ia", "iê", "ya", "yê", "ưa", "ươ", "ua", "uô",
}
BOT_PHRASES = (
    "là một loài", "là một chi", "trong họ ", "bọ cánh cứng",
    "miêu tả khoa học", "là một xã thuộc", "là một thôn thuộc",
    "là một làng thuộc", "mã bưu chính",
)


def is_strict_vi_word(w: str) -> bool:
    """Return True iff w decomposes cleanly as a native Vietnamese syllable."""
    low = unicodedata.normalize("NFC", w.lower())
    if len(low) > 7 or any(ch in low for ch in "fjwz"):
        return False
    base, _ = strip_tone(low)
    rest = base
    medial_w = False
    if rest == "gi" or (rest.startswith("gi") and len(rest) > 2 and rest[2] not in "aăâeêioôơuưy"):
        rest = "i" + rest[2:]
    elif rest.startswith("giê"):
        rest = "iê" + rest[3:]
    else:
        for pat, ph in ONSET_RULES:
            if rest.startswith(pat):
                if ph == "kw":
                    medial_w = True
                    rest = rest[len(pat):]
                    if not rest or rest[0] not in "aăâeêioôơuưy":
                        medial_w = False
                        rest = "u" + rest
                else:
                    rest = rest[len(pat):]
                break
    if not rest:
        return False
    coda = None
    for pat, ph in CODA_RULES:
        if rest.endswith(pat) and len(rest) > len(pat):
            coda = ph
            rest = rest[: -len(pat)]
            break
    if not medial_w and len(rest) >= 2:
        if rest[0] == "o" and rest[1] in "aăe":
            medial_w = True
            rest = rest[1:]
        elif rest[0] == "u" and rest[1] in "âêơy":
            medial_w = True
            rest = rest[1:]
    if coda is None and len(rest) >= 2:
        if rest in ("iêu", "yêu"):
            rest, coda = "iê", "w"
        elif rest == "ươi":
            rest, coda = "ươ", "j"
        elif rest == "ươu":
            rest, coda = "ươ", "w"
        elif rest == "uôi":
            rest, coda = "uô", "j"
        elif rest == "uyê":
            pass
        elif rest[-1] in ("i", "y") and rest not in ("ai", "ay", "ây", "oi", "ôi", "ơi", "ui", "ưi"):
            if rest[:-1] in ("a", "ă", "â", "o", "ô", "ơ", "u", "ư", "iê", "ươ", "uô"):
                coda = "j"
                rest = rest[:-1]
        elif rest in ("ai", "ay", "ây", "oi", "ôi", "ơi", "ui", "ưi"):
            coda = "j"
            rest = "ă" if rest == "ay" else rest[:-1]
        elif rest in ("ao", "au", "âu", "eo", "êu", "iu", "ưu"):
            coda = "w"
            rest = "ă" if rest == "au" else rest[:-1]
        elif rest == "uya":
            rest = "iê"
    return rest in NUCLEUS_SET

# Targeted tone-rich, open-nặng/huyền/hỏi/ngã, and conversational/question sentences
TONE_AND_DIALOGUE_SEEDS = [
    "Chào bạn, hôm nay bạn có khỏe không?",
    "Cuối tuần này mình rủ nhau đi uống cà phê ở phố cổ nhé!",
    "Bạn đã kiểm tra kỹ lại bản báo cáo sáng nay chưa?",
    "Thật vậy sao? Tin này vui quá đi mất!",
    "Xin lỗi, bạn có thể nhắc lại câu vừa rồi được không?",
    "Mẹ bảo tối nay cả nhà sẽ ăn bún chả và nem rán.",
    "Trời hôm nay mát mẻ quá, mình đi dạo quanh hồ một lát nhé.",
    "Anh ấy đi chợ mua mạ, mua mỡ, mua bọ cánh cứng làm mẫu vẽ.",
    "Cô mợ ở quê gửi lên một túi gạo tẻ, một lọ mật ong và ít lá vối.",
    "Ngoài ngõ có tiếng gõ cửa rất nhẹ, hình như là bác hàng xóm sang chơi.",
    "Em bé tập đọc từng chữ rõ ràng: ma, mà, má, mả, mã, mạ.",
    "Bác thợ mộc cưa gỗ rất khéo, từng đường nét đều gọn gàng và sắc sảo.",
    "Cả lớp cùng đọc to: ba, bà, bá, bả, bã, bạ; ta, tà, tá, tả, tã, tạ.",
    "Chiếc lá vàng nhẹ nhàng rơi xuống mặt hồ phẳng lặng buổi sớm mai.",
    "Bạn thích đi biển mùa hè hay lên núi ngắm mây mùa thu hơn?",
    "Chị ấy nói chuyện rất nhẹ nhàng, lễ phép và lúc nào cũng tươi cười.",
    "Hôm qua trời mưa to lắm, đường phố ngập hết cả bánh xe.",
    "Mình vừa đọc xong một cuốn truyện rất hay, kể về tuổi thơ ở làng quê Bắc Bộ.",
    "Này, đừng quên mang theo áo khoác nhé, tối nay trời trở lạnh đấy!",
    "Cảm ơn cậu nhiều lắm, không có cậu giúp thì mình chẳng biết xoay xở thế nào.",
    "Từ này đọc là bạ, còn từ kia đọc là bỏ, hai thanh điệu khác hẳn nhau.",
    "Đĩa đậu phụ rán giòn chấm mắm tôm pha chanh ớt thơm nức mũi.",
    "Bà ngoại ngồi khâu lại chiếc áo cũ dưới ánh đèn vàng ấm áp.",
    "Ông nội pha một ấm trà sen thơm ngát, mời khách ngồi nói chuyện rôm rả.",
    "Chiếc thuyền gỗ nhẹ lướt trên dòng sông xanh biếc giữa trưa hè yên ả.",
    "Học ngoại ngữ cần sự kiên trì mỗi ngày, chỉ mười lăm phút thôi cũng rất quý.",
    "Căn phòng nhỏ gọn gàng, sạch sẽ, có cửa sổ nhìn ra vườn hoa giấy đỏ rực.",
    "Ở ngã tư phía trước thường hay tắc đường vào giờ tan tầm buổi chiều.",
    "Sáng chủ nhật, quán phở đầu ngõ lúc nào cũng đông nghịt khách quen.",
    "Mọi người đều vỗ tay tán thưởng khi tiết mục văn nghệ vừa khép lại.",
]


def norm_cer(t: str) -> str:
    t = unicodedata.normalize("NFC", t.lower())
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    return re.sub(r"\s+", " ", t).strip()


def collect_wiki_sentences(
    target_count: int,
    shard_idx: int = 0,
    sentence_offset: int = 0,
    exclude_manifests: list[Path] | None = None,
) -> list[str]:
    api = HfApi()
    files = sorted(f for f in api.list_repo_files("wikimedia/wikipedia", repo_type="dataset") if f.startswith("20231101.vi/") and f.endswith(".parquet"))
    shard = files[shard_idx % len(files)]
    print(f"Loading Wikipedia VI shard: {shard} (CC BY-SA 4.0, offset={sentence_offset})...")
    local_pq = hf_hub_download("wikimedia/wikipedia", shard, repo_type="dataset")
    pf = pq.ParquetFile(local_pq)

    seen = set()
    for mf in (exclude_manifests or []):
        if mf.exists():
            for line in mf.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen.add(json.loads(line)["text"].lower())

    sentences: list[str] = []
    for s in TONE_AND_DIALOGUE_SEEDS:
        seen.add(s.lower())
        sentences.append(s)

    skipped = 0
    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        for article in batch.column("text").to_pylist():
            if not article or len(article) < 600:
                continue
            for para in article.split("\n"):
                para = para.strip()
                if len(para) < 50:
                    continue
                for raw in re.split(r"(?<=[.!?])\s+", para):
                    s = unicodedata.normalize("NFC", raw.strip())
                    s = re.sub(r"\([^)]*\)", "", s)
                    s = s.replace("–", "—").replace("…", ".")
                    s = re.sub(r"\s+", " ", s).strip()
                    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
                    if not s.endswith((".", "?", "!")):
                        continue
                    if not VI_ALLOWED_RE.match(s):
                        continue
                    if any(b in s.lower() for b in BOT_PHRASES):
                        continue
                    words = s.split()
                    if not (7 <= len(words) <= 24):
                        continue
                    if re.search(r"\b[A-Z]{2,}\b", s):
                        continue
                    toks = re.findall(r"[A-Za-zÀ-ỹà-ỹ]+", s)
                    if not toks or not all(is_strict_vi_word(w) for w in toks):
                        continue
                    key = s.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    if skipped < sentence_offset:
                        skipped += 1
                        continue
                    sentences.append(s)
                    if len(sentences) >= target_count:
                        return sentences
    return sentences


def extract_acoustics(wav_24k: np.ndarray, frames: int, spectral: SpectralLoss, fcpe, device: str):
    hop = 256
    wav_pad = np.pad(wav_24k, (0, frames * hop - len(wav_24k))).astype(np.float32)
    wave_t = torch.from_numpy(wav_pad).unsqueeze(0).to(device)
    with torch.inference_mode():
        log_mel = spectral.log_mel(wave_t)[0].transpose(0, 1)[:frames].cpu().half()

    wav_16k = resample_poly(wav_pad, 2, 3).astype(np.float32)
    audio_16k = torch.from_numpy(wav_16k).unsqueeze(0).unsqueeze(-1).to(device)
    with torch.inference_mode():
        f0_raw = fcpe.infer(
            audio_16k, sr=16000, decoder_mode="local_argmax", threshold=0.006,
            f0_min=50.0, f0_max=600.0, interp_uv=False, output_interp_target_length=frames,
        ).squeeze().cpu().numpy()
        f0_interp = fcpe.infer(
            audio_16k, sr=16000, decoder_mode="local_argmax", threshold=0.006,
            f0_min=50.0, f0_max=600.0, interp_uv=True, output_interp_target_length=frames,
        ).squeeze().cpu().numpy()

    f0_raw = np.atleast_1d(f0_raw)[:frames].astype(np.float32)
    f0_interp = np.clip(np.atleast_1d(f0_interp)[:frames].astype(np.float32), 50.0, 600.0)
    voiced = (f0_raw > 1.0).astype(np.float32)
    log_f0 = np.log(np.maximum(f0_interp, 1.0) / 200.0).astype(np.float32)
    rms = librosa.feature.rms(y=wav_pad, frame_length=1024, hop_length=hop, center=True, pad_mode="constant")[0, :frames]
    log_rms = np.log(np.maximum(rms, 1e-5)).astype(np.float32)
    prosody = np.stack((log_f0, voiced, (log_rms - (-4.0)) / 2.0), axis=-1).astype(np.float32)
    return {
        "wave_int16": (np.clip(wav_pad, -1.0, 1.0) * 32767.0).astype(np.int16),
        "mel_fp16": log_mel,
        "prosody": torch.from_numpy(prosody),
        "f0": torch.from_numpy(f0_interp),
    }


def filter_by_phowhisper(rows: list[dict], max_cer: float, device: str, batch_size: int = 32) -> tuple[list[dict], int]:
    print(f"Running batched PhoWhisper-medium CER filter (max_cer={max_cer}, batch={batch_size}) on {len(rows)} clips...")
    t0 = time.perf_counter()
    proc = AutoProcessor.from_pretrained("vinai/PhoWhisper-medium")
    asr = AutoModelForSpeechSeq2Seq.from_pretrained("vinai/PhoWhisper-medium", dtype=torch.float16).to(device).eval()

    kept = []
    dropped = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        wavs_16k = []
        for r in chunk:
            w24, _ = sf.read(r["wav"], dtype="float32")
            wavs_16k.append(resample_poly(w24, 2, 3).astype(np.float32))
        inp = proc(wavs_16k, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            pred_ids = asr.generate(inp.input_features.to(device=device, dtype=torch.float16), language="vi", task="transcribe", max_new_tokens=96)
        hyps = proc.batch_decode(pred_ids, skip_special_tokens=True)
        for r, hyp in zip(chunk, hyps):
            cer = float(jiwer.cer(norm_cer(r["text"]), norm_cer(hyp)))
            if cer <= max_cer:
                r["asr_cer"] = round(cer, 4)
                kept.append(r)
            else:
                dropped += 1
        if (start // batch_size + 1) % 25 == 0:
            print(f"  [asr {min(start+batch_size, len(rows)):4d}/{len(rows)}] kept={len(kept)} dropped={dropped} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del asr
    torch.cuda.empty_cache()
    print(f"PhoWhisper filter done in {time.perf_counter()-t0:.1f}s: kept={len(kept)}, dropped={dropped} ({dropped/max(len(rows),1)*100:.1f}%)")
    return kept, dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", required=True)
    parser.add_argument("--voice-tag", required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--sentence-offset", type=int, default=0)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--target-hours", type=float, default=4.5)
    parser.add_argument("--max-cer", type=float, default=0.0, help="If >0, filter clips via batched PhoWhisper-medium CER")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out_dir / "wav_24k"
    wav_dir.mkdir(exist_ok=True)
    manifest_path = args.out_dir / "raw_manifest.jsonl"

    existing_rows = []
    if manifest_path.exists():
        existing_rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    done_ids = {r["id"] for r in existing_rows}
    total_sec = sum(r["duration_sec"] for r in existing_rows)
    target_sec = args.target_hours * 3600.0
    print(f"[{args.voice}] Starting manifest: {len(existing_rows)} clips ({total_sec/3600:.2f}h / {args.target_hours:.2f}h)")

    if total_sec < target_sec:
        needed = int((target_sec - total_sec) / 3.0) + 1500
        sentences = collect_wiki_sentences(
            needed,
            shard_idx=args.shard_idx,
            sentence_offset=args.sentence_offset,
            exclude_manifests=args.exclude_manifest,
        )
        print(f"[{args.voice}] Collected {len(sentences)} sentences.")

        from vieneu import Vieneu
        tts = Vieneu()
        sr = getattr(tts, "sample_rate", 48000)
        _ = tts.infer("Xin chào.", voice=args.voice, apply_watermark=False)

        t0 = time.perf_counter()
        new_clips, new_sec = 0, 0.0
        with manifest_path.open("a", encoding="utf-8") as mf:
            for idx, text in enumerate(sentences):
                if total_sec >= target_sec:
                    break
                cid = f"{args.voice_tag}_{idx:06d}"
                if cid in done_ids:
                    continue
                try:
                    audio = tts.infer(text, voice=args.voice, apply_watermark=False)
                except Exception as e:
                    print(f"  skip {cid}: {e}")
                    continue
                audio = np.asarray(audio, dtype=np.float32).squeeze()
                if audio.size < sr * 1.0 or audio.size > sr * 14.0:
                    continue
                a24 = resample_poly(audio, 1, sr // 24000).astype(np.float32) if sr == 48000 else audio
                peak = float(np.max(np.abs(a24)))
                rms = float(np.sqrt(np.mean(a24 ** 2)))
                if rms < 0.005:
                    continue
                # Always peak-normalize <= 0.95 to guarantee zero hard-clipping artifacts!
                if peak > 0.95:
                    a24 = a24 * (0.95 / peak)
                    peak = 0.95
                wav_path = wav_dir / f"{cid}.wav"
                sf.write(wav_path, a24, 24000)
                dur = len(a24) / 24000.0
                row = {
                    "id": cid, "text": text, "wav": str(wav_path),
                    "duration_sec": round(dur, 3), "peak": round(peak, 4), "rms": round(rms, 5),
                    "voice": args.voice,
                }
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                existing_rows.append(row)
                total_sec += dur
                new_sec += dur
                new_clips += 1
                if new_clips % 250 == 0:
                    el = time.perf_counter() - t0
                    print(f"  [{args.voice} gen +{new_clips:4d}] total={total_sec/3600:.2f}h/{args.target_hours:.2f}h | el={el/60:.1f}m | RTF={el/max(new_sec,1e-6):.3f}", flush=True)
        del tts
        torch.cuda.empty_cache()
        print(f"[{args.voice}] Generation complete: {len(existing_rows)} clips ({total_sec/3600:.2f}h)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    asr_dropped = 0
    rows_to_align = existing_rows
    if args.max_cer > 0:
        rows_to_align, asr_dropped = filter_by_phowhisper(existing_rows, args.max_cer, device)

    print(f"[{args.voice}] Running CTC alignment + bad-pause filter + feature extraction on {len(rows_to_align)} clips...")
    aligner = VietnameseCTCAligner(device=device, cfg=AlignConfig())
    spectral = SpectralLoss(24000).to(device)
    fcpe = torchfcpe.spawn_bundled_infer_model(device=device)

    t1 = time.perf_counter()
    accepted = []
    stats = {"voice": args.voice, "total": len(existing_rows), "asr_dropped": asr_dropped, "aligned_ok": 0, "align_fail": 0, "bad_sp_pause_dropped": 0}
    for idx, row in enumerate(rows_to_align):
        utt = phonemize(row["text"])
        if len(utt.phoneme_ids) > 256:
            continue
        wav, sr = sf.read(row["wav"], dtype="float32")
        if sr != 24000:
            continue
        peak = float(np.max(np.abs(wav)))
        if peak > 0.95:
            wav = wav * (0.95 / peak)
        try:
            durations, info = aligner.align_utterance(wav, utt)
        except Exception:
            stats["align_fail"] += 1
            continue
        if info["has_bad_sp_pause"]:
            stats["bad_sp_pause_dropped"] += 1
            continue
        if info["frames"] < 40 or info["frames"] > 1400:
            continue
        ac = extract_acoustics(wav, info["frames"], spectral, fcpe, device)
        accepted.append({
            "id": row["id"], "text": row["text"], "voice": args.voice,
            "phoneme_ids": torch.tensor(utt.phoneme_ids, dtype=torch.int16),
            "tone_ids": torch.tensor(utt.tone_ids, dtype=torch.int8),
            "syl_pos": torch.tensor(utt.syl_pos, dtype=torch.int8),
            "durations": torch.tensor(durations, dtype=torch.int16),
            "frames": info["frames"], "duration_sec": row["duration_sec"],
            **ac,
        })
        stats["aligned_ok"] += 1
        if (idx + 1) % 300 == 0:
            print(f"  [{args.voice} prep {idx+1:4d}/{len(rows_to_align)}] ok={stats['aligned_ok']} bad_pause={stats['bad_sp_pause_dropped']} ({time.perf_counter()-t1:.1f}s)", flush=True)

    rng = np.random.default_rng(20261129)
    perm = rng.permutation(len(accepted))
    n_val = max(64, int(len(accepted) * 0.03))
    val_items = [accepted[i] for i in perm[:n_val]]
    train_items = [accepted[i] for i in perm[n_val:]]
    stats.update({
        "train_clips": len(train_items),
        "train_hours": round(sum(x["duration_sec"] for x in train_items) / 3600.0, 3),
        "val_clips": len(val_items),
        "val_hours": round(sum(x["duration_sec"] for x in val_items) / 3600.0, 3),
    })
    torch.save(train_items, args.out_dir / "train_aligned.pt")
    torch.save(val_items, args.out_dir / "val_aligned.pt")
    (args.out_dir / "prep_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== [{args.voice}] PREP SUMMARY ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
