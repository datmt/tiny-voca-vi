#!/usr/bin/env python3
"""Spike B0 (Part 2): Fetch clean punctuated Vietnamese sentences from vi.wikipedia (CC BY-SA 4.0)
and synthesize ~1 hour of Mai Anh (VieNeu-TTS v3 Turbo, Apache-2.0) 24 kHz audio on GB10."""

import argparse
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

WIKI_TOPICS = [
    "Hà Nội", "Hồ Hoàn Kiếm", "Phở", "Áo dài", "Vịnh Hạ Long", "Sông Hồng",
    "Lịch sử Việt Nam", "Tiếng Việt", "Ẩm thực Việt Nam", "Trà Việt Nam",
    "Cà phê Việt Nam", "Tết Nguyên Đán", "Bánh chưng", "Văn Miếu - Quốc Tử Giám",
    "Chùa Một Cột", "Cầu Long Biên", "Sapa", "Ninh Bình", "Tràng An",
    "Hải Phòng", "Đà Nẵng", "Huế", "Hội An", "Thành phố Hồ Chí Minh",
    "Đà Lạt", "Phú Quốc", "Đồng bằng sông Cửu Long", "Trường Sơn",
    "Nguyễn Du", "Truyện Kiều", "Hồ Xuân Hương", "Xuân Diệu", "Nam Cao",
    "Trịnh Công Sơn", "Bóng đá Việt Nam", "Nông nghiệp Việt Nam",
    "Kinh tế Việt Nam", "Giáo dục Việt Nam", "Giao thông Việt Nam",
    "Trí tuệ nhân tạo", "Khoa học máy tính", "Âm nhạc Việt Nam",
    "Gốm Bát Tràng", "Lụa Vạn Phúc", "Chèo", "Ca trù", "Quan họ",
    "Múa rối nước", "Rừng quốc gia Cúc Phương", "Động Phong Nha",
]

VI_ALLOWED_RE = re.compile(
    r"^[A-Za-zÀ-ỹà-ỹ0-9\s,\.;:\?\!\-\(\)]+$"
)
HAS_DIGITS_RE = re.compile(r"\d")


def fetch_wiki_sentences(target_count: int = 800) -> list[str]:
    sentences = []
    seen = set()
    headers = {"User-Agent": "TinyVocaViResearch/0.1 (local TTS validation)"}

    for topic in WIKI_TOPICS:
        if len(sentences) >= target_count:
            break
        params = urllib.parse.urlencode({
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "titles": topic,
            "format": "json",
            "redirects": 1,
        })
        url = f"https://vi.wikipedia.org/w/api.php?{params}"
        try:
            req = urllib.request.Request(url, headers=headers)
            data = json.loads(urllib.request.urlopen(req, timeout=10).read().decode("utf-8"))
        except Exception as e:
            print(f"  wiki skip {topic}: {e}")
            continue

        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            extract = page.get("extract", "")
            if not extract:
                continue
            for para in extract.split("\n"):
                para = para.strip()
                if not para or para.startswith("="):
                    continue
                # Split on sentence-ending punctuation
                for raw in re.split(r"(?<=[.!?])\s+", para):
                    s = unicodedata.normalize("NFC", raw.strip())
                    # Drop parenthetical foreign/IPA notes & numeric-heavy encyclopedic lines
                    s = re.sub(r"\([^)]*\)", "", s)
                    s = re.sub(r"\s+", " ", s).strip()
                    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
                    if HAS_DIGITS_RE.search(s):
                        continue
                    if not s.endswith((".", "?", "!")):
                        continue
                    words = s.split()
                    if not (8 <= len(words) <= 24):
                        continue
                    if not VI_ALLOWED_RE.match(s):
                        continue
                    # Avoid uppercase acronyms or heavy English words (require Vietnamese diacritics density)
                    if re.search(r"\b[A-Z]{2,}\b", s):
                        continue
                    diacritic_chars = sum(1 for ch in s if ord(ch) > 127)
                    if diacritic_chars < max(4, len(words) // 2):
                        continue
                    key = s.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    sentences.append(s)
                    if len(sentences) >= target_count:
                        break
    return sentences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="Mai Anh")
    parser.add_argument("--target-minutes", type=float, default=45.0)
    parser.add_argument("--max-sentences", type=int, default=800)
    parser.add_argument("--out-dir", type=Path, default=Path("/home/dat/data/code/viii/data/spike_b0_mai_anh"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out_dir / "wav_24k"
    wav_dir.mkdir(exist_ok=True)
    manifest_path = args.out_dir / "train.jsonl"

    print(f"Fetching clean punctuated Vietnamese sentences from vi.wikipedia (target={args.max_sentences})...")
    sentences = fetch_wiki_sentences(args.max_sentences)
    print(f"Collected {len(sentences)} clean Vietnamese sentences.")
    if len(sentences) < 100:
        raise RuntimeError("Too few sentences collected from Wikipedia")

    # Resume support
    done_ids = set()
    total_sec = 0.0
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done_ids.add(row["id"])
                total_sec += row["duration_sec"]
        print(f"Resuming: {len(done_ids)} clips already done ({total_sec/60:.1f} min)")

    from vieneu import Vieneu

    tts = Vieneu()
    sr = getattr(tts, "sample_rate", 48000)
    _ = tts.infer("Xin chào.", voice=args.voice, apply_watermark=False)

    t0 = time.perf_counter()
    new_clips = 0
    new_sec = 0.0
    target_sec = args.target_minutes * 60.0

    with manifest_path.open("a", encoding="utf-8") as mf:
        for idx, text in enumerate(sentences):
            if total_sec >= target_sec:
                break
            cid = f"wiki_{idx:05d}"
            if cid in done_ids:
                continue
            try:
                audio = tts.infer(text, voice=args.voice, apply_watermark=False)
            except Exception as e:
                print(f"  skip {cid}: {e}")
                continue
            audio = np.asarray(audio, dtype=np.float32).squeeze()
            if audio.size < sr * 0.8 or audio.size > sr * 15.0:
                continue
            a24 = resample_poly(audio, 1, sr // 24000).astype(np.float32) if sr == 48000 else audio
            peak = float(np.max(np.abs(a24)))
            rms = float(np.sqrt(np.mean(a24 ** 2)))
            if peak > 0.995 or rms < 0.005:
                continue
            wav_path = wav_dir / f"{cid}.wav"
            sf.write(wav_path, a24, 24000)
            dur = len(a24) / 24000.0
            total_sec += dur
            new_sec += dur
            new_clips += 1
            mf.write(json.dumps({
                "id": cid,
                "text": text,
                "wav": str(wav_path),
                "duration_sec": round(dur, 3),
                "peak": round(peak, 4),
                "rms": round(rms, 5),
                "voice": args.voice,
                "source": "vi.wikipedia",
            }, ensure_ascii=False) + "\n")
            if new_clips % 50 == 0:
                elapsed = time.perf_counter() - t0
                print(f"  [{new_clips:4d} clips] total={total_sec/60:5.1f} min | elapsed={elapsed:5.1f}s | RTF={elapsed/max(new_sec,1e-6):.3f}", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"Done! Total dataset: {len(done_ids) + new_clips} clips, {total_sec/60:.1f} min (generated {new_sec/60:.1f} min in {elapsed:.1f}s, RTF={elapsed/max(new_sec,1e-6):.3f})")


if __name__ == "__main__":
    main()
