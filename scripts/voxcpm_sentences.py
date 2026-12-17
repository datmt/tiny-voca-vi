#!/usr/bin/env python3
"""Text for the VoxCPM2 voices: Wikipedia sentences (same collector as v0.2) plus number sentences."""

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v02_prepare_voice import collect_wiki_sentences  # also puts src/ on sys.path
from tiny_voca_vi.g2p import number_to_words as w

VOICES = {"male1": (0, 1), "female2": (7000, 2)}  # sentence offset, random seed
COUNT = 6000
EVERY = 15  # one number sentence per this many

TEMPLATES = [
    lambda r: f"Số nhà của tôi là {w(r(101, 999))}, ngõ {w(r(2, 199))}.",
    lambda r: f"Giá vé là {w(r(1, 999))} nghìn đồng một người.",
    lambda r: f"Phòng họp số {w(r(101, 909))} nằm ở tầng {w(r(1, 30))} của tòa nhà.",
    lambda r: f"Chuyến xe khởi hành lúc {w(r(1, 23))} giờ {w(r(1, 59))} phút.",
    lambda r: f"Năm nay trường có {w(r(101, 2999))} học sinh đăng ký.",
    lambda r: f"Quãng đường còn lại dài khoảng {w(r(2, 999))} ki lô mét.",
    lambda r: f"Hôm nay là ngày {w(r(11, 28))} tháng {w(r(1, 12))} năm hai nghìn không trăm hai mươi sáu.",
    lambda r: f"Cửa hàng đã bán được {w(r(1, 9) * 100 + r(1, 9))} chiếc trong tuần này.",
]


def spoken(text):
    """A comma before "linh" in numbers stops VoxCPM2 from dropping the word."""
    return re.sub(r"\b(trăm) (linh)\b", r"\1, \2", text)


out = ROOT / "data/voxcpm_text"
out.mkdir(parents=True, exist_ok=True)
for voice, (offset, seed) in VOICES.items():
    sentences = collect_wiki_sentences(COUNT, sentence_offset=offset)
    rng = random.Random(seed)
    for i in range(3, len(sentences), EVERY):
        sentences.insert(i, rng.choice(TEMPLATES)(rng.randint))
    with (out / f"{voice}.jsonl").open("w", encoding="utf-8") as f:
        for i, s in enumerate(sentences):
            f.write(json.dumps({"id": f"{voice}_{i:06d}", "text": spoken(s)}, ensure_ascii=False) + "\n")
    print(voice, len(sentences), "sentences,", sum("linh," in spoken(s) or ", linh" in spoken(s) for s in sentences), "with a linh comma")
