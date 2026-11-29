"""Deterministic rule-based Northern (Hanoi) Vietnamese text normalizer & G2P.

Directly decomposes Vietnamese orthographic syllables into (phoneme_id, tone_id, syl_pos)
with zero binary dictionary. Must remain bit-for-bit identical to web/g2p.ts.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Non-syllabic / pause-capable tokens (tone_id=0, syl_pos=3)
SPECIALS = ["<pad>", "<bos>", "<eos>", "<sp>", ",", ".", "?", "!", ";", ":", "—"]
PUNCTUATION = {",", ".", "?", "!", ";", ":", "—"}
PAUSABLE = set(SPECIALS)

# Northern (Hanoi) Vietnamese phoneme inventory
ONSETS = [
    "b", "m", "f", "v", "t", "tʰ", "d", "n", "l", "s", "z",
    "tɕ", "ɲ", "k", "x", "ɣ", "ŋ", "h", "p",
]
VOWELS = [
    "i", "e", "ɛ", "ɯ", "ɤ", "ə", "aː", "a", "u", "o", "ɔ",
    "iə", "ɯə", "uə",
]
GLIDES = ["w", "j"]
# Codas reuse: m, n, ɲ, ŋ, p, t, k, c (palatal stop -ch), j, w
EXTRA_CODAS = ["c"]

SYMBOLS: list[str] = SPECIALS + ONSETS + VOWELS + GLIDES + EXTRA_CODAS
SYMBOL_TO_ID: dict[str, int] = {s: i for i, s in enumerate(SYMBOLS)}
PHONE_SET: set[str] = set(ONSETS + VOWELS + GLIDES + EXTRA_CODAS)
VOWEL_SET: set[str] = set(VOWELS)

# Map our Northern VI phonemes -> facebook/wav2vec2-lv-60-espeak-cv-ft vocab symbols for CTC alignment.
# Some diphthongs expand to 2 IPA symbols during alignment and collapse back to 1 token duration.
ALIGNER_MAP: dict[str, list[str]] = {
    "b": ["b"], "m": ["m"], "f": ["f"], "v": ["v"], "t": ["t"], "tʰ": ["tʰ"],
    "d": ["d"], "n": ["n"], "l": ["l"], "s": ["s"], "z": ["z"], "tɕ": ["tɕ"],
    "ɲ": ["ɲ"], "k": ["k"], "x": ["x"], "ɣ": ["ɣ"], "ŋ": ["ŋ"], "h": ["h"],
    "p": ["p"], "w": ["w"], "j": ["j"], "c": ["c"],
    "i": ["i"], "e": ["e"], "ɛ": ["ɛ"], "ɯ": ["ɯ"], "ɤ": ["ə"], "ə": ["ə"],
    "aː": ["aː"], "a": ["a"], "u": ["u"], "o": ["o"], "ɔ": ["ɔ"],
    "iə": ["iə"], "ɯə": ["ɯ", "ə"], "uə": ["u", "ə"],
}

# Tone IDs: 0=none, 1=ngang, 2=huyền, 3=sắc, 4=hỏi, 5=ngã, 6=nặng
TONE_COMBINING = {
    "\u0300": 2,  # huyền
    "\u0301": 3,  # sắc
    "\u0309": 4,  # hỏi
    "\u0303": 5,  # ngã
    "\u0323": 6,  # nặng
}

# Multi-char onsets ordered longest-first
ONSET_RULES = [
    ("ngh", "ŋ"), ("ng", "ŋ"), ("nh", "ɲ"), ("ch", "tɕ"), ("tr", "tɕ"),
    ("th", "tʰ"), ("ph", "f"), ("kh", "x"), ("gh", "ɣ"), ("gi", "z"),
    ("qu", "kw"),  # special: onset k + medial w
    ("b", "b"), ("m", "m"), ("v", "v"), ("t", "t"), ("đ", "d"),
    ("n", "n"), ("l", "l"), ("s", "s"), ("x", "s"), ("d", "z"),
    ("r", "z"), ("c", "k"), ("k", "k"), ("g", "ɣ"), ("h", "h"), ("p", "p"),
]

# Codas ordered longest-first
CODA_RULES = [
    ("ng", "ŋ"), ("nh", "ɲ"), ("ch", "c"),
    ("m", "m"), ("n", "n"), ("p", "p"), ("t", "t"), ("c", "k"),
]

# Common loanword / exception overrides (syllable -> list of (phoneme, tone, syl_pos))
OVERRIDES: dict[str, list[tuple[str, int, int]]] = {
    "internet": [("i", 1, 1), ("n", 1, 2), ("t", 1, 0), ("ɤ", 1, 1), ("n", 3, 0), ("ɛ", 3, 1), ("t", 3, 2)],
    "email": [("i", 1, 1), ("m", 1, 0), ("e", 1, 1), ("w", 1, 2)],
    "video": [("v", 1, 0), ("i", 1, 1), ("d", 1, 0), ("e", 1, 1), ("o", 1, 1)],
    "ai": [("aː", 1, 1), ("j", 1, 2)],
}

DIGITS_VI = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def strip_tone(syllable: str) -> tuple[str, int]:
    """Return (tone-stripped NFC lowercase syllable, tone_id 1..6)."""
    nfd = unicodedata.normalize("NFD", syllable.lower())
    tone = 1
    kept = []
    for ch in nfd:
        if ch in TONE_COMBINING:
            tone = TONE_COMBINING[ch]
        else:
            kept.append(ch)
    return unicodedata.normalize("NFC", "".join(kept)), tone


def number_to_words(n: int) -> str:
    """Convert non-negative integer to spoken Northern Vietnamese (nghìn, not ngàn)."""
    if n < 0:
        return "âm " + number_to_words(-n)
    if n < 10:
        return DIGITS_VI[n]
    if n < 20:
        if n == 10:
            return "mười"
        if n == 15:
            return "mười lăm"
        return "mười " + DIGITS_VI[n - 10]
    if n < 100:
        tens, ones = divmod(n, 10)
        head = DIGITS_VI[tens] + " mươi"
        if ones == 0:
            return head
        if ones == 1:
            return head + " mốt"
        if ones == 4:
            return head + " tư"
        if ones == 5:
            return head + " lăm"
        return head + " " + DIGITS_VI[ones]
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        head = DIGITS_VI[hundreds] + " trăm"
        if rem == 0:
            return head
        if rem < 10:
            return head + " linh " + DIGITS_VI[rem]
        return head + " " + number_to_words(rem)

    units = [(1_000_000_000, "tỷ"), (1_000_000, "triệu"), (1_000, "nghìn")]
    for scale, label in units:
        if n >= scale:
            major, rem = divmod(n, scale)
            head = number_to_words(major) + " " + label
            if rem == 0:
                return head
            if rem < 100 and scale >= 1_000:
                if rem < 10:
                    return head + " không trăm linh " + DIGITS_VI[rem]
                return head + " không trăm " + number_to_words(rem)
            return head + " " + number_to_words(rem)
    return str(n)


def normalize_text(text: str) -> str:
    """Rule-based Northern Vietnamese text normalization for numbers, %, currency, dates."""
    s = unicodedata.normalize("NFC", text)
    s = s.replace("…", ".").replace("–", "—").replace("“", "").replace("”", "").replace('"', "")
    # Dates dd/mm/yyyy (avoid doubling "ngày" if already preceded by "ngày ")
    def _date(m: re.Match) -> str:
        prefix = m.group(1) or ""
        d, mo, y = int(m.group(2)), int(m.group(3)), int(m.group(4))
        head = prefix if prefix else "ngày "
        return f"{head}{number_to_words(d)} tháng {number_to_words(mo)} năm {number_to_words(y)}"
    s = re.sub(r"(?i)(ngày\s+)?\b(\d{1,2})/(\d{1,2})/(\d{4})\b", _date, s)

    # Percentages like 4,5% or 10%
    def _pct(m: re.Match) -> str:
        whole = int(m.group(1).replace(".", ""))
        if m.group(2):
            frac = " ".join(DIGITS_VI[int(c)] for c in m.group(2)) if len(m.group(2)) > 2 else number_to_words(int(m.group(2)))
            return f"{number_to_words(whole)} phẩy {frac} phần trăm"
        return f"{number_to_words(whole)} phần trăm"
    s = re.sub(r"\b(\d+(?:\.\d{3})*)(?:,(\d+))?%", _pct, s)

    # Currency 50.000đ or 50.000 VND (negative lookahead for Vietnamese letters so "1.250 điểm" is not matched)
    def _vnd(m: re.Match) -> str:
        val = int(m.group(1).replace(".", ""))
        return f"{number_to_words(val)} đồng"
    s = re.sub(r"\b(\d+(?:\.\d{3})*)\s?(?:đ|VND|VNĐ)(?![A-Za-zÀ-ỹà-ỹ])", _vnd, s)

    # Decimal numbers like 4,5
    def _dec(m: re.Match) -> str:
        whole = int(m.group(1).replace(".", ""))
        frac = number_to_words(int(m.group(2)))
        return f"{number_to_words(whole)} phẩy {frac}"
    s = re.sub(r"\b(\d+(?:\.\d{3})*),(\d+)\b", _dec, s)

    # Plain integers (with optional thousand dots 1.250)
    def _int(m: re.Match) -> str:
        raw = m.group(0).replace(".", "")
        if len(raw) > 12:
            return " ".join(DIGITS_VI[int(c)] for c in raw)
        return number_to_words(int(raw))
    s = re.sub(r"\b\d{1,3}(?:\.\d{3})+\b|\b\d+\b", _int, s)

    s = re.sub(r"\s+", " ", s).strip()
    return s


def phonemize_syllable(raw: str) -> list[tuple[str, int, int]]:
    """Decompose a single Vietnamese syllable into [(phoneme, tone_id, syl_pos), ...]."""
    low = unicodedata.normalize("NFC", raw.lower())
    if low in OVERRIDES:
        return list(OVERRIDES[low])

    base, tone = strip_tone(low)
    if not base:
        return []

    out: list[tuple[str, int, int]] = []
    rest = base
    medial_w = False

    # Special case: "gi" as entire syllable or before coda (gì -> z + i, gìn -> z + i + n)
    if rest == "gi" or (rest.startswith("gi") and len(rest) > 2 and rest[2] not in "aăâeêioôơuưy"):
        out.append(("z", tone, 0))
        rest = "i" + rest[2:]
    elif rest.startswith("giê"):
        out.append(("z", tone, 0))
        rest = "iê" + rest[3:]
    else:
        for pat, ph in ONSET_RULES:
            if rest.startswith(pat):
                if ph == "kw":
                    out.append(("k", tone, 0))
                    medial_w = True
                    rest = rest[len(pat):]
                    # "qu" alone or followed only by coda/nothing (rare) -> keep u as vowel
                    if not rest or rest[0] not in "aăâeêioôơuưy":
                        medial_w = False
                        rest = "u" + rest
                else:
                    out.append((ph, tone, 0))
                    rest = rest[len(pat):]
                break

    if not rest:
        return out

    # Extract consonant coda if present
    coda: str | None = None
    for pat, ph in CODA_RULES:
        if rest.endswith(pat) and len(rest) > len(pat):
            coda = ph
            rest = rest[: -len(pat)]
            break

    # Extract medial /w/ (written o before a/ă/e, or u before â/ê/ơ/y/yê)
    if not medial_w and len(rest) >= 2:
        if rest[0] == "o" and rest[1] in "aăe":
            medial_w = True
            rest = rest[1:]
        elif rest[0] == "u" and rest[1] in "âêơy":
            medial_w = True
            rest = rest[1:]

    # Extract semi-vowel coda (j / w) when no consonant coda was found
    if coda is None and len(rest) >= 2:
        # Diphthongs + glide: iêu, yêu, ươi, ươu, uôi, oai, oay, uây, uya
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
            # Fallback check for multi-vowel ending in i/y
            if rest[:-1] in ("a", "ă", "â", "o", "ô", "ơ", "u", "ư", "iê", "ươ", "uô"):
                coda = "j"
                rest = rest[:-1]
        elif rest in ("ai", "ay", "ây", "oi", "ôi", "ơi", "ui", "ưi"):
            coda = "j"
            if rest == "ay":
                rest = "ă"  # Northern: ay = short /a/ + /j/, ai = long /aː/ + /j/
            else:
                rest = rest[:-1]
        elif rest in ("ao", "au", "âu", "eo", "êu", "iu", "ưu"):
            coda = "w"
            if rest == "au":
                rest = "ă"  # Northern: au = short /a/ + /w/, ao = long /aː/ + /w/
            else:
                rest = rest[:-1]
        elif rest == "uya":
            medial_w = True
            rest = "iê"

    # Map vowel / diphthong nucleus
    NUCLEUS_MAP = {
        "i": "i", "y": "i", "ê": "e", "e": "ɛ", "ư": "ɯ", "ơ": "ɤ", "â": "ə",
        "a": "aː", "ă": "a", "u": "u", "ô": "o", "o": "ɔ",
        "ia": "iə", "iê": "iə", "ya": "iə", "yê": "iə",
        "ưa": "ɯə", "ươ": "ɯə",
        "ua": "uə", "uô": "uə",
    }

    # Northern short vowel before -nh / -ch: anh -> ɛ ɲ, ách -> ɛ c
    if rest == "a" and coda in ("ɲ", "c"):
        nuc = "ɛ"
    else:
        nuc = NUCLEUS_MAP.get(rest)

    if medial_w:
        out.append(("w", tone, 1))
    if nuc is not None:
        out.append((nuc, tone, 1))
    else:
        # Fallback for loanword / foreign letter-by-letter
        for ch in rest:
            mapped = NUCLEUS_MAP.get(ch)
            if mapped:
                out.append((mapped, tone, 1))
    if coda is not None:
        out.append((coda, tone, 2))
    return out


@dataclass
class TokenizedUtterance:
    symbols: list[str]
    phoneme_ids: list[int]
    tone_ids: list[int]
    syl_pos: list[int]
    normalized_text: str


TOKEN_SPLIT_RE = re.compile(r"[A-Za-zÀ-ỹà-ỹ]+|[,.;:!?—]")


def phonemize(text: str) -> TokenizedUtterance:
    """Normalize and phonemize Northern Vietnamese text into parallel token streams."""
    norm = normalize_text(text)
    pieces = TOKEN_SPLIT_RE.findall(norm)

    symbols = ["<bos>"]
    tones = [0]
    positions = [3]

    prev_was_word = False
    for piece in pieces:
        if piece in PUNCTUATION:
            symbols.append(piece)
            tones.append(0)
            positions.append(3)
            prev_was_word = False
        else:
            if prev_was_word:
                symbols.append("<sp>")
                tones.append(0)
                positions.append(3)
            syl_tokens = phonemize_syllable(piece)
            for ph, t, pos in syl_tokens:
                if ph in SYMBOL_TO_ID:
                    symbols.append(ph)
                    tones.append(t)
                    positions.append(pos)
            prev_was_word = True

    symbols.append("<eos>")
    tones.append(0)
    positions.append(3)

    return TokenizedUtterance(
        symbols=symbols,
        phoneme_ids=[SYMBOL_TO_ID[s] for s in symbols],
        tone_ids=tones,
        syl_pos=positions,
        normalized_text=norm,
    )
