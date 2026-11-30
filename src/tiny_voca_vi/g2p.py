"""Deterministic rule-based Northern (Hanoi) Vietnamese text normalizer & G2P.

Directly decomposes Vietnamese orthographic syllables into (phoneme_id, tone_id, syl_pos)
with zero binary dictionary. Must remain bit-for-bit identical to web/g2p.ts.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .lexicon import ABBREV, CURRENCY, ENGLISH, F_CLOSED, F_CODA, F_ONSET, F_SILENT_E, F_VOWELS, LETTERS, NO_STRESS, PER_WORDS, SHORT_PARTS, SYLLABLE_RE, SYMBOL_CURRENCY, UNITS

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


_L = "A-Za-zÀ-ỹ"
_alt = lambda keys: "|".join(re.escape(k) for k in sorted(keys, key=lambda k: (-len(k), k)))
_NUM = r"\d+(?:[.,]\d+)*"
_MAG = "nghìn|ngàn|triệu|tỷ|tỉ"
_CUR_PRE = re.compile(rf"(?:US)?([{''.join(SYMBOL_CURRENCY)}])\s?({_NUM})(\s(?:{_MAG})(?:\s(?:{_MAG}))*(?![{_L}]))?")
_CUR_SUF = re.compile(rf"(?<=\d)\s?([{''.join(SYMBOL_CURRENCY)}])")
_SLASH = re.compile(rf"([{_L}°²³$€£¥₫]+)\s?/\s?({_alt(list(UNITS) + list(ENGLISH) + PER_WORDS)})(?![{_L}\d²³])")
_PAIR = re.compile(rf"(?<![{_L}])({_alt(CURRENCY)})\s?/\s?({_alt(CURRENCY)})(?![{_L}])")
_TIME = re.compile(rf"(?<![\d.,])(\d{{1,2}})[hg](\d{{2}})?(?![{_L}\d])")
_UNIT = re.compile(rf"(?<=\d)\s?({_alt(UNITS)})(?![{_L}\d²³])")
_TITLE = re.compile(rf"(?<![{_L}])(TP|Tp|PGS|GS|TS|ThS|BS|KTS|LS|NSND|NSƯT)\.\s?(?=[{_L}])")
_WORD = re.compile(rf"[{_L}]+")
_SYLL = re.compile(SYLLABLE_RE)


def _is_syllable(word: str) -> bool:
    return bool(_SYLL.match(strip_tone(word)[0]))


def _expand_symbols(s: str) -> str:
    """Currency signs, times, units and slashes -> words (digits untouched)."""
    def _cur(m: re.Match) -> str:
        num = m.group(2)
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?", num):  # English style $1,250.50
            num = num.replace(",", "\0").replace(".", ",").replace("\0", ".")
        return f"{num}{m.group(3) or ''} {SYMBOL_CURRENCY[m.group(1)]}"
    s = _CUR_PRE.sub(_cur, s)
    s = _CUR_SUF.sub(lambda m: " " + SYMBOL_CURRENCY[m.group(1)], s)
    s = _PAIR.sub(lambda m: f"{CURRENCY[m.group(1)]} {CURRENCY[m.group(2)]}", s)

    def _slash(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if left not in UNITS and left not in CURRENCY and left not in ("đ", "đồng", "la", "rô", "Anh", "yên", "tệ"):
            return m.group(0)
        if left + "/" + right in UNITS:
            return m.group(0)
        word = " trên " if left in UNITS else " một "
        return left + word + (UNITS.get(right) or ENGLISH.get(right) or right)
    s = _SLASH.sub(_slash, s)
    s = _TIME.sub(lambda m: f"{m.group(1)} giờ" + (f" {m.group(2)}" if m.group(2) and int(m.group(2)) else ""), s)
    s = _UNIT.sub(lambda m: " " + UNITS[m.group(1)], s)
    s = re.sub(r"(?<!\d)(?<!\d\.)(\d+)\.(\d{1,2})(?![\d.,])", lambda m: f"{m.group(1)} chấm {_frac(m.group(2))}", s)
    s = re.sub(r"(?<=[A-Za-zĐ])-?(?=\d)|(?<=\d)(?=[A-Za-zĐ])", " ", s)
    s = re.sub(r"(?<![A-Za-zÀ-ỹ])TP\.?\s?HCM(?![A-Za-zÀ-ỹ])", ABBREV["TPHCM"], s)
    return _TITLE.sub(lambda m: ABBREV[m.group(1)] + " ", s)


def _frac(digits: str) -> str:
    """Decimal part; leading zeros and long fractions are read digit by digit."""
    if digits.startswith("0") or len(digits) > 2:
        return " ".join(DIGITS_VI[int(c)] for c in digits)
    return number_to_words(int(digits))


_F_BASE = {"ø": "o", "æ": "e", "œ": "e", "ß": "s", "ł": "l", "ð": "đ", "þ": "t", "ı": "i"}
_F_V = "aăâeêioôơuưy"
_TONE_MARK = ["", "", "\u0300", "\u0301", "\u0309", "\u0303", "\u0323"]


def _add_tone(syl: str, tone: int) -> str:
    if tone < 2:
        return syl
    vs = [i for i, ch in enumerate(syl) if ch in _F_V]
    if syl.startswith("qu") and len(vs) > 1:
        vs = vs[1:]
    i = vs[0]
    for j in vs:  # quality-marked vowel carries the tone
        if syl[j] in "ăâêôơư":
            i = j
    if len(vs) > 1 and syl[vs[0]] in "ou" and syl[vs[1]] in "aey" and i == vs[0]:
        i = vs[1]
    return unicodedata.normalize("NFC", syl[: i + 1] + _TONE_MARK[tone] + syl[i + 1:])


def respell_foreign(word: str) -> tuple[str, bool] | None:
    """Split a non-Vietnamese word into syllables and respell each one in Vietnamese: Opasada -> "ô↑pa sa đa" (tied).
    Returns (text, clean) where clean means every consonant fitted without inserted or dropped sounds."""
    chars: list[tuple[str, int]] = []  # (base letter, tone)
    for ch in unicodedata.normalize("NFC", word.lower()):
        base, tone = strip_tone(ch)
        if base not in F_ONSET and base not in _F_V:
            base = _F_BASE.get(base) or unicodedata.normalize("NFD", base)[:1]
        if base in _F_V:
            chars.append((base, tone))
        elif base in F_ONSET:
            chars.append((base, 1))
    plain = "".join(c for c, _ in chars)
    if len(chars) > 3 and chars[-1][1] == 1 and re.search(F_SILENT_E, plain) and any(c in _F_V for c in plain[:-1]):
        chars = chars[:-1]
    # collapse doubled consonants (Anna, Buddha)
    chars = [c for i, c in enumerate(chars) if not (i and c[0] == chars[i - 1][0] and c[0] not in _F_V)]
    text = "".join(c for c, _ in chars)
    # segment into vowel nuclei ("V", spelling, tone) and consonant units ("C", unit)
    segs: list[tuple[str, str, int]] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        nxt_v = i + 1 < n and text[i + 1] in _F_V
        if ch in _F_V and not (ch == "y" and nxt_v and (not segs or segs[-1][0] == "V")):
            two = text[i: i + 2]
            # w/y only glide into the vowel before a consonant or the word end
            ok = len(two) == 2 and two in F_VOWELS and not (two[1] in "wy" and i + 2 < n and text[i + 2] in _F_V) and not (two == "ie" and i + 2 < n) and not (two == "ea" and i + 2 == n)
            size = 2 if ok else 1
            segs.append(("V", F_VOWELS[text[i: i + size]], max(t for _, t in chars[i: i + size])))
            i += size
            continue
        for size in (4, 3, 2, 1):
            unit = text[i: i + size]
            if len(unit) == size and unit in F_ONSET:
                break
        if unit == "qu" and not (i + 2 < n and text[i + 2] in _F_V):
            unit = "q"
        if unit == "gi" and not (i + 2 < n and text[i + 2] in _F_V):
            unit = "g"
        if unit == "c" and i + 1 < n and text[i + 1] in "eêiy":
            unit = "ç"
        segs.append(("C", unit, 1))
        i += 1 if unit in ("q", "ç") else len(unit)
    if not any(k == "V" for k, _, _ in segs):
        return None

    if sum(k == "V" for k, _, _ in segs) > 1:  # accents in multi-syllable foreign words are not Vietnamese tones
        segs = [(k, v, 1) for k, v, _ in segs]
    clean = True
    syls: list[list] = []  # [onset, nucleus, coda, tone]
    pending: list[str] = []

    def weak(u: str) -> None:
        o = F_ONSET[u]
        syls.append(["", "i", "", 1] if o == "y" else ["", "u", "", 1] if o == "w" else ["c" if o == "k" else o, "ơ", "", 2, True])

    for kind, val, tone in segs:
        if kind == "C":
            pending.append(val)
            continue
        onset = pending.pop() if pending else ""
        if pending and syls and syls[-1][2] == "":
            first = pending.pop(0)
            syls[-1][2] = F_CODA.get(first, "")
            if syls[-1][2] == "":
                clean = False
            if syls[-1][2] in ("m", "n", "ng") and onset not in ("r", "l"):  # Windsor -> uyn sô
                rest = [u for u in pending if u not in ("d", "t", "p")]
                clean = clean and len(rest) == len(pending)
                pending = rest
        # leftovers become weak syllables (Brazil -> bờ ra)
        for u in pending:
            weak(u)
            clean = False
        pending = []
        o = F_ONSET[onset] if onset else ""
        if o == "y":
            if val != "i":
                syls.append(["", "i", "", 1])
            o = ""
        elif o == "w":
            glide = {"a": "oa", "ai": "oai", "ê": "oe", "i": "uy", "u": "u", "ây": "uây"}.get(val)
            o, val = ("", glide) if glide else ("v", val)
        elif o == "g" and val[0] in "eêi":
            o = "gh"
        elif o == "qu" and val[0] == "u":
            o = "k"
        syls.append([o, val, "", tone])
    if pending:
        first = pending.pop(0)
        if first == "r" and syls[-1][1] == "ê":  # -er
            syls[-1][1] = "ơ"
        elif first != "r":
            syls[-1][2] = F_CODA.get(first, "")
            clean = clean and bool(syls[-1][2])
        if pending:
            clean = False

    out = []
    for o, v, c, tone, *_ in syls:
        if c:
            if len(v) == 1 or v in ("oa", "oe", "uy"):
                v = F_CLOSED.get(v, v)
                if v[-1] in "iy" or v == "ê":
                    c = {"ng": "nh", "c": "ch"}.get(c, c)
                elif c == "nh" and v[-1] not in "ae":
                    c = "n"
            else:
                c, clean = "", False
        if c in ("p", "t", "c", "ch") and tone not in (3, 6):
            tone = 3
        out.append(_add_tone(o + v + c, tone))
    return _guess_stress(out, [len(x) > 4 for x in syls]), clean


# English words respelled in Vietnamese (generated by scripts/build_en_lexicon.py)
_EN = dict(ln.split("=") for ln in (Path(__file__).with_name("en_lexicon.txt")).read_text(encoding="utf-8").splitlines())


# Stress inside one foreign word: syllables are tied with "‿"; "↑" main stress, "→" secondary, "↓" inserted weak vowel, none = unstressed
_MARKS = str.maketrans({" ": "‿", "'": "↑", "-": "→", "`": "↓"})
_WEAK = re.compile("(?:[bcgđp]|ph|th)ờ$")


def _tie(stored: str) -> str:
    return stored.translate(_MARKS) if " " in stored else stored


def _guess_stress(syls: list[str], weak: list[bool]) -> str:
    """Latin rule over the full syllables: the second-last if heavy (closed or diphthong), otherwise the one before it."""
    full = [i for i in range(len(syls)) if not weak[i]]
    if len(syls) < 2 or not full:
        return " ".join(syls)
    k = 0
    if len(full) > 2:
        k = len(full) - 2
        if len(re.sub(f"^(?:qu|gi(?=[{_F_V}])|[^{_F_V}]*)", "", strip_tone(syls[full[k]])[0])) < 2:
            k -= 1
    return _tie(" ".join(("`" if weak[i] else "'" if i == full[k] else "") + x for i, x in enumerate(syls)))


def _curated(low: str) -> str | None:
    v = ENGLISH.get(low)
    if v is None or " " not in v or low in NO_STRESS:
        return v
    if re.search("['`-]", v):
        return _tie(v)
    syls = v.split()
    weak = [i + 1 < len(syls) and (x == "sờ" or bool(_WEAK.search(x) and syls[i + 1][0] in "lr")) for i, x in enumerate(syls)]
    for i, x in enumerate(syls):  # Vietnamese words (cà phê, việt nam) are not stressed
        if not weak[i] and strip_tone(x)[1] not in (1, 3) and not (i + 1 == len(syls) and x[-1:] in "ờồ" or x[-2:] in ("ần", "ừn")):
            return v
    return _guess_stress(syls, weak)


def _english(low: str) -> str | None:
    v = _curated(low)
    if v is not None:
        return v
    v = _EN.get(low)
    return None if v is None else _tie(v)


def _english_parts(low: str) -> str | None:
    """Accented spelling (José) or a compound of two known words (livescore)."""
    r = None
    if len(low) >= 4 and low[-1].isascii() and not re.search("[ăâđêôơư]", unicodedata.normalize("NFC", strip_tone(low)[0])):
        plain = re.sub("[\u0300-\u036f]", "", unicodedata.normalize("NFD", low))
        r = _english(plain) if plain != low else None
    if r or not re.fullmatch("[a-z]{7,}", low):
        return r
    best = 0
    for i in range(3, len(low) - 2):
        a, b = _english(low[:i]), _english(low[i:])
        short = min(i, len(low) - i)
        if a and b and short > best and all(len(p) > 3 or p in SHORT_PARTS for p in (low[:i], low[i:])):
            r, best = a + " " + b, short
    return r


def _read_unknown(w: str) -> str:
    """Last resort for a word that is neither in the lexicon nor a Vietnamese syllable."""
    if _is_syllable(w) or len(w) < 2:
        return w
    known = _english_parts(w.lower())
    if known:
        return known
    r = respell_foreign(w)
    if r:
        return r[0]
    if len(w) <= 4 and all(strip_tone(ch)[0] in LETTERS for ch in w.lower()):  # no vowel: Vn, km
        return " ".join(LETTERS[strip_tone(ch)[0]] for ch in w.lower())
    return w


def _one_word(w: str) -> str:
    return ABBREV.get(w) or _english(w.lower()) or _read_unknown(w)


def _expand_words(s: str) -> str:
    """Abbreviations, English words and unknown all-caps acronyms -> Vietnamese syllables."""
    s = re.sub(r"(?<=[A-Za-z])[’'][sS](?![A-Za-zÀ-ỹ])", "", s)  # McDonald's
    s = re.sub(r"(?<=[nN])[’'](?=[tT](?![A-Za-zÀ-ỹ]))", "", s)  # don't
    shouting = not any(ch.islower() for ch in s)

    def _one(m: re.Match) -> str:
        w = m.group(0)
        if not (shouting and _is_syllable(w)):
            if w in CURRENCY:
                return CURRENCY[w]
            if w in ABBREV:
                return ABBREV[w]
        low = w.lower()
        if low in ENGLISH:
            return _curated(low)
        # short unknown all-caps words are abbreviations, not English words
        if low in _EN and not (w.isupper() and len(w) <= 3 and not _is_syllable(w)):
            return _tie(_EN[low])
        if w.isupper() and len(w) <= 6 and not _is_syllable(w):
            r = respell_foreign(w) if len(w) >= 4 else None
            if r and r[1]:  # pronounceable: SALA, HOSE
                return r[0]
            return " ".join(LETTERS.get(strip_tone(ch)[0], ch) for ch in low)
        parts = re.findall(r"[A-ZĐ]?[^A-ZĐ]+|[A-ZĐ]+(?![^A-ZĐ])", w)
        if len(parts) > 1 and len(w) > 4 and "".join(parts) == w and all(len(p) > 1 for p in parts):  # VnExpress
            return " ".join(_one_word(p) for p in parts)
        return _read_unknown(w)
    return _WORD.sub(_one, s)


def _pause_marks(s: str) -> str:
    """Turn layout and brackets into punctuation the model can pause on."""
    low = lambda ch: ch != "" and ch.lower() == ch and ch.upper() != ch

    def _line(m: re.Match) -> str:
        prev, nxt = m.group(1), m.group(3)
        if prev in ".,;:?!—…":
            return prev + " " + nxt
        # a single break before a lower-case letter is a wrapped line, not a new sentence
        return prev + (" " if low(nxt) and m.group(2).count("\n") == 1 and "•" not in m.group(2) else ". ") + nxt
    s = s.replace("\r\n", "\n").replace("\r", "\n").strip()
    s = re.sub(r"(?:^|(?<=\n))[ \t]*[-*•+–—][ \t]+", "•", s)
    s = s[1:] if s.startswith("•") else s
    s = re.sub(r"([^\s•])([ \t]*\n[\s•]*)([^\s•])", _line, s)
    s = re.sub(r"[•]", " ", s)
    s = re.sub(r"(?<![A-Za-zÀ-ỹ])[vV]\.\s?[vV]\.?(?![A-Za-zÀ-ỹ])", "vân vân", s) if re.search(r"[vV]\.\s?[vV]", s) else s
    s = re.sub(r"(?:…|\.{2,})(\s*)(\S?)", lambda m: (", " if low(m.group(2)) else ". ") + m.group(2) if m.group(2) else ".", s)
    s = re.sub(r"(?<![A-Za-zÀ-ỹ])([A-ZĐ])\.(?=\s?[A-ZĐ])", r"\1 ", s)
    s = re.sub(r"(?<=\s)[-–—](?=\s)", "—", s)

    def _range(m: re.Match) -> str:
        a, b = float(m.group(1).replace(".", "").replace(",", ".")), float(m.group(2).replace(".", "").replace(",", "."))
        return f"{m.group(1)} đến {m.group(2)}" if a < b else m.group(0)
    s = re.sub(r"(?<![\w.,/–—-])(\d+(?:[.,]\d+)*)\s?[-–]\s?(\d+(?:[.,]\d+)*)(?![\w/–—-]|[.,]\d)", _range, s)
    s = re.sub(r"\s*[(\[{]\s*", ", ", s)
    s = re.sub(r"\s*[)\]}]", ",", s)
    s = re.sub(r"\s+([,.;:?!])", r"\1", s)
    s = re.sub(r",(?:\s*,)+", ",", s)
    s = re.sub(r",\s*([.;:?!—])", r"\1", s)
    s = re.sub(r"([.;:?!—])\s*,", r"\1", s)
    s = re.sub(r",(?=[^\s\d])", ", ", s)
    return re.sub(r"^[,\s]+", "", s)


def normalize_text(text: str) -> str:
    """Rule-based Northern Vietnamese text normalization for numbers, %, currency, dates."""
    s = unicodedata.normalize("NFC", text)
    # look-alikes of Đ/đ (Icelandic eth, African D) and invisible characters
    s = re.sub("[\u00d0\u0189]", "Đ", s)
    s = re.sub("[\u00f0\u0256]", "đ", s)
    s = re.sub("[\u00ad\u200b-\u200d\u2060\ufeff]", "", s)
    s = _pause_marks(s)
    s = s.replace("–", "—").replace("“", "").replace("”", "").replace('"', "")
    # Dates dd/mm/yyyy (avoid doubling "ngày" if already preceded by "ngày ")
    def _date(m: re.Match) -> str:
        prefix = m.group(1) or ""
        d, mo, y = int(m.group(2)), int(m.group(3)), int(m.group(4))
        head = prefix if prefix else "ngày "
        return f"{head}{number_to_words(d)} tháng {number_to_words(mo)} năm {number_to_words(y)}"
    s = re.sub(r"(?i)(ngày\s+)?\b(\d{1,2})/(\d{1,2})/(\d{4})\b", _date, s)

    s = _expand_symbols(s)

    # Percentages like 4,5% or 10%
    def _pct(m: re.Match) -> str:
        whole = int(m.group(1).replace(".", ""))
        if m.group(2):
            return f"{number_to_words(whole)} phẩy {_frac(m.group(2))} phần trăm"
        return f"{number_to_words(whole)} phần trăm"
    s = re.sub(r"\b(\d+(?:\.\d{3})*)(?:,(\d+))?%", _pct, s)

    # Currency 50.000đ or 50.000 VND (negative lookahead for Vietnamese letters so "1.250 điểm" is not matched)
    def _vnd(m: re.Match) -> str:
        val = int(m.group(1).replace(".", ""))
        return number_to_words(val) + (f" phẩy {_frac(m.group(2))}" if m.group(2) else "") + " đồng"
    s = re.sub(r"(?<![\d.,])(\d+(?:\.\d{3})*)(?:,(\d+))?\s?(?:đ|VND|VNĐ)(?![A-Za-zÀ-ỹà-ỹ])", _vnd, s)

    # Decimal numbers like 4,5
    def _dec(m: re.Match) -> str:
        whole = int(m.group(1).replace(".", ""))
        return f"{number_to_words(whole)} phẩy {_frac(m.group(2))}"
    s = re.sub(r"\b(\d+(?:\.\d{3})*),(\d+)\b", _dec, s)

    # Plain integers (with optional thousand dots 1.250)
    def _int(m: re.Match) -> str:
        raw = m.group(0).replace(".", "")
        if len(raw) > 12:
            return " ".join(DIGITS_VI[int(c)] for c in raw)
        return number_to_words(int(raw))
    s = re.sub(r"\b\d{1,3}(?:\.\d{3})+\b|\b\d+\b", _int, s)

    s = _expand_words(s)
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
    stress: list[int]  # 0 neutral, 1 main stress, 2 unstressed, 3 weak, 4 gap inside a foreign word, 5 unstressed at the end
    normalized_text: str


TOKEN_SPLIT_RE = re.compile(r"([↑↓→]?)([A-Za-zÀ-ỹà-ỹ]+)(‿?)|([,.;:!?—])")

# Uneven rhythm: middle syllables and inserted vowels are compressed, the last one relaxes. The stressed vowel is not
# stretched (that hurt recognition); it stands out by pitch, energy and its short neighbours.
# level -> (onset, vowel, coda duration, pitch in semitones, energy); see TinyVocaViExportable.forward
STRESS_TABLE = {1: (1.15, 1.0, 1.0, 1.5, 0.3), 2: (0.75, 0.45, 0.5, -0.8, -0.3), 3: (0.65, 0.35, 0.35, -0.8, -0.6),
                5: (0.8, 1.0, 1.0, -0.8, -0.3)}


def stress_features(utt: "TokenizedUtterance", amount: float = 1.0) -> list[list[float]]:
    """[duration factor, pitch offset, energy offset] per token for the model's `stress` input."""
    out = []
    for level, pos in zip(utt.stress, utt.syl_pos):
        if level in STRESS_TABLE:
            *dur, pitch, energy = STRESS_TABLE[level]
            out.append([max(0.3, 1 + (dur[pos] - 1) * amount), pitch * amount, energy * amount])
        else:
            out.append([0.0 if level == 4 and amount > 0 else 1.0, 0.0, 0.0])
    return out


def phonemize(text: str) -> TokenizedUtterance:
    """Normalize and phonemize Northern Vietnamese text into parallel token streams."""
    norm = normalize_text(text)

    symbols = ["<bos>"]
    tones = [0]
    positions = [3]
    stress = [0]

    prev_was_word = False
    tied = False  # previous syllable belongs to the same foreign word
    for mark, piece, tie, punct in TOKEN_SPLIT_RE.findall(norm):
        if punct:
            symbols.append(punct)
            tones.append(0)
            positions.append(3)
            stress.append(0)
            prev_was_word = tied = False
        else:
            if prev_was_word:
                symbols.append("<sp>")
                tones.append(0)
                positions.append(3)
                stress.append(4 if tied else 0)
            level = {"↑": 1, "→": 0, "↓": 3, "": 2 if tie else 5}[mark] if tied or tie else 0
            tied = bool(tie)
            syl_tokens = phonemize_syllable(piece)
            for ph, t, pos in syl_tokens:
                if ph in SYMBOL_TO_ID:
                    symbols.append(ph)
                    tones.append(t)
                    positions.append(pos)
                    stress.append(level)
            prev_was_word = True

    symbols.append("<eos>")
    tones.append(0)
    positions.append(3)
    stress.append(0)

    return TokenizedUtterance(
        symbols=symbols,
        phoneme_ids=[SYMBOL_TO_ID[s] for s in symbols],
        tone_ids=tones,
        syl_pos=positions,
        stress=stress,
        normalized_text=norm,
    )
