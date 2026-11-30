#!/usr/bin/env python3
"""Build src/tiny_voca_vi/en_lexicon.txt: English pronunciations (CMUdict, BSD) respelled in Vietnamese syllables.

Word selection: CMUdict words that occur in at least --min-df long Vietnamese Wikipedia articles.
  python scripts/build_en_lexicon.py --cmudict cmudict.dict --wiki train-00000-of-00004.parquet
Marks: ' main stress, - secondary stress, ` inserted weak vowel; none = unstressed.
Then run scripts/sync_g2p_lexicon.py. Only the word list is taken from Wikipedia; readings come from CMUdict.
"""
import argparse, collections, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tiny_voca_vi import lexicon as L
from tiny_voca_vi.g2p import _add_tone, _is_syllable, strip_tone

VOW = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
ONSET = {"B": "b", "CH": "ch", "D": "đ", "DH": "đ", "F": "ph", "G": "g", "HH": "h", "JH": "d", "K": "c", "L": "l", "M": "m", "N": "n",
         "NG": "ng", "P": "p", "R": "r", "S": "x", "SH": "s", "T": "t", "TH": "th", "V": "v", "Z": "d", "ZH": "d", "TR": "tr", "Y": "", "W": "v"}
CODA = {"M": "m", "N": "n", "NG": "ng", **dict.fromkeys(["P", "B", "F", "V"], "p"), **dict.fromkeys(["K", "G"], "c"),
        **dict.fromkeys(["T", "D", "S", "Z", "TH", "DH", "SH", "ZH", "CH", "JH"], "t")}
STOPS = {"P", "B", "T", "D", "K", "G"}
# nucleus: (open, closed)
NUC = {"AA": ("a", "a"), "AE": ("a", "a"), "AO": ("o", "o"), "AW": ("ao", "ao"), "AY": ("ai", "ai"), "EH": ("e", "e"), "ER": ("ơ", "ơ"),
       "EY": ("ây", "ê"), "IH": ("i", "i"), "IY": ("i", "i"), "OW": ("ô", "ô"), "OY": ("oi", "oi"), "UH": ("u", "u"), "UW": ("u", "u")}
GLIDE = {"a": "oa", "ă": "oă", "e": "oe", "ê": "uê", "i": "uy", "ơ": "uơ", "â": "uâ", "ai": "oai", "ây": "uây", "o": "oa", "ô": "uô", "u": "u", "ao": "oao"}


def align(word: str, ph: list[str]) -> list[str]:
    """Letters behind each phone (cheap DP: vowel phones want vowel letters, consonants want theirs)."""
    want = {"B": "b", "CH": "ct", "D": "d", "DH": "t", "F": "fp", "G": "gx", "HH": "hw", "JH": "jgd", "K": "ckqx", "L": "l", "M": "m", "N": "nk", "NG": "n",
            "P": "p", "R": "r", "S": "scxz", "SH": "stc", "T": "td", "TH": "t", "V": "vf", "W": "wuo", "Y": "yiu", "Z": "zsx", "ZH": "szg"}
    def sub(p, c):
        if p[:2] in VOW:
            return 0 if c in "aeiouy" else (1.0 if c in "wh" else 3)
        return 0 if c in want.get(p, "") else 3
    n, m = len(word), len(ph)
    best = [[(1e9, None)] * (m + 1) for _ in range(n + 1)]
    best[0][0] = (0, None)
    for i in range(n + 1):
        for j in range(m + 1):
            c = best[i][j][0]
            if c >= 1e9:
                continue
            if i < n and j < m and c + sub(ph[j], word[i]) < best[i + 1][j + 1][0]:
                best[i + 1][j + 1] = (c + sub(ph[j], word[i]), (i, j, "s"))
            if i < n:  # extra letter joins the previous phone; a vowel letter after a vowel phone is cheap
                v = word[i] in "aeiouywh"
                k = .3 if j and (ph[j - 1][:2] in VOW) == v else (.6 if i == n - 1 else .9)
                if c + k < best[i + 1][j][0]:
                    best[i + 1][j] = (c + k, (i, j, "l"))
            if j < m and c + 1.2 < best[i][j + 1][0]:
                best[i][j + 1] = (c + 1.2, (i, j, "p"))
    out = [""] * m
    i, j = n, m
    while best[i][j][1]:
        pi, pj, op = best[i][j][1]
        if op == "s":
            out[pj] = word[pi] + out[pj]
        elif op == "l" and pj:
            out[pj - 1] = word[pi] + out[pj - 1]
        i, j = pi, pj
    return out


def respell(word: str, phones: list[str]) -> str | None:
    letters = align(word, phones)
    # merge T R -> TR; keep (phone, stress, letters)
    seq = []
    for p, l in zip(phones, letters):
        b, s = (p[:2], int(p[2])) if p[-1].isdigit() else (p, None)
        if b == "R" and seq and seq[-1][0] == "T" and "t" in seq[-1][2]:
            seq[-1] = ("TR", None, "tr")
        elif b == "R" and seq and seq[-1][0] in VOW and seq[-1][0] == "ER":
            continue
        else:
            seq.append((b, s, l))
    vi = [i for i, x in enumerate(seq) if x[0] in VOW]
    if not vi:
        return None
    first_stress = next((i for i in vi if seq[i][1] == 1), vi[0])
    # consonant runs between vowels; ER before a vowel owns an R
    runs = []
    prev = -1
    for i in vi + [len(seq)]:
        runs.append([x[0] for x in seq[prev + 1:i]])
        prev = i
    for k, i in enumerate(vi):
        if seq[i][0] == "ER" and k + 1 < len(vi) and not runs[k + 1]:
            runs[k + 1] = ["R"]
    syls: list[list] = []  # [onset, nucleus, coda, tone]
    weak = lambda c: syls.append(["s" if c in ("S", "SH") else ONSET[c], "ơ", "", 2, "`"])

    def onset_and_glide(cs: list[str]) -> tuple[str, str]:
        """Emit weak syllables for all but the last consonant; return (onset phone, glide)."""
        cs = list(cs)
        glide = ""
        if cs and cs[-1] in ("W", "Y"):
            glide = cs.pop()
        for c in cs[:-1]:
            weak(c)
        return (cs[-1] if cs else ""), glide

    carry: list[str] = runs[0]
    for k, i in enumerate(vi):
        b, stress, let = seq[i]
        last = k == len(vi) - 1
        onset_cs, after = carry, runs[k + 1]
        # ---- split the consonants after this vowel into coda + next onset
        if last:
            tail, carry = after, []
        elif len(after) <= 1:
            tail, carry = ([], after) if after != ["NG"] else (["NG"], [])
        elif after[-1] in ("W", "Y"):
            tail, carry = after[:-2], after[-2:]
        else:
            tail, carry = after[:1], after[1:]
            if tail[0] in ("M", "N", "NG") and len(carry) > 1:  # Frankfurt, Windsor: drop the stop after a nasal
                carry = [c for j, c in enumerate(carry) if j == len(carry) - 1 or c not in STOPS or carry[j + 1] in ("R", "L")]
            elif tail[0] in ("R", "L") and len(carry) > 1 and carry[0] not in ("S", "SH", "TR") and carry[1] not in ("R", "L"):
                tail, carry = (tail + carry[:1]), carry[1:]
            elif len(carry) > 1 and tail[0] in STOPS and carry[0] in ("S", "Z") and carry[1] in ("TR",):
                carry = carry[1:]
        # next syllable starts with a doubled-in onset for short stressed "u" (money, double)
        if b == "AH" and stress and not tail and "a" not in let and len(carry) == 1 and carry[0] in {"N", "M", "P", "T", "K", "B", "D", "G"}:
            tail = [carry[0]]
        rcol = bool(tail) and tail[0] == "R"
        if rcol:
            tail = tail[1:]
        lcol = bool(tail) and tail[0] == "L"
        if lcol:
            tail = tail[1:]
        c = CODA.get(tail[0], "") if tail else ""
        closed = bool(c) or lcol
        tone = 1
        let_v = "".join(ch for ch in let if ch in "aeiouy")
        # ---- nucleus
        if b == "AH" and stress:
            if "a" in let_v:
                v = "a"
            elif closed or rcol:
                v = "â" if c in ("n", "ng") or lcol or tail[:1] == ["P"] else "ă"
            else:
                v = "a"
        elif b == "AH":
            fv = let_v[:1]
            if not fv and last and lcol:
                fv = "e"
            if last and tail and (tail[0] == "JH" or fv == "e" and c == "t" and tail[0] != "JH"):  # -age, -ness, -es, -ed, -et
                v = "i"
            elif fv == "a":
                v = "a"
            elif fv == "u" and c == "p":
                v = "â"
            elif fv in ("i", "y") and "o" not in let_v:
                v = "i"
            elif fv == "o" and not last and "u" not in let_v:
                v = "o" if closed else "ô"
            elif fv == "u" and not closed and not last:
                v = "u"
            else:
                v = "ơ"
            if last and lcol and v != "i":
                v, lcol, tone = "ô", False, 2
                closed = bool(c)
            elif last and c in ("n", "m") and (fv == "i" and "o" in let_v or runs[k][-1:] in (["SH"], ["ZH"])):
                v, tone = "â", 2
            elif last and c == "n" and runs[k][-1:] == ["M"] and fv == "e":  # -ment
                v = "e"
            elif last and v == "ơ" and not (c and c in "ptc"):
                tone = 2 if len(vi) > 1 and (not c or c == "n") else 1
        else:
            o, cl = NUC[b]
            v = cl if closed or (rcol and b != "EY") else o
            if b == "ER" and stress == 0 and let_v[:1] == "a" and not last and carry == ["R"]:  # Maria, not "mơ ri a"
                v = "a"
            if b in ("AA",) and let_v[:1] == "o" and not rcol:
                v = "o"
            if b == "OW" and last and not closed and len(vi) == 1:
                v = "âu"
            if b == "EH" and carry == ["R"] and re.search("arr|ar[ao]", word):  # Harry, Carolina
                v = "a"
            if b == "UW" and not c and onset_cs[-1:] == ["N"] and "ew" in let:
                v = "iu"
            if b == "UW" and c and onset_cs[-1:] == ["N"] and "ew" in let:
                v, c = "iu", ""
            if b == "AO" and lcol:
                v = "ô"
            if rcol and b in ("IH", "IY") and not closed:
                v = "ia"
            if rcol and b in ("UH", "UW") and not closed:
                v = "ua"
            if b == "EY" and lcol and not c:
                v = "eo"
        # ---- l coda
        if lcol:
            c = ""  # milk, gold, health: keep the l, drop the stop
            if v == "i":
                v = "iu" if last and onset_cs[-1:] != ["W"] else "in"
            elif v in ("e", "eo"):
                v = "eo"
            elif v in ("ai", "ao", "oi", "ua", "ia"):
                pass
            else:
                v = v + "n"
        # ---- onset
        on, gl = onset_and_glide(onset_cs)
        ons = ONSET.get(on, "")
        if v[-1:] in "n" and len(v) > 1:
            v, c = v[:-1], "n"
        if gl == "Y":
            if v == "u" and not c:
                v = "iu"
            elif v == "u":
                syls.append([ons, "i", "", 1, ""]); ons = ""
            elif v in ("ơ", "ô", "u", "ua") and b in ("AH", "ER", "UH") and "u" in let_v:
                v, c, tone = "iu", "", 1
            elif ons == "n" and "y" in let + seq[i - 1][2] and v in ("a", "o", "ô", "e", "ơ"):
                ons = "nh"
            elif v[0] == "i":
                pass
            else:
                syls.append([ons, "i", "", 1, ""]); ons = ""
        elif gl == "W":
            if ons == "c":
                ons = "qu"
                v = {"o": "a" if let_v[:1] == "a" else "o", "ua": "a"}.get(v, v)
                if v in ("u", "ua"):
                    ons = "c"
            else:
                g = GLIDE.get(v)
                if g == "oao" or g is None:
                    syls.append([ons, "u", "", 1, ""]); ons = ""
                else:
                    v = g
                if v == "uô" and not c:
                    v = "âu"
                if v in ("oă", "uâ") and not c:
                    v = "oa"
        if v in ("ă", "â") and not c:
            v = "a"
        # ---- spelling rules
        if c and v in ("ai", "ao", "oi", "âu", "ây", "eo", "iu", "ia", "ua", "oai", "uây"):
            if v == "ia": v = "iê"
            elif v == "ua": v = "uô"
            else: c = ""
        if v[-1] in "iyê" and v != "iê":
            c = {"ng": "nh", "c": "ch"}.get(c, c)
        if v == "oă" and c == "ch": c = "c"
        if ons == "qu" and v == "i" and not c: v = "y"
        if ons == "qu" and v[0] == "u": ons = "k"
        if c in ("p", "t", "c", "ch"):
            tone = 3
        level = "'" if i == first_stress else ("-" if stress else "")
        if last and b == "AH" and not c and let_v == "ia" and v == "i":  # Asia, Georgia
            syls.append([ons, "i", "", 1, level]); ons, v, level = "", "a", ""
        syls.append([ons, v, c, tone, level])
        # leftover tail: s/z/sh clusters and stops are dropped; a word-final -x keeps only the first stop
        if not last and len(tail) > 1:
            carry = tail[1:] + carry if tail[1] in ("S",) and carry and carry[0] in STOPS else carry
    out = []
    for o, v, c, t, lv in syls:
        o = {"c": "k", "g": "gh", "ng": "ngh"}.get(o, o) if v[0] in "eêiy" else o
        s = _add_tone(o + v + c, t)
        if not _is_syllable(s):
            return None
        out.append((lv if len(syls) > 1 else "") + s)
    return " ".join(out)


def load_cmu(path: Path) -> dict[str, list[str]]:
    d: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        w, *ph = line.split("#")[0].split()
        if re.fullmatch(r"[a-z]{2,}", w) and w not in d:
            d[w] = ph
    return d


def wiki_df(path: Path) -> collections.Counter:
    import pyarrow.parquet as pq
    df = collections.Counter()
    for b in pq.ParquetFile(path).iter_batches(1000, columns=["text"]):
        for t in b.column("text").to_pylist():
            if len(t) >= 2000:
                df.update({w.lower() for w in re.findall(r"[A-Za-zÀ-ỹ]+", t[:20000])})
    return df


def vietnamese(w: str) -> bool:
    """Valid Vietnamese syllable. Stop codas need a tone mark, so plain "it", "net", "hot" are free for English."""
    return _is_syllable(w) and not w.endswith(("p", "t", "c", "ch"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmudict", type=Path, required=True); ap.add_argument("--wiki", type=Path, required=True)
    ap.add_argument("--min-df", type=int, default=3)
    a = ap.parse_args()
    cmu, df = load_cmu(a.cmudict), wiki_df(a.wiki)
    # vowel-less words (letter names such as bbc, html) are left to the abbreviation rules
    words = [w for w in cmu if df[w] >= a.min_df and not vietnamese(w) and re.search("[aeiouy]", w) and w not in L.ENGLISH]
    out, bad = {}, []
    for w in words:
        r = respell(w, cmu[w])
        (out.__setitem__(w, r) if r else bad.append(w))
    dst = ROOT / "src/tiny_voca_vi/en_lexicon.txt"
    dst.write_text("\n".join(f"{w}={out[w]}" for w in sorted(out)) + "\n", encoding="utf-8")
    import gzip
    print(f"{len(out)} words, {dst.stat().st_size/1e3:.0f} KB raw, {len(gzip.compress(dst.read_bytes()))/1e3:.0f} KB gzip, failed {len(bad)}: {bad[:40]}")
