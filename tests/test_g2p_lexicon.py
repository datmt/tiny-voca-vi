"""Run: python tests/test_g2p_lexicon.py  (lexicon sanity, expected readings, Python/JS/TS parity)."""
import json, re, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tiny_voca_vi import lexicon as L
from tiny_voca_vi.g2p import _is_syllable, normalize_text, phonemize, strip_tone

from tiny_voca_vi.g2p import _EN, stress_features
plain_text = lambda t: re.sub("[↑↓→]", "", t).replace("‿", " ")
bare = lambda v: re.sub(r"(^|\s)['`-]", r"\1", v)
fails = []
for k, v in _EN.items():
    for w in bare(v).split():
        base, tone = strip_tone(w)
        if not _is_syllable(w) or (base.endswith(("p", "t", "c", "ch")) and len(base) > 1 and tone not in (3, 6)):
            fails.append(f"en_lexicon[{k}]: bad syllable '{w}'")
    if _is_syllable(k) and not k.endswith(("p", "t", "c", "ch")):
        fails.append(f"en_lexicon key '{k}' is also a Vietnamese word")
for tab in ("CURRENCY", "SYMBOL_CURRENCY", "UNITS", "ABBREV", "ENGLISH", "LETTERS"):
    for k, v in getattr(L, tab).items():
        for w in bare(v).split():
            if not _is_syllable(w):
                fails.append(f"{tab}[{k}]: '{w}' is not a Vietnamese syllable")
            base, tone = strip_tone(w)
            if base.endswith(("p", "t", "c", "ch")) and len(base) > 1 and tone not in (3, 6):
                fails.append(f"{tab}[{k}]: '{w}' stop coda needs sac/nang")
for k in L.ENGLISH:
    base, tone = strip_tone(k)
    if _is_syllable(k) and not (base.endswith(("p", "t", "c", "ch")) and tone not in (3, 6)):
        fails.append(f"ENGLISH key '{k}' is also a Vietnamese word")

CASES = {
    "100 USD": "một trăm đô la Mỹ", "1.250,5 EUR": "một nghìn hai trăm năm mươi phẩy năm ơ rô",
    "$50": "năm mươi đô la", "$4,5 tỷ": "bốn phẩy năm tỷ đô la", "$1,250.50": "một nghìn hai trăm năm mươi phẩy năm mươi đô la",
    "€20": "hai mươi ơ rô", "20€": "hai mươi ơ rô", "US$5": "năm đô la", "50 triệu USD": "năm mươi triệu đô la Mỹ",
    "4.000 USD/ounce": "bốn nghìn đô la Mỹ một ao xơ", "50.000đ/kg": "năm mươi nghìn đồng một ki lô gam",
    "80 triệu đồng/lượng": "tám mươi triệu đồng một lượng", "EUR/USD": "ơ rô đô la Mỹ", "$70/thùng": "bảy mươi đô la một thùng",
    "120 km/h": "một trăm hai mươi ki lô mét trên giờ", "5 m/s": "năm mét trên giây", "5kg": "năm ki lô gam", "30 m2": "ba mươi mét vuông", "25°C": "hai mươi lăm độ xê",
    "10 pound": "mười pao", "3 ounces": "ba ao xơ", "10h30": "mười giờ ba mươi", "8h": "tám giờ",
    "TP.HCM": "thành phố Hồ Chí Minh", "TP. Đà Nẵng": "thành phố Đà Nẵng", "PGS.TS. Lan": "phó giáo sư tiến sĩ Lan",
    "UBND tỉnh": "ủy ban nhân dân tỉnh", "GDP tăng 8,05%": "gi đi pi tăng tám phẩy không năm phần trăm",
    "COVID-19": "cô vít mười chín", "dùng AI": "dùng ây ai", "AI ĐÓ": "AI ĐÓ", "ai đó": "ai đó", "XYZ rồi": "ích i dét rồi",
    "TIN NÓNG": "TIN NÓNG", "và/hoặc": "và/hoặc", "5G mới": "năm giê mới", "Facebook": "phây búc",
    "\u00d0ại chúng": "Đại chúng", "\u00f0ại": "đại", "\u00d0\u00d4NG": "ĐÔNG", "100.000\u00f0": "một trăm nghìn đồng", "Vi\u200bệt": "Việt",
    "Ông nói (trong họp báo) rằng xong.": "Ông nói, trong họp báo, rằng xong.", "Xong (nhé).": "Xong, nhé.",
    "Hà Nội - thủ đô - rất đẹp.": "Hà Nội — thủ đô — rất đẹp.", "Tiêu đề\nĐoạn một\n- Mục một\n- Mục hai": "Tiêu đề. Đoạn một. Mục một. Mục hai",
    "dòng bị\nngắt giữa câu.": "dòng bị ngắt giữa câu.", "Anh nói... rồi im.": "Anh nói, rồi im.", "Xong... Rồi đi.": "Xong. Rồi đi.", "phở, v.v. đều ngon.": "phở, vân vân đều ngon.",
    "Bà A. Nguyễn": "Bà A Nguyễn", "giai đoạn 2020-2025": "giai đoạn hai nghìn không trăm hai mươi đến hai nghìn không trăm hai mươi lăm", "tỷ số 3-1": "tỷ số ba-một",
    "giá 12,5 VND nhé": "giá mười hai phẩy năm đồng nhé",
    "Opasada": "ô pa sa đa", "sala": "xa la", "SALA": "xa la", "Pleiku": "pờ lây ku", "Đắk Lắk": "đắc lắc", "Québec": "quê béc",
    "Kyoto": "ki ô tô", "Daniel": "đa ni en", "Korea": "kô rê a", "Windsor": "uyn dơ", "Boston": "bót tờn", "VnExpress": "vê nờ ích sờ pờ rét",
    "Lake": "lếch", "update": "ấp đết", "Maria": "ma ri a", "California": "ca li pho ni a", "nation": "nây sần", "Frankfurt": "phờ rang phớt",
    "José": "hô xê", "bébé": "bê bê", "rivière": "ri vi e", "gamebox": "gêm bóc", "livescore": "lai sờ co", "McDonald's": "mớc đo nốt", "don't": "đôn", "SBS đưa tin": "ét bê ét đưa tin", "ACB": "a xê bê", "THE WORLD": "THE uơn", "constructor": "con sờ trắc tơ",
    "Giovanni": "di ô va ni", "Yamaha": "i a ma ha", "Buddha": "bu đa", "xoong": "xoong",
    "50.000 VND": "năm mươi nghìn đồng", "1.250 điểm": "một nghìn hai trăm năm mươi điểm", "ngày 5/3/2024": "ngày năm tháng ba năm hai nghìn không trăm hai mươi tư",
}
for t, want in CASES.items():
    got = plain_text(normalize_text(t))
    if got != want:
        fails.append(f"{t!r}: got {got!r}, want {want!r}")

STRESS = {"Palsada": "↑pan‿sa‿đa", "Opasada": "ô‿↑pa‿sa‿đa", "Berlusconi": "→bơ‿lớt‿↑cô‿ni", "banana": "ba‿↑na‿na", "California": "→ca‿li‿↑pho‿ni‿a",
          "Facebook": "↑phây‿búc", "hotel": "hô‿↑teo", "clip": "↓cờ‿↑líp", "cafe": "cà phê", "Hanoi": "hà nội", "taxi": "tắc xi", "lake": "lếch", "Việt Nam": "Việt Nam"}
for t, want in STRESS.items():
    if normalize_text(t) != want:
        fails.append(f"stress {t!r}: got {normalize_text(t)!r}, want {want!r}")
from tiny_voca_vi.g2p import respell_foreign
import random
rng = random.Random(0)
fuzz = ["".join(rng.choice("aeiouyaeioubcdđfghjklmnpqrstvwxzéñüôđ") for _ in range(rng.randint(2, 11))) for _ in range(4000)]
for w in fuzz:
    r = respell_foreign(w)
    for x in (plain_text(r[0]).split() if r else []):
        if not _is_syllable(x):
            fails.append(f"respell {w!r}: bad syllable {x!r}")
fails = fails[:20]
# parity corpus: cases + every lexicon key in contexts + plain Vietnamese (ordinary text must be unchanged by the new stage)
corpus = list(CASES) + [f"{p}{k}{s}" for tab in ("CURRENCY", "UNITS", "ABBREV", "ENGLISH") for k in getattr(L, tab) for p, s in (("", ""), ("giá 12,5 ", " nhé."), ("3", "/kg"))]
extra = Path(sys.argv[1]) if len(sys.argv) > 1 else None
plain = [x for x in extra.read_text(encoding="utf-8").splitlines() if x.strip()] if extra else []
corpus += plain + fuzz + list(_EN) + [a + b for a, b in zip(list(_EN)[::7], list(_EN)[3::7])]
idem = [t for t in corpus if normalize_text(normalize_text(t)) != normalize_text(t)]
print("not idempotent:", len(idem), [(normalize_text(t), normalize_text(normalize_text(t))) for t in idem[:8]])
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "c.json"; f.write_text(json.dumps(corpus), encoding="utf-8")
    for mod, load in (("g2p.js", "require(p)"), ("g2p.ts", "await import(p)")):
        code = f"globalThis.TINYVOCA_EN=require({json.dumps(str(ROOT/"web/en_lexicon.js"))});const p={json.dumps(str(ROOT/'web'/mod))};const g={load};const c=JSON.parse(require('fs').readFileSync({json.dumps(str(f))},'utf8'));console.log(JSON.stringify(c.map(t=>{{const u=g.phonemize(t);return [u.normalizedText,u.phonemeIds,u.toneIds,u.sylPos,u.stress,g.stressFeatures(u)]}})))"
        r = subprocess.run(["node", "-e", f"(async()=>{{{code}}})()"], capture_output=True, text=True)
        if r.returncode:
            fails.append(f"{mod}: {r.stderr[-600:]}"); continue
        bad = 0
        for t, o in zip(corpus, json.loads(r.stdout)):
            u = phonemize(t)
            if [u.normalized_text, u.phoneme_ids, list(u.tone_ids), list(u.syl_pos), u.stress] != o[:5] or any(abs(a - b) > 1e-9 for a, b in zip(sum(stress_features(u), []), o[5])):
                bad += 1
                if bad <= 3: fails.append(f"{mod} parity {t!r}: py {u.normalized_text!r} js {o[0]!r}")
        print(f"{mod}: {bad} mismatches / {len(corpus)}")
print("\n".join(fails) or "ALL PASS"); sys.exit(bool(fails))
