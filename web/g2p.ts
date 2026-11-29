// Deterministic rule-based Northern (Hanoi) Vietnamese text normalizer & G2P.
// Bit-for-bit mirror of src/tiny_voca_vi/g2p.py (< 10 KB, zero binary dictionary).

export const SPECIALS = ["<pad>", "<bos>", "<eos>", "<sp>", ",", ".", "?", "!", ";", ":", "—"];
export const PUNCTUATION = new Set([",", ".", "?", "!", ";", ":", "—"]);

const ONSETS = [
  "b", "m", "f", "v", "t", "tʰ", "d", "n", "l", "s", "z",
  "tɕ", "ɲ", "k", "x", "ɣ", "ŋ", "h", "p",
];
const VOWELS = [
  "i", "e", "ɛ", "ɯ", "ɤ", "ə", "aː", "a", "u", "o", "ɔ",
  "iə", "ɯə", "uə",
];
const GLIDES = ["w", "j"];
const EXTRA_CODAS = ["c"];

export const SYMBOLS: string[] = [...SPECIALS, ...ONSETS, ...VOWELS, ...GLIDES, ...EXTRA_CODAS];
export const SYMBOL_TO_ID: Record<string, number> = Object.fromEntries(SYMBOLS.map((s, i) => [s, i]));

const TONE_COMBINING: Record<string, number> = {
  "\u0300": 2, // huyền
  "\u0301": 3, // sắc
  "\u0309": 4, // hỏi
  "\u0303": 5, // ngã
  "\u0323": 6, // nặng
};

const ONSET_RULES: [string, string][] = [
  ["ngh", "ŋ"], ["ng", "ŋ"], ["nh", "ɲ"], ["ch", "tɕ"], ["tr", "tɕ"],
  ["th", "tʰ"], ["ph", "f"], ["kh", "x"], ["gh", "ɣ"], ["gi", "z"],
  ["qu", "kw"],
  ["b", "b"], ["m", "m"], ["v", "v"], ["t", "t"], ["đ", "d"],
  ["n", "n"], ["l", "l"], ["s", "s"], ["x", "s"], ["d", "z"],
  ["r", "z"], ["c", "k"], ["k", "k"], ["g", "ɣ"], ["h", "h"], ["p", "p"],
];

const CODA_RULES: [string, string][] = [
  ["ng", "ŋ"], ["nh", "ɲ"], ["ch", "c"],
  ["m", "m"], ["n", "n"], ["p", "p"], ["t", "t"], ["c", "k"],
];

type SylTok = [string, number, number];

const OVERRIDES: Record<string, SylTok[]> = {
  internet: [["i", 1, 1], ["n", 1, 2], ["t", 1, 0], ["ɤ", 1, 1], ["n", 3, 0], ["ɛ", 3, 1], ["t", 3, 2]],
  email: [["i", 1, 1], ["m", 1, 0], ["e", 1, 1], ["w", 1, 2]],
  video: [["v", 1, 0], ["i", 1, 1], ["d", 1, 0], ["e", 1, 1], ["o", 1, 1]],
  ai: [["aː", 1, 1], ["j", 1, 2]],
};

const DIGITS_VI = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"];
const VOWEL_CHARS = "aăâeêioôơuưy";

export function stripTone(syllable: string): [string, number] {
  const nfd = syllable.toLowerCase().normalize("NFD");
  let tone = 1;
  let kept = "";
  for (const ch of nfd) {
    if (ch in TONE_COMBINING) tone = TONE_COMBINING[ch];
    else kept += ch;
  }
  return [kept.normalize("NFC"), tone];
}

export function numberToWords(n: number): string {
  if (n < 0) return "âm " + numberToWords(-n);
  if (n < 10) return DIGITS_VI[n];
  if (n < 20) {
    if (n === 10) return "mười";
    if (n === 15) return "mười lăm";
    return "mười " + DIGITS_VI[n - 10];
  }
  if (n < 100) {
    const tens = Math.floor(n / 10), ones = n % 10;
    const head = DIGITS_VI[tens] + " mươi";
    if (ones === 0) return head;
    if (ones === 1) return head + " mốt";
    if (ones === 4) return head + " tư";
    if (ones === 5) return head + " lăm";
    return head + " " + DIGITS_VI[ones];
  }
  if (n < 1000) {
    const hundreds = Math.floor(n / 100), rem = n % 100;
    const head = DIGITS_VI[hundreds] + " trăm";
    if (rem === 0) return head;
    if (rem < 10) return head + " linh " + DIGITS_VI[rem];
    return head + " " + numberToWords(rem);
  }
  const units: [number, string][] = [[1_000_000_000, "tỷ"], [1_000_000, "triệu"], [1_000, "nghìn"]];
  for (const [scale, label] of units) {
    if (n >= scale) {
      const major = Math.floor(n / scale), rem = n % scale;
      const head = numberToWords(major) + " " + label;
      if (rem === 0) return head;
      if (rem < 100 && scale >= 1_000) {
        if (rem < 10) return head + " không trăm linh " + DIGITS_VI[rem];
        return head + " không trăm " + numberToWords(rem);
      }
      return head + " " + numberToWords(rem);
    }
  }
  return String(n);
}

export function normalizeText(text: string): string {
  let s = text.normalize("NFC")
    .replaceAll("…", ".").replaceAll("–", "—")
    .replaceAll("“", "").replaceAll("”", "").replaceAll('"', "");
  s = s.replace(/(ngày\s+)?\b(\d{1,2})\/(\d{1,2})\/(\d{4})\b/gi, (_, p, d, mo, y) =>
    `${p || "ngày "}${numberToWords(Number(d))} tháng ${numberToWords(Number(mo))} năm ${numberToWords(Number(y))}`);
  s = s.replace(/\b(\d+(?:\.\d{3})*)(?:,(\d+))?%/g, (_, w, f) => {
    const whole = Number(w.replaceAll(".", ""));
    if (f) {
      const frac = f.length > 2 ? [...f].map((c) => DIGITS_VI[Number(c)]).join(" ") : numberToWords(Number(f));
      return `${numberToWords(whole)} phẩy ${frac} phần trăm`;
    }
    return `${numberToWords(whole)} phần trăm`;
  });
  s = s.replace(/\b(\d+(?:\.\d{3})*)\s?(?:đ|VND|VNĐ)(?![A-Za-zÀ-ỹà-ỹ])/g, (_, w) =>
    `${numberToWords(Number(w.replaceAll(".", "")))} đồng`);
  s = s.replace(/\b(\d+(?:\.\d{3})*),(\d+)\b/g, (_, w, f) =>
    `${numberToWords(Number(w.replaceAll(".", "")))} phẩy ${numberToWords(Number(f))}`);
  s = s.replace(/\b\d{1,3}(?:\.\d{3})+\b|\b\d+\b/g, (m) => {
    const raw = m.replaceAll(".", "");
    if (raw.length > 12) return [...raw].map((c) => DIGITS_VI[Number(c)]).join(" ");
    return numberToWords(Number(raw));
  });
  return s.replace(/\s+/g, " ").trim();
}

const NUCLEUS_MAP: Record<string, string> = {
  i: "i", y: "i", ê: "e", e: "ɛ", ư: "ɯ", ơ: "ɤ", â: "ə",
  a: "aː", ă: "a", u: "u", ô: "o", o: "ɔ",
  ia: "iə", iê: "iə", ya: "iə", yê: "iə",
  ưa: "ɯə", ươ: "ɯə", ua: "uə", uô: "uə",
};

const J_RHYMES = new Set(["ai", "ay", "ây", "oi", "ôi", "ơi", "ui", "ưi"]);
const W_RHYMES = new Set(["ao", "au", "âu", "eo", "êu", "iu", "ưu"]);
const J_PREFIX = new Set(["a", "ă", "â", "o", "ô", "ơ", "u", "ư", "iê", "ươ", "uô"]);

export function phonemizeSyllable(raw: string): SylTok[] {
  const low = raw.toLowerCase().normalize("NFC");
  if (low in OVERRIDES) return [...OVERRIDES[low]];
  const [base, tone] = stripTone(low);
  if (!base) return [];

  const out: SylTok[] = [];
  let rest = base;
  let medialW = false;

  if (rest === "gi" || (rest.startsWith("gi") && rest.length > 2 && !VOWEL_CHARS.includes(rest[2]))) {
    out.push(["z", tone, 0]);
    rest = "i" + rest.slice(2);
  } else if (rest.startsWith("giê")) {
    out.push(["z", tone, 0]);
    rest = "iê" + rest.slice(3);
  } else {
    for (const [pat, ph] of ONSET_RULES) {
      if (rest.startsWith(pat)) {
        if (ph === "kw") {
          out.push(["k", tone, 0]);
          medialW = true;
          rest = rest.slice(pat.length);
          if (!rest || !VOWEL_CHARS.includes(rest[0])) {
            medialW = false;
            rest = "u" + rest;
          }
        } else {
          out.push([ph, tone, 0]);
          rest = rest.slice(pat.length);
        }
        break;
      }
    }
  }
  if (!rest) return out;

  let coda: string | null = null;
  for (const [pat, ph] of CODA_RULES) {
    if (rest.endsWith(pat) && rest.length > pat.length) {
      coda = ph;
      rest = rest.slice(0, -pat.length);
      break;
    }
  }

  if (!medialW && rest.length >= 2) {
    if (rest[0] === "o" && "aăe".includes(rest[1])) {
      medialW = true;
      rest = rest.slice(1);
    } else if (rest[0] === "u" && "âêơy".includes(rest[1])) {
      medialW = true;
      rest = rest.slice(1);
    }
  }

  if (coda === null && rest.length >= 2) {
    if (rest === "iêu" || rest === "yêu") { rest = "iê"; coda = "w"; }
    else if (rest === "ươi") { rest = "ươ"; coda = "j"; }
    else if (rest === "ươu") { rest = "ươ"; coda = "w"; }
    else if (rest === "uôi") { rest = "uô"; coda = "j"; }
    else if (rest === "uyê") { /* keep */ }
    else if ((rest.endsWith("i") || rest.endsWith("y")) && !J_RHYMES.has(rest)) {
      if (J_PREFIX.has(rest.slice(0, -1))) { coda = "j"; rest = rest.slice(0, -1); }
    } else if (J_RHYMES.has(rest)) {
      coda = "j";
      rest = rest === "ay" ? "ă" : rest.slice(0, -1);
    } else if (W_RHYMES.has(rest)) {
      coda = "w";
      rest = rest === "au" ? "ă" : rest.slice(0, -1);
    } else if (rest === "uya") {
      medialW = true;
      rest = "iê";
    }
  }

  const nuc = rest === "a" && (coda === "ɲ" || coda === "c") ? "ɛ" : NUCLEUS_MAP[rest];
  if (medialW) out.push(["w", tone, 1]);
  if (nuc) out.push([nuc, tone, 1]);
  else {
    for (const ch of rest) {
      if (NUCLEUS_MAP[ch]) out.push([NUCLEUS_MAP[ch], tone, 1]);
    }
  }
  if (coda !== null) out.push([coda, tone, 2]);
  return out;
}

export interface TokenizedUtterance {
  symbols: string[];
  phonemeIds: number[];
  toneIds: number[];
  sylPos: number[];
  normalizedText: string;
}

const TOKEN_SPLIT_RE = /[A-Za-zÀ-ỹà-ỹ]+|[,.;:!?—]/g;

export function phonemize(text: string): TokenizedUtterance {
  const normalizedText = normalizeText(text);
  const pieces = normalizedText.match(TOKEN_SPLIT_RE) ?? [];
  const symbols = ["<bos>"];
  const toneIds = [0];
  const sylPos = [3];
  let prevWasWord = false;
  for (const piece of pieces) {
    if (PUNCTUATION.has(piece)) {
      symbols.push(piece); toneIds.push(0); sylPos.push(3);
      prevWasWord = false;
    } else {
      if (prevWasWord) { symbols.push("<sp>"); toneIds.push(0); sylPos.push(3); }
      for (const [ph, t, pos] of phonemizeSyllable(piece)) {
        if (ph in SYMBOL_TO_ID) { symbols.push(ph); toneIds.push(t); sylPos.push(pos); }
      }
      prevWasWord = true;
    }
  }
  symbols.push("<eos>"); toneIds.push(0); sylPos.push(3);
  return {
    symbols,
    phonemeIds: symbols.map((s) => SYMBOL_TO_ID[s]),
    toneIds,
    sylPos,
    normalizedText,
  };
}
