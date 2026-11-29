// Deterministic rule-based Northern (Hanoi) Vietnamese text normalizer, G2P, and chunker.
// Bit-for-bit mirror of src/tiny_voca_vi/g2p.py (< 10 KB, zero binary dictionary).
// Works in classic Web Workers (self.TinyVocaG2P), browser window, and Node.

(function (root) {
  const SPECIALS = ["<pad>", "<bos>", "<eos>", "<sp>", ",", ".", "?", "!", ";", ":", "—"];
  const PUNCTUATION = new Set([",", ".", "?", "!", ";", ":", "—"]);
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

  const SYMBOLS = [...SPECIALS, ...ONSETS, ...VOWELS, ...GLIDES, ...EXTRA_CODAS];
  const SYMBOL_TO_ID = Object.fromEntries(SYMBOLS.map((s, i) => [s, i]));

  const TONE_COMBINING = {
    "\u0300": 2, // huyền
    "\u0301": 3, // sắc
    "\u0309": 4, // hỏi
    "\u0303": 5, // ngã
    "\u0323": 6, // nặng
  };

  const ONSET_RULES = [
    ["ngh", "ŋ"], ["ng", "ŋ"], ["nh", "ɲ"], ["ch", "tɕ"], ["tr", "tɕ"],
    ["th", "tʰ"], ["ph", "f"], ["kh", "x"], ["gh", "ɣ"], ["gi", "z"],
    ["qu", "kw"],
    ["b", "b"], ["m", "m"], ["v", "v"], ["t", "t"], ["đ", "d"],
    ["n", "n"], ["l", "l"], ["s", "s"], ["x", "s"], ["d", "z"],
    ["r", "z"], ["c", "k"], ["k", "k"], ["g", "ɣ"], ["h", "h"], ["p", "p"],
  ];

  const CODA_RULES = [
    ["ng", "ŋ"], ["nh", "ɲ"], ["ch", "c"],
    ["m", "m"], ["n", "n"], ["p", "p"], ["t", "t"], ["c", "k"],
  ];

  const OVERRIDES = {
    internet: [["i", 1, 1], ["n", 1, 2], ["t", 1, 0], ["ɤ", 1, 1], ["n", 3, 0], ["ɛ", 3, 1], ["t", 3, 2]],
    email: [["i", 1, 1], ["m", 1, 0], ["e", 1, 1], ["w", 1, 2]],
    video: [["v", 1, 0], ["i", 1, 1], ["d", 1, 0], ["e", 1, 1], ["o", 1, 1]],
    ai: [["aː", 1, 1], ["j", 1, 2]],
  };

  const DIGITS_VI = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"];
  const VOWEL_CHARS = "aăâeêioôơuưy";

  const NUCLEUS_MAP = {
    i: "i", y: "i", ê: "e", e: "ɛ", ư: "ɯ", ơ: "ɤ", â: "ə",
    a: "aː", ă: "a", u: "u", ô: "o", o: "ɔ",
    ia: "iə", iê: "iə", ya: "iə", yê: "iə",
    ưa: "ɯə", ươ: "ɯə", ua: "uə", uô: "uə",
  };
  const J_RHYMES = new Set(["ai", "ay", "ây", "oi", "ôi", "ơi", "ui", "ưi"]);
  const W_RHYMES = new Set(["ao", "au", "âu", "eo", "êu", "iu", "ưu"]);
  const J_PREFIX = new Set(["a", "ă", "â", "o", "ô", "ơ", "u", "ư", "iê", "ươ", "uô"]);

  function stripTone(syllable) {
    const nfd = syllable.toLowerCase().normalize("NFD");
    let tone = 1;
    let kept = "";
    for (const ch of nfd) {
      if (ch in TONE_COMBINING) tone = TONE_COMBINING[ch];
      else kept += ch;
    }
    return [kept.normalize("NFC"), tone];
  }

  function numberToWords(n) {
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
    const units = [[1_000_000_000, "tỷ"], [1_000_000, "triệu"], [1_000, "nghìn"]];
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

  function normalizeText(text) {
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

  function phonemizeSyllable(raw) {
    const low = raw.toLowerCase().normalize("NFC");
    if (low in OVERRIDES) return [...OVERRIDES[low]];
    const [base, tone] = stripTone(low);
    if (!base) return [];

    const out = [];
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

    let coda = null;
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

  const TOKEN_SPLIT_RE = /[A-Za-zÀ-ỹà-ỹ]+|[,.;:!?—]/g;

  function phonemize(text) {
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

  // Natural Vietnamese syntactic break words (conjunctions / prepositions) for emergency splits
  // of very long unpunctuated clauses (> 35 syllables), so we never chop inside 2-syllable compounds
  // like "ủng hộ", "tổ chức", "thành công".
  const BREAK_BEFORE = new Set([
    "và", "nhưng", "tuy", "để", "khi", "nếu", "vì", "bởi", "mà", "rằng",
    "trong", "tại", "với", "cho", "theo", "trên", "dưới", "sau", "trước", "cùng",
  ]);

  function splitLongClause(clause, maxWords) {
    const words = clause.split(/\s+/);
    if (words.length <= maxWords) return [clause];
    const parts = [];
    let start = 0;
    while (start < words.length) {
      if (words.length - start <= maxWords) {
        parts.push(words.slice(start).join(" "));
        break;
      }
      // Search backward from start+maxWords down to start+maxWords/2 for a safe function-word boundary
      let cut = start + maxWords;
      const minCut = start + Math.max(6, Math.floor(maxWords * 0.55));
      for (let i = Math.min(start + maxWords, words.length - 2); i >= minCut; i--) {
        const clean = words[i].toLowerCase().replace(/^[,.;:!?—]+|[,.;:!?—]+$/g, "");
        if (BREAK_BEFORE.has(clean)) {
          cut = i;
          break;
        }
      }
      parts.push(words.slice(start, cut).join(" "));
      start = cut;
    }
    return parts;
  }

  // Split text cleanly at sentence/clause punctuation ONLY (never blindly mid-word).
  // Short first chunk splits at the first real punctuation mark (comma/semicolon/colon) when available;
  // clauses up to ~38 syllables stay intact so 2-syllable Vietnamese compounds are never split.
  function chunkText(text, firstMaxWords = 14, maxWords = 38) {
    const norm = normalizeText(text);
    if (!norm) return [];
    const rawSents = norm.split(/(?<=[.!?])\s+/).map((s) => s.trim()).filter(Boolean);
    const chunks = [];

    for (let sIdx = 0; sIdx < rawSents.length; sIdx++) {
      let sent = rawSents[sIdx];
      if (!/[.!?]$/.test(sent)) sent += ".";
      const sentWords = sent.split(/\s+/);

      // Keep normal sentences intact when not first chunk (or when already short)
      const isFirst = chunks.length === 0;
      if (sentWords.length <= (isFirst ? firstMaxWords : maxWords)) {
        chunks.push(sent);
        continue;
      }

      // Split on real clause punctuation (, ; : —) first
      const clauses = sent.split(/(?<=[,;:—])\s+/).map((c) => c.trim()).filter(Boolean);
      if (clauses.length > 1) {
        let buf = [];
        for (const clause of clauses) {
          const cw = clause.split(/\s+/);
          const cap = chunks.length === 0 ? firstMaxWords : maxWords;
          if (buf.length > 0 && buf.length + cw.length > cap) {
            chunks.push(buf.join(" "));
            buf = [];
          }
          // Recompute cap AFTER flushing buf!
          const curCap = chunks.length === 0 ? firstMaxWords : maxWords;
          if (cw.length > curCap) {
            if (buf.length > 0) { chunks.push(buf.join(" ")); buf = []; }
            chunks.push(...splitLongClause(clause, maxWords));
          } else {
            buf.push(...cw);
          }
        }
        if (buf.length > 0) chunks.push(buf.join(" "));
      } else {
        // Single unpunctuated sentence: only split if truly long (> maxWords) using syntactic boundaries
        chunks.push(...splitLongClause(sent, maxWords));
      }
    }
    return chunks.filter((c) => /[A-Za-zÀ-ỹà-ỹ]/.test(c));
  }

  const api = { SYMBOLS, SYMBOL_TO_ID, normalizeText, phonemizeSyllable, phonemize, chunkText };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.TinyVocaG2P = api;
})(typeof self !== "undefined" ? self : globalThis);
