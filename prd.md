# Product Requirements Document (PRD): TinyVoca-Vi (In-Browser Vietnamese TTS Engine)

> **Note:** this is the original V1 plan. Several choices changed (vocoder, alignment, GAN, voices, download budget). See [`architecture.md`](architecture.md) for the system as built, results against these targets (§9) and lessons learned (§11).

| Field | Details |
| --- | --- |
| **Project Name** | TinyVoca-Vi (working title) |
| **V1 Scope** | **One Northern (*miền Bắc*) female voice**, WASM-only browser runtime |
| **Target Platform** | Web browsers: Chrome, Edge, Safari, Firefox (desktop and mobile) |
| **Core Stack** | PyTorch (training on local DGX Spark GB10), ONNX Runtime Web (WASM SIMD), rule-based Northern Vietnamese G2P (shared spec in Python + TS), Web Audio API |
| **Model Footprint Target** | ~3–5M parameters; model download ≤ 7 MB |
| **Audio Output** | 24 kHz mono PCM |
| **Technical Design** | See [`architecture.md`](architecture.md) |

**Operating principle:** validate fast, fail fast. Compute is local (DGX Spark GB10, `$0` marginal GPU cost), so budgets are **wall-clock time**, not cloud GPU dollars. Each phase has a time cap, an exit criterion, and a kill criterion. No phase starts until the previous gate passes.

---

## 1. Motivation & Problem Statement

High-quality Vietnamese Text-to-Speech (TTS) currently forces developers into a trade-off:

* **Cloud APIs** (Azure, Google Cloud, ElevenLabs) sound natural, but add network latency, per-character costs, and privacy concerns, and do not work offline.
* **Open-source neural TTS models** (VieNeu-TTS, Kokoro-82M, LLM-based speech models) sound good, but at 80M–1.7B+ parameters they are too large to download on mobile and too slow on CPU-only browser tabs, especially Safari/iOS.
* **Lightweight/legacy engines** (`espeak-ng`, Piper `vi_VN-vais1000-medium` at ~30–60 MB) are either robotic or still tens of MB.

**The opportunity:** adapt the Apache-2.0 `n4ze3m/tiny-voca` paradigm—a small non-autoregressive acoustic model paired with a ~25k-parameter differentiable source-filter synthesizer—and combine it with a tiny (< 50 KB) deterministic rule-based Northern Vietnamese G2P front-end. The result is a **≤ 15 MB compressed, 24 kHz Vietnamese voice** that runs faster than real time on one browser CPU thread and works offline after first load.

**The bet to validate first:** that a ~25k-parameter DSP source-filter head driven by a ~3–5M acoustic model renders all six Vietnamese tones—especially glottalized *ngã* and *nặng*—cleanly enough that listeners prefer it to existing lightweight options.

---

## 2. Goals, Non-Goals & Success Metrics

### Goals (V1)

1. **Browser-first execution:** no backend, no Python at runtime, 100% offline after the first load.
2. **Accurate tones:** all 6 Vietnamese tones realized correctly and without buzz, for one Northern female voice.
3. **Fast on modest hardware:** faster than real time on a single WASM thread, including Safari/iOS.
4. **Deterministic controls:** speaking speed, pitch shift, and pause length (same input and settings give the exact same waveform).

### Non-Goals (V1)

* Multiple voices, male voices, or Southern/Central dialects (deferred; see §8).
* Vietnamese-English code-switching beyond Vietnamized loanword readings.
* WebGPU or multi-threaded WASM backends.
* Voice cloning, emotional/expressive prosody, sub-sentence token streaming.

### Success Metrics (V1)

| Metric | Target | Measurement |
| --- | --- | --- |
| **Total download** | ≤ 15 MB compressed (model ≤ 7 MB + ORT-web runtime + rule-based G2P/overrides + SDK) | Network transfer size (Brotli/Gzip), itemized per file |
| **RTF (WASM, 1 thread)** | ≤ 0.15 on a mid-range laptop (Chrome, Safari); ≤ 0.20 on a reference phone (iPhone 12-class, mid-range Android) | Median over the general evaluation set in real browsers |
| **Time to first audio (warm)** | ≤ 300 ms from `speak()` to first PCM frame, for any sentence length | Model loaded and warmed; uses the short first chunk (`architecture.md` §7.3) |
| **Cold start** | ≤ 2 s from cached assets to ready (laptop); safe peak RAM on Safari/iOS | `create()` including session warm-up |
| **Intelligibility** | CER (with diacritics) within +2 percentage points of `PhoWhisper`'s CER on real/teacher reference recordings of the same speaker | Same ASR (`vinai/PhoWhisper`) and sentences for both |
| **Tone accuracy** | ≥ 95% of target syllables correct on carrier-sentence minimal pairs, and ≥ 90% of the reference recordings' score | `architecture.md` §8 |
| **Preference vs. baseline** | Preferred, or rated on par at less than half the size, by ≥ 60% of native Northern listeners | Blind A/B, 5–10 listeners, ~20 pairs, against Piper `vi_VN-vais1000-medium` (~30–60 MB, 22.05 kHz) |
| **Naturalness (V1 sign-off only)** | MOS ≥ 3.8 / 5 | Small blind MOS test |

---

## 3. Approach Summary

Full detail in [`architecture.md`](architecture.md). Key decisions:

| Decision | Choice | Why (fast iteration / fail fast) |
| --- | --- | --- |
| Base codebase | Adapt `n4ze3m/tiny-voca` (Apache-2.0) | Working ~25k DSP source-filter head + ONNX export already exists; don't rebuild from scratch |
| Front-end / G2P | Rule-based Northern Vietnamese G2P (~250 lines, < 10 KB) + < 50 KB JSON overrides (no `sea-g2p`) | *Chữ Quốc Ngữ* is ~99% phonemic; avoids porting `sea-g2p` to WASM or bundling its ~50 MB multilingual `.bin`, and yields exact `onset/rhyme/coda` and `tone_id` directly |
| Model | FastSpeech 2–style encoder (4 blocks) + variance adaptor + decoder (2 blocks) + DSP source-filter head, ~3.2–4.5M params | Small, non-autoregressive, trains in hours on local GB10 |
| Tone modeling | Tone embedding + syllable-position embedding per phoneme; **frame-level** F0 prediction | Vietnamese tone is a contour within the rhyme; phoneme-level pitch is not enough |
| Alignment | Learned alignment (MAS against log-mel targets), trained jointly; **no MFA** | Removes an external pipeline; G2P changes need no re-alignment |
| Pitch targets | Pure-PyTorch `RMVPE` / `torchfcpe` on GB10 GPU (no `pyworld`) | Cleaner on glottalized tones and avoids ARM64 (`aarch64`) build issues |
| Losses | Multi-resolution STFT + **log-mel L1** (needed for MAS) + variance L1; **GAN only if needed** | Stable, fast experiments on GB10 |
| Training data | Single Northern female speaker (Apache-2.0 `VieNeu-TTS` teacher distillation if `VieNeu-TTS-140h` lacks a single 15–20 h female speaker) | One variable at a time; synthetic single-speaker data also speeds up MAS convergence |
| Precision | FP16-stored weights with `Cast(FP16→FP32)` compute by default; INT8 only if measured faster and clean | Halves download size while keeping fast FP32 WASM SIMD math |
| Runtime | Web Worker + ORT-web WASM 1-thread + AudioWorklet queue | Works everywhere without cross-origin isolation |

---

## 4. Browser SDK Interface (V1)

```typescript
import { TinyVocaVi } from 'tiny-voca-vi';

const tts = await TinyVocaVi.create({
  modelUrl: '/assets/tiny-voca-vi.onnx',
  // Rule-based Northern VI G2P is bundled (< 50 KB with overrides); no large dict download
  cache: true, // persist model in Cache Storage for offline use
}); // includes a warm-up inference

// Single-shot synthesis
const { audio, sampleRate, durations } = await tts.synthesize(
  'Giá cổ phiếu hôm nay tăng 4,5% đạt 1.250 điểm.',
  { speed: 1.0, pitchShift: 0.0, pause: 1.0 }
);

// Chunked playback for long text (short first chunk for fast first audio)
await tts.speak(longVietnameseArticle, {
  speed: 1.1,
  onSentenceStart: (index, text) => console.log(`Speaking #${index}`),
});

tts.stop();
```

There is no `voice` parameter in V1. It will be added, defaulting to the V1 voice, when more voices ship.

---

## 5. Phased Delivery Roadmap

Each phase lists a **time budget** (wall-clock, running locally on DGX Spark GB10), an **exit** criterion, and a **kill/pivot** criterion. Budgets are caps: hitting one without meeting the exit criterion triggers a go/no-go review, not an automatic extension.

### Phase 0: Kill-or-Continue Spikes (≈ 4–5 days, local DGX Spark GB10)

Phase 0 isolates each risk instead of conflating DSP quality, F0 extraction, data quality, and end-to-end alignment in a single experiment.

| Spike | Deliverable | Budget | Exit | Kill / pivot |
| --- | --- | --- | --- | --- |
| **C: Env & data ceiling** | Verify PyTorch CUDA on GB10 (`aarch64`); inspect `VieNeu-TTS-140h` speaker hour histogram; generate 200 `VieNeu-TTS` (Apache-2.0) sentences locally and score CER/tone accuracy with `PhoWhisper` | Day 0 (2–4 h) | Working GB10 PyTorch env; clear legal (Apache-2.0) path to 15–20 h single Northern female audio with strong reference CER/tones | Teacher quality poor *and* no clean legal single-speaker dataset → stop or re-scope data before any model work |
| **A: Browser speed & ops** | Export adapted `tiny-voca` graph (plus ~1M Vocos-style alternative head) with **random weights**; benchmark page running ORT-web WASM 1-thread on Chrome desktop, Safari iOS, mid-range Android | Day 1 (1 day) | All ops run in WASM; RTF ≤ 0.20 on reference phone; itemized compressed download ≤ 15 MB; safe mobile cold-start RAM | Too slow, OOM on Safari/iOS, or unsupported ops → shrink or redesign graph **before** any training |
| **B0: Oracle DSP copy-synthesis** | Audit `RMVPE` vs. `FCPE` on glottalized *ngã*/*nặng* clips; train **only** the ~25k DSP head from ground-truth mel + F0 on 1–2 h Northern female audio | Day 1 (2–4 h on GB10) | Oracle reconstructed *ngã*/*nặng* minimal pairs are clean and non-buzzy | Oracle *ngã*/*nặng* buzzes → climb fallback ladder (`architecture.md` §4.4) **immediately** before touching MAS or full TTS |
| **B1: End-to-end tone quality** | Parity-tested rule-based Northern VI G2P (Python + TS) + 1-command eval harness; train full 3.2–4.5M model on 5–10 h single female voice (learned alignment, no GAN; `syl_pos` ablation) | Days 2–4 (~2 days) | Tone accuracy and CER near reference recordings; clean *ngã*/*nặng* on listening page | Fails after approved fallbacks, or Vocos head breaks Spike A's speed/size budget → **stop** |

**Gate 0:** C, A, B0, and B1 pass, **and** a blind A/B with 5 native Northern listeners prefers the Spike B1 model over Piper `vi_VN-vais1000-medium` (or rates it on par at less than half the size). Otherwise stop, or re-scope with what was learned.

### Phase 1: V1 Model (≈ 1.5–2 weeks, local GB10)

| Deliverable | Exit | Kill / pivot |
| --- | --- | --- |
| Scale to 15–20 h clean single Northern female voice; fix G2P override and normalization errors surfaced by eval sets; ONNX export + deterministic parity test; select precision (FP16-stored vs. INT8) by measurement | CER, tone accuracy, and RTF targets met in offline harness; ONNX waveform matches PyTorch | No improvement over Spike B1 with 2–3× more data → capacity or architecture is the limit; revisit using Spike A's speed headroom before spending more |

### Phase 2: Browser SDK (≈ 2 weeks)

| Deliverable | Exit |
| --- | --- |
| Web Worker runtime, Cache Storage persistence, AudioWorklet playback queue, short-first-chunk splitter, warm-up, `synthesize` / `speak` / `stop` API, demo page | All §2 metrics met in real browsers (Chrome, Safari, Firefox; desktop + reference phones); works fully offline after first load |

### Gate V1: Ship

Blind A/B against Piper `vi_VN-vais1000-medium` and a small MOS test both meet the §2 targets.

---

## 6. Evaluation (summary)

The harness runs on every checkpoint and is what makes fast iteration possible:

* **Automatic:** CER with diacritics via `vinai/PhoWhisper` (absolute and relative to reference recordings), tone accuracy on **carrier-sentence** minimal pairs, UTMOS strictly as an acoustic buzz/artifact trend proxy (not for tone), and RTF.
* **Fixed sets:** ~60 tone minimal pairs embedded in neutral carrier sentences, ~50 normalization sentences, ~100 general sentences.
* **Listening page:** checkpoints side by side on the same sentences.
* **Humans:** only at gates (blind A/B vs. Piper `vi_VN-vais1000-medium`) and at V1 sign-off (MOS).

Details in `architecture.md` §8.

---

## 7. Risks & Mitigations

| Risk | Impact | Detected by | Mitigation |
| --- | --- | --- | --- |
| **DSP head can't render glottalized *ngã*/*nặng*** | Buzzy or metallic tones; the core claim fails | Spike B0 (Day 1 oracle copy-synthesis) | Fallback ladder: per-band aperiodicity → learned harmonic amplitudes → tiny ~1M neural vocoder head (pre-benchmarked in Spike A) |
| **F0 tracker breaks on creaky *ngã*/*nặng*** | Corrupted pitch targets silently ruin tone training | Spike B0 (Day 1 F0 audit) | Compare `RMVPE` vs. `torchfcpe` on glottal breaks; validate voicing/interpolation handling before training |
| **Too slow or high RAM on Safari/iOS WASM** | Misses RTF/TTFA or crashes mobile tabs | Spike A (Day 1, random weights) | Shrink width/depth before training; verify FP16 load-time memory; short first chunk |
| **Unsupported or slow ONNX ops in WASM** (e.g., `DFT`) | Graph won't run in the browser | Spike A (Day 1) | Replace FFT filtering with frame-wise matrix ops or short FIR convolution |
| **Download budget blown by ORT-web runtime** | Misses the 15 MB target | Spike A (itemized compressed sizes) | Dropping `sea_g2p.bin` keeps default ORT-web + FP16 model around ~9.5–13 MB; custom minimal ORT build only if needed |
| **No clean 15–20 h real single speaker (`VieNeu-TTS-140h` has 193 speakers; `infoRe` license is unknown)** | Blocked on legal training data | Spike C (Day 0, 2–4 h) | Primary path: distill locally on GB10 from Apache-2.0 `VieNeu-TTS` (matching `tiny-voca`'s 18 h synthetic recipe), filtered by `PhoWhisper` CER |
| **ARM64 (`aarch64`) / GB10 (`sm_121`) package breakage** | Wastes days on broken C/Cython wheels | Spike C (Day 0 env check) | Avoid `pyworld` and fragile Cython extensions; use pure-PyTorch F0 + Numba/PyTorch MAS |
| **ASR / UTMOS metrics are misleading** | False pass or fail | Harness design | Embed minimal pairs in carrier sentences; report CER relative to reference audio; never use English UTMOS for tone; confirm at gates with native listeners |
| **G2P/normalization errors or train/inference drift** | Wrong words or tones regardless of model quality | Parity test + eval sets | Bit-for-bit Python vs. TS G2P test over 100k syllables; small JSON override table |

---

## 8. Deferred (post-V1)

Each item ships only after V1, with its own spike:

* Additional voices (`voice_id` embedding, multi-speaker pretraining).
* Southern and Central dialects (deterministic dialect rewrite rules in the rule-based G2P; dialect-matched training tokens).
* English code-switching.
* WebGPU and multi-threaded WASM backends.
* Sub-sentence streaming.
