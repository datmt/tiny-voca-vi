#!/usr/bin/env python3
"""Spike B1: Train end-to-end TinyVoca-Vi (RoPE FastSpeech2 + frame-level F0 + Vocos-1M head)
on 5h CTC-aligned Mai Anh dataset, evaluate on 68 held-out minimal-pair & general clips
with PhoWhisper, export ONNX (FP32 + FP16-stored), and build a listening page."""

import argparse
import json
import math
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refs/tiny-voca/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tiny_voca.losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss, masked_mean
from tiny_voca.train import crops, masked_std
from tiny_voca_vi.g2p import phonemize
from tiny_voca_vi.model import TinyVocaVi, TinyVocaViExportable, ViModelConfig
from spike_a_export_bench import bench_ort, convert_weights_to_fp16_storage, measure_sizes


def extract_tone(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word.lower())
    if "\u0300" in nfd: return "huyền"
    if "\u0301" in nfd: return "sắc"
    if "\u0309" in nfd: return "hỏi"
    if "\u0303" in nfd: return "ngã"
    if "\u0323" in nfd: return "nặng"
    return "ngang"


def norm_cer(text: str) -> str:
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def collate_batch(items: list[dict], hop: int, device: str) -> dict[str, torch.Tensor]:
    B = len(items)
    max_t = max(len(x["phoneme_ids"]) for x in items)
    max_f = max(x["frames"] for x in items)
    pids = torch.zeros((B, max_t), dtype=torch.long)
    tids = torch.zeros((B, max_t), dtype=torch.long)
    spos = torch.full((B, max_t), 3, dtype=torch.long)
    durs = torch.zeros((B, max_t), dtype=torch.long)
    tok_lens = torch.zeros(B, dtype=torch.long)
    frm_lens = torch.zeros(B, dtype=torch.long)
    mels = torch.zeros((B, max_f, 80), dtype=torch.float32)
    prosody = torch.zeros((B, max_f, 3), dtype=torch.float32)
    wave = torch.zeros((B, max_f * hop), dtype=torch.float32)

    for i, x in enumerate(items):
        T = len(x["phoneme_ids"])
        F_n = x["frames"]
        pids[i, :T] = x["phoneme_ids"].long()
        tids[i, :T] = x["tone_ids"].long()
        spos[i, :T] = x["syl_pos"].long()
        durs[i, :T] = x["durations"].long()
        tok_lens[i] = T
        frm_lens[i] = F_n
        mels[i, :F_n] = x["mel_fp16"].float()
        prosody[i, :F_n] = x["prosody"].float()
        wave[i, : F_n * hop] = torch.from_numpy(x["wave_int16"].astype(np.float32) / 32767.0)

    return {
        "phoneme_ids": pids.to(device),
        "tone_ids": tids.to(device),
        "syl_pos": spos.to(device),
        "durations": durs.to(device),
        "token_lengths": tok_lens.to(device),
        "frame_lengths": frm_lens.to(device),
        "mel": mels.to(device),
        "prosody": prosody.to(device),
        "wave": wave.to(device),
    }


class BucketBatcher:
    """Length-bucketed sampler so padded frame waste stays minimal."""

    def __init__(self, items: list[dict], max_frames: int = 4800, max_batch: int = 16, seed: int = 42):
        self.items = items
        self.order = sorted(range(len(items)), key=lambda i: items[i]["frames"])
        self.max_frames = max_frames
        self.max_batch = max_batch
        self.rng = random.Random(seed)
        self._batches = []

    def _rebuild(self):
        # Jitter lengths slightly so bucket boundaries vary each epoch
        idx = sorted(range(len(self.items)), key=lambda i: self.items[i]["frames"] + self.rng.randint(-40, 40))
        batches, cur, cur_max = [], [], 0
        for i in idx:
            f = self.items[i]["frames"]
            nxt_max = max(cur_max, f)
            if cur and (len(cur) >= self.max_batch or nxt_max * (len(cur) + 1) > self.max_frames):
                batches.append(cur)
                cur, cur_max = [i], f
            else:
                cur.append(i)
                cur_max = nxt_max
        if cur:
            batches.append(cur)
        self.rng.shuffle(batches)
        self._batches = batches

    def next_batch(self) -> list[dict]:
        if not self._batches:
            self._rebuild()
        return [self.items[i] for i in self._batches.pop()]


class TrainingWrapper(nn.Module):
    def __init__(self, c: ViModelConfig):
        super().__init__()
        self.model = TinyVocaVi(c)
        self.mel_head = nn.Linear(c.channels, c.n_mels)  # training-only auxiliary
        self.spectral = SpectralLoss(c.sample_rate)

    def objective(self, batch: dict[str, torch.Tensor], teacher_prob: float):
        m, c = self.model, self.model.config
        hidden, tok_mask = m.encode(batch["phoneme_ids"], batch["tone_ids"], batch["syl_pos"], batch["token_lengths"])
        dur_out = m.duration(hidden, tok_mask).float()

        present = batch["durations"] > 0
        dur_loss = masked_mean((dur_out[..., 0] - torch.log1p(batch["durations"].float())).square(), tok_mask & present)
        pausable = tok_mask & (batch["tone_ids"] == 0)
        pause_loss = masked_mean(F.binary_cross_entropy_with_logits(dur_out[..., 1], present.float(), reduction="none"), pausable)

        frames, frm_mask, lengths = m.expand(hidden, batch["durations"], tok_mask)
        prosody_hidden, pred_pros = m.predict_prosody(frames, frm_mask)
        pred_pros = pred_pros.float()
        tgt_pros = batch["prosody"]

        voiced = tgt_pros[..., 1]
        # Weight voiced pitch 1.0, unvoiced interpolated pitch 0.1 (smooth curve)
        pitch_loss = masked_mean((pred_pros[..., 0] - tgt_pros[..., 0]).abs(), frm_mask * (voiced + 0.1 * (1.0 - voiced)))
        # Utterance-level pitch spread loss prevents flat Vietnamese tone contours
        sung = frm_mask * voiced
        enough = (sung.sum(1) >= 10).float()
        pitch_spread = masked_mean((masked_std(pred_pros[..., 0], sung) - masked_std(tgt_pros[..., 0], sung)).abs(), enough)
        voicing_loss = masked_mean(F.binary_cross_entropy_with_logits(pred_pros[..., 1], voiced, reduction="none"), frm_mask)
        energy_loss = masked_mean((pred_pros[..., 2] - tgt_pros[..., 2]).abs(), frm_mask)

        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_prob
        cond = torch.where(teacher[:, None, None], tgt_pros, m.hard_prosody(pred_pros.detach()))
        acoustic = m.decode(prosody_hidden, cond.to(prosody_hidden.dtype), frm_mask)

        mel_tgt_norm = (batch["mel"] - c.mel_mean) / c.mel_scale
        mel_head_loss = masked_mean((self.mel_head(acoustic).float() - mel_tgt_norm).abs().mean(-1), frm_mask)

        wave_pred = m.vocoder(acoustic, lengths, frm_mask)
        stft_loss, mel_loss = self.spectral(wave_pred, batch["wave"], lengths * c.hop)

        recon = 2.0 * stft_loss + 10.0 * mel_loss
        loss = (
            1.0 * dur_loss
            + 1.0 * pause_loss
            + 3.0 * pitch_loss
            + 2.5 * pitch_spread
            + 1.0 * voicing_loss
            + 1.0 * energy_loss
            + 2.0 * mel_head_loss
            + recon
        )
        metrics = {
            "dur": float(dur_loss.detach()),
            "pause": float(pause_loss.detach()),
            "pitch": float(pitch_loss.detach()),
            "spread": float(pitch_spread.detach()),
            "mel_h": float(mel_head_loss.detach()),
            "stft": float(stft_loss.detach()),
            "mel": float(mel_loss.detach()),
            "total": float(loss.detach()),
        }
        return loss, recon, wave_pred, metrics


def teacher_schedule(step: int, hold: int, ramp: int, final: float = 0.0) -> float:
    if step < hold:
        return 1.0
    return max(final, 1.0 - (1.0 - final) * (step - hold) / max(ramp, 1))


def lr_schedule(step: int, base_lr: float, warmup: int, total_steps: int) -> float:
    if step <= warmup:
        return base_lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total_steps - warmup, 1)
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def evaluate_and_export(model: TinyVocaVi, eval_report_path: Path, out_dir: Path, device: str, asr_model: str):
    model.eval()
    eval_items = json.loads(eval_report_path.read_text(encoding="utf-8"))["items"]
    wav_dir = out_dir / "eval_wav_24k"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Synthesize all 68 eval sentences completely free-running from text!
    for item in eval_items:
        utt = phonemize(item["text"])
        pids = torch.tensor([utt.phoneme_ids], dtype=torch.long, device=device)
        tids = torch.tensor([utt.tone_ids], dtype=torch.long, device=device)
        spos = torch.tensor([utt.syl_pos], dtype=torch.long, device=device)
        lens = torch.tensor([len(utt.phoneme_ids)], dtype=torch.long, device=device)
        wave, _, frame_lens = model.synthesize(pids, tids, spos, lens)
        w = wave[0, : int(frame_lens[0].item()) * model.config.hop].cpu().numpy()
        peak = float(np.max(np.abs(w))) if w.size else 0.0
        if peak > 0.99:
            w = w * (0.99 / peak)
        sf.write(wav_dir / f"{item['id']}.wav", w, model.config.sample_rate)

    # Score with PhoWhisper-medium
    processor = AutoProcessor.from_pretrained(asr_model)
    asr = AutoModelForSpeechSeq2Seq.from_pretrained(asr_model, dtype=torch.float16).to(device).eval()

    scored = []
    for item in eval_items:
        w24, _ = sf.read(wav_dir / f"{item['id']}.wav", dtype="float32")
        w16 = resample_poly(w24, 2, 3).astype(np.float32)
        inp = processor(w16, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            pred_ids = asr.generate(inp.input_features.to(device=device, dtype=torch.float16), language="vi", task="transcribe", max_new_tokens=128)
        hyp = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
        cer = float(jiwer.cer(norm_cer(item["text"]), norm_cer(hyp)))
        rec = {
            "id": item["id"], "category": item["category"], "text": item["text"],
            "target_word": item["target_word"], "target_tone": item["target_tone"],
            "ref_cer": item["cer"], "ref_tone_match": item.get("tone_match"),
            "synth_asr": hyp, "synth_cer": round(cer, 4),
        }
        if item["target_word"] is not None:
            hw = norm_cer(hyp).split()
            lw = hw[-1] if hw else ""
            rec["synth_target_word"] = lw
            rec["synth_target_tone"] = extract_tone(lw) if lw else None
            rec["synth_tone_match"] = rec["synth_target_tone"] == item["target_tone"]
            rec["synth_word_match"] = lw == norm_cer(item["target_word"])
        scored.append(rec)

    del asr
    torch.cuda.empty_cache()

    gen = [x for x in scored if x["category"] == "general"]
    pairs = [x for x in scored if x["category"] in ("tone_minimal_pair", "stop_coda_pair")]
    tone_names = ["ngang", "huyền", "sắc", "hỏi", "ngã", "nặng"]
    per_tone = {}
    for t in tone_names:
        sub = [x for x in pairs if x["target_tone"] == t]
        per_tone[t] = {
            "n": len(sub),
            "ref_tone_acc": round(sum(bool(x["ref_tone_match"]) for x in sub) / len(sub), 4),
            "synth_tone_acc": round(sum(bool(x["synth_tone_match"]) for x in sub) / len(sub), 4),
        }

    # Export ONNX (FP32 + FP16-stored) and verify parity + native 1T RTF
    cpu_model = TinyVocaVi(model.config).eval()
    cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    exportable = TinyVocaViExportable(cpu_model).eval()
    sample_utt = phonemize("Giá cổ phiếu hôm nay tăng 4,5% đạt 1.250 điểm.")
    sample_in = (
        torch.tensor([sample_utt.phoneme_ids], dtype=torch.long),
        torch.tensor([sample_utt.tone_ids], dtype=torch.long),
        torch.tensor([sample_utt.syl_pos], dtype=torch.long),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([1.0], dtype=torch.float32),
    )
    fp32_onnx = out_dir / "tiny_voca_vi_fp32.onnx"
    fp16_onnx = out_dir / "tiny_voca_vi_fp16store.onnx"
    with torch.no_grad():
        torch.onnx.export(
            exportable, sample_in, str(fp32_onnx),
            input_names=["phoneme_ids", "tone_ids", "syl_pos", "speed", "pitch_shift", "pause"],
            output_names=["audio", "durations"],
            dynamic_axes={"phoneme_ids": {1: "tokens"}, "tone_ids": {1: "tokens"}, "syl_pos": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    convert_weights_to_fp16_storage(fp32_onnx, fp16_onnx)
    fp16_sizes = measure_sizes(fp16_onnx)
    fp16_bench = bench_ort(fp16_onnx, exportable, sample_in, runs=10)

    summary = {
        "use_syl_pos": model.config.use_syl_pos,
        "params": sum(p.numel() for p in model.parameters()),
        "ref_general_cer": round(float(np.mean([x["ref_cer"] for x in gen])), 4),
        "synth_general_cer": round(float(np.mean([x["synth_cer"] for x in gen])), 4),
        "delta_general_cer": round(float(np.mean([x["synth_cer"] for x in gen]) - np.mean([x["ref_cer"] for x in gen])), 4),
        "ref_pair_tone_acc": round(sum(bool(x["ref_tone_match"]) for x in pairs) / len(pairs), 4),
        "synth_pair_tone_acc": round(sum(bool(x["synth_tone_match"]) for x in pairs) / len(pairs), 4),
        "per_tone": per_tone,
        "onnx_fp16_sizes": fp16_sizes,
        "onnx_fp16_1t_bench": {k: v for k, v in fp16_bench.items() if k != "ops"},
    }
    (out_dir / "eval_report.json").write_text(json.dumps({"summary": summary, "items": scored}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Side-by-side listening page
    rows = []
    for x in scored:
        tc = ""
        if x["target_word"]:
            ref_s = "OK" if x["ref_tone_match"] else "ERR"
            syn_s = "OK" if x["synth_tone_match"] else f"ERR({x['synth_target_tone']})"
            tc = f"ref:{ref_s} / synth:{syn_s}"
        rows.append(
            f"<tr><td>{x['id']}</td><td>{x['text']}</td><td>{x['synth_asr']}</td>"
            f"<td>{x['synth_cer']:.3f}</td><td>{tc}</td>"
            f"<td><audio controls preload='none' src='../spike_c_mai_anh/wav_24k/{x['id']}.wav'></audio></td>"
            f"<td><audio controls preload='none' src='eval_wav_24k/{x['id']}.wav'></audio></td></tr>"
        )
    html = (
        f"<!doctype html><meta charset='utf-8'><title>Spike B1: TinyVoca-Vi End-to-End (syl_pos={model.config.use_syl_pos})</title>"
        "<style>body{font-family:system-ui;margin:20px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ddd;padding:6px;text-align:left;font-size:13px}tr:nth-child(even){background:#f9f9f9}</style>"
        f"<h1>Spike B1: End-to-End TinyVoca-Vi vs. Teacher Mai Anh (syl_pos={model.config.use_syl_pos})</h1>"
        f"<pre>{json.dumps(summary, ensure_ascii=False, indent=2)}</pre>"
        "<table><thead><tr><th>ID</th><th>Input Text</th><th>Synth PhoWhisper</th><th>CER</th><th>Tone</th><th>Teacher Mai Anh</th><th>TinyVoca-Vi (E2E)</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/home/dat/data/code/viii/data/spike_b1_mai_anh_5h"))
    parser.add_argument("--eval-report", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_c_mai_anh/report.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_b1_sylpos_on"))
    parser.add_argument("--no-syl-pos", action="store_true", help="Ablate syl_pos embedding")
    parser.add_argument("--vocos-fft", type=int, default=1024, choices=(512, 1024), help="Vocos iSTFT FFT size (512=21.3ms, 1024=42.7ms)")
    parser.add_argument("--steps", type=int, default=14000)
    parser.add_argument("--gan-start", type=int, default=8000)
    parser.add_argument("--gan-ramp", type=int, default=2000)
    parser.add_argument("--teacher-hold", type=int, default=2500)
    parser.add_argument("--teacher-ramp", type=int, default=4500)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--max-frames", type=int, default=4800)
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261129)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_items = torch.load(args.data_dir / "train_aligned.pt", weights_only=False)
    val_items = torch.load(args.data_dir / "val_aligned.pt", weights_only=False)
    print(f"Loaded aligned dataset: train={len(train_items)} clips, val={len(val_items)} clips")

    cfg = ViModelConfig(use_syl_pos=not args.no_syl_pos, vocos_fft=args.vocos_fft)
    system = TrainingWrapper(cfg).to(device)
    critics = Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)).to(device)

    n_params = sum(p.numel() for p in system.model.parameters())
    print(f"TinyVocaVi ready (use_syl_pos={cfg.use_syl_pos}): {n_params:,} inference params")

    opt = torch.optim.AdamW(system.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=3e-4, betas=(0.8, 0.99), weight_decay=0.0)
    batcher = BucketBatcher(train_items, max_frames=args.max_frames, max_batch=args.max_batch, seed=20261129)

    t0 = time.perf_counter()
    scale_val = 1.0
    system.train()
    for step in range(1, args.steps + 1):
        lr_now = lr_schedule(step, args.lr, warmup=800, total_steps=args.steps)
        for g in opt.param_groups:
            g["lr"] = lr_now
        t_prob = teacher_schedule(step, args.teacher_hold, args.teacher_ramp, final=0.0)

        batch = collate_batch(batcher.next_batch(), cfg.hop, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, recon, wave_pred, m = system.objective(batch, t_prob)

        d_val = 0.0
        if step >= args.gan_start:
            fake, real, index = crops(wave_pred, batch["wave"], batch["frame_lengths"] * cfg.hop, 8192, 1)
            critic_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_loss = discriminator_loss(critics(real), critics(fake.detach()))
            d_loss.backward()
            nn.utils.clip_grad_norm_(critics.parameters(), 10.0)
            critic_opt.step()
            d_val = float(d_loss.item())

            critics.requires_grad_(False)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        real_f = critics(real)
                    adv, fm = generator_gan_loss(real_f, critics(fake))
                    gan = adv + 30.0 * fm
                gstep = step - args.gan_start + 1
                if gstep == 1 or gstep % 20 == 0:
                    rg = torch.autograd.grad(recon, wave_pred, retain_graph=True)[0].gather(1, index)
                    gg = torch.autograd.grad(gan, wave_pred, retain_graph=True)[0].gather(1, index)
                    ramp = min(1.0, gstep / max(args.gan_ramp, 1))
                    scale_val = float((0.7 * ramp * rg.norm() / gg.norm().clamp_min(1e-12)).clamp(max=2000.0).item())
                total_loss = loss + scale_val * gan
                total_loss.backward()
            finally:
                critics.requires_grad_(True)
        else:
            loss.backward()

        nn.utils.clip_grad_norm_(system.parameters(), 10.0)
        opt.step()

        if step % 500 == 0 or step == 1:
            el = time.perf_counter() - t0
            print(
                f"  step {step:5d}/{args.steps} | mel={m['mel']:.3f} stft={m['stft']:.3f} dur={m['dur']:.3f} "
                f"pitch={m['pitch']:.3f} spread={m['spread']:.3f} d={d_val:.3f} tp={t_prob:.2f} | "
                f"{step/max(el,1e-6):.1f} it/s ({el/60:.1f}m)",
                flush=True,
            )

        if step % 4000 == 0 or step == args.steps:
            torch.save(
                {"config": cfg.to_dict(), "model": system.model.state_dict(), "step": step},
                args.out_dir / f"ckpt_{step:06d}.pt",
            )

    train_min = (time.perf_counter() - t0) / 60.0
    print(f"\nTraining finished in {train_min:.1f} min. Running end-to-end PhoWhisper evaluation + ONNX export...")
    summary = evaluate_and_export(system.model, args.eval_report, args.out_dir, device, args.asr_model)
    print("\n=== SPIKE B1 END-TO-END SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
