#!/usr/bin/env python3
"""v0.2 3-Voice Echo-Free Training:
Trains TinyVoca-Vi v0.2 (3 Northern female voices: Mai Anh, Quỳnh Anh, Trúc Ly +
voicing-gated pitch-locked HN-Vocos) on ~12.5h CTC-aligned audio, evaluates all 3 voices
with PhoWhisper-medium, and exports compact FP16-stored ONNX (zero DFT ops)."""

import argparse
import gzip
import json
import math
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import brotli
import jiwer
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
from onnx import TensorProto, helper, numpy_helper
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refs/tiny-voca/src"))

from tiny_voca.losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss, masked_mean
from tiny_voca.train import crops, masked_std
from tiny_voca_vi.g2p import phonemize, stress_features
from tiny_voca_vi.model import TinyVocaVi, TinyVocaViExportable, ViModelConfig

VOICE_SPECS = [
    (0, "Mai Anh", "/home/dat/data/code/viii/data/spike_b1_mai_anh_5h/train_aligned.pt"),
    (1, "Quỳnh Anh", "/home/dat/data/code/viii/data/v02_quynh_anh_5h/train_aligned.pt"),
    (2, "Trúc Ly", "/home/dat/data/code/viii/data/v02_truc_ly_5h/train_aligned.pt"),
]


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


def convert_v02_fp16_storage(src_path: Path, dst_path: Path, min_elems: int = 1024):
    """Store large FP32 initializers AND large Constant tensor nodes (like fixed STFT
    analysis/synth kernels) in FP16 with Cast(FP16->FP32). Keeps duration head & envelopes FP32."""
    model = onnx.load(str(src_path))
    graph = model.graph
    keep_fp32 = ("env_prefix", "env_steady", "ramp", "duration")
    new_inits, cast_nodes = [], []
    for init in graph.initializer:
        if (
            init.data_type == TensorProto.FLOAT
            and int(np.prod(init.dims)) >= min_elems
            and not any(s in init.name for s in keep_fp32)
        ):
            arr = numpy_helper.to_array(init).astype(np.float16)
            fp16_name = init.name + "_fp16"
            new_inits.append(numpy_helper.from_array(arr, name=fp16_name))
            cast_nodes.append(helper.make_node("Cast", inputs=[fp16_name], outputs=[init.name], to=TensorProto.FLOAT))
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    # Also convert large FP32 Constant nodes (e.g., registered buffers like analysis_kernel/synth_kernel)
    new_nodes = list(cast_nodes)
    for node in graph.node:
        if node.op_type == "Constant" and not any(s in node.name for s in keep_fp32):
            converted = False
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT and int(np.prod(attr.t.dims)) >= min_elems:
                    arr = numpy_helper.to_array(attr.t).astype(np.float16)
                    out_name = node.output[0]
                    fp16_name = out_name + "_fp16"
                    graph.initializer.append(numpy_helper.from_array(arr, name=fp16_name))
                    new_nodes.append(helper.make_node("Cast", inputs=[fp16_name], outputs=[out_name], to=TensorProto.FLOAT))
                    converted = True
                    break
            if converted:
                continue
        new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.save(model, str(dst_path))


def measure_sizes(path: Path) -> dict:
    raw = path.read_bytes()
    return {
        "raw_mb": round(len(raw) / 1e6, 2),
        "gzip_mb": round(len(gzip.compress(raw, compresslevel=9)) / 1e6, 2),
        "brotli_mb": round(len(brotli.compress(raw, quality=9)) / 1e6, 2),
    }


def collate_batch(items: list[dict], hop: int, device: str) -> dict[str, torch.Tensor]:
    B = len(items)
    max_t = max(len(x["phoneme_ids"]) for x in items)
    max_f = max(x["frames"] for x in items)
    pids = torch.zeros((B, max_t), dtype=torch.long)
    tids = torch.zeros((B, max_t), dtype=torch.long)
    spos = torch.full((B, max_t), 3, dtype=torch.long)
    durs = torch.zeros((B, max_t), dtype=torch.long)
    vids = torch.zeros(B, dtype=torch.long)
    tok_lens = torch.zeros(B, dtype=torch.long)
    frm_lens = torch.zeros(B, dtype=torch.long)
    mels = torch.zeros((B, max_f, 80), dtype=torch.float32)
    prosody = torch.zeros((B, max_f, 3), dtype=torch.float32)
    wave = torch.zeros((B, max_f * hop), dtype=torch.float32)

    for i, x in enumerate(items):
        T, Fn = len(x["phoneme_ids"]), x["frames"]
        pids[i, :T] = x["phoneme_ids"].long()
        tids[i, :T] = x["tone_ids"].long()
        spos[i, :T] = x["syl_pos"].long()
        durs[i, :T] = x["durations"].long()
        vids[i] = x["voice_id"]
        tok_lens[i] = T
        frm_lens[i] = Fn
        mels[i, :Fn] = x["mel_fp16"].float()
        prosody[i, :Fn] = x["prosody"].float()
        wave[i, : Fn * hop] = torch.from_numpy(x["wave_int16"].astype(np.float32) / 32767.0)

    return {
        "phoneme_ids": pids.to(device), "tone_ids": tids.to(device), "syl_pos": spos.to(device),
        "durations": durs.to(device), "voice_ids": vids.to(device),
        "token_lengths": tok_lens.to(device), "frame_lengths": frm_lens.to(device),
        "mel": mels.to(device), "prosody": prosody.to(device), "wave": wave.to(device),
    }


class MultiVoiceBucketBatcher:
    """Balanced multi-voice length-bucketed batcher."""

    def __init__(self, items: list[dict], max_frames: int = 4800, max_batch: int = 16, seed: int = 42):
        self.items = items
        self.max_frames = max_frames
        self.max_batch = max_batch
        self.rng = random.Random(seed)
        self._batches = []

    def _rebuild(self):
        # Slight length jitter mixes all 3 voices evenly inside every bucket
        idx = sorted(range(len(self.items)), key=lambda i: self.items[i]["frames"] + self.rng.randint(-45, 45))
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
        self.mel_head = nn.Linear(c.channels, c.n_mels)
        self.spectral = SpectralLoss(c.sample_rate)

    def objective(self, batch: dict[str, torch.Tensor], teacher_prob: float):
        m, c = self.model, self.model.config
        vids = batch["voice_ids"]
        hidden, tok_mask = m.encode(batch["phoneme_ids"], batch["tone_ids"], batch["syl_pos"], batch["token_lengths"], vids)
        dur_out = m.duration(hidden, tok_mask).float()

        present = batch["durations"] > 0
        dur_loss = masked_mean((dur_out[..., 0] - torch.log1p(batch["durations"].float())).square(), tok_mask & present)
        pausable = tok_mask & (batch["tone_ids"] == 0)
        pause_loss = masked_mean(F.binary_cross_entropy_with_logits(dur_out[..., 1], present.float(), reduction="none"), pausable)

        frames, frm_mask, lengths = m.expand(hidden, batch["durations"], tok_mask, vids)
        prosody_hidden, pred_pros = m.predict_prosody(frames, frm_mask)
        pred_pros = pred_pros.float()
        tgt_pros = batch["prosody"]

        voiced = tgt_pros[..., 1]
        pitch_loss = masked_mean((pred_pros[..., 0] - tgt_pros[..., 0]).abs(), frm_mask * (voiced + 0.1 * (1.0 - voiced)))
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

        # Oscillator follows recorded F0 & voicing during training (exact alignment with target wave)
        f0_tgt = m.frequency(tgt_pros[..., 0])
        phase = 2.0 * math.pi * torch.rand(len(lengths), device=lengths.device)
        wave_pred = m.vocoder(acoustic, lengths, frm_mask, f0=f0_tgt, voicing_prob=voiced, phase=phase)
        stft_loss, mel_loss = self.spectral(wave_pred, batch["wave"], lengths * c.hop)

        recon = 2.0 * stft_loss + 10.0 * mel_loss
        loss = (
            1.0 * dur_loss + 1.0 * pause_loss + 3.0 * pitch_loss + 2.5 * pitch_spread
            + 1.0 * voicing_loss + 1.0 * energy_loss + 2.0 * mel_head_loss + recon
        )
        return loss, recon, wave_pred, {
            "dur": float(dur_loss.detach()), "pitch": float(pitch_loss.detach()),
            "spread": float(pitch_spread.detach()), "stft": float(stft_loss.detach()),
            "mel": float(mel_loss.detach()),
        }


def teacher_schedule(step: int, hold: int, ramp: int) -> float:
    return 1.0 if step < hold else max(0.0, 1.0 - (step - hold) / max(ramp, 1))


def lr_schedule(step: int, base_lr: float, warmup: int, total_steps: int) -> float:
    if step <= warmup:
        return base_lr * step / max(warmup, 1)
    p = (step - warmup) / max(total_steps - warmup, 1)
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p)))


def export_and_bench_onnx(model: TinyVocaVi, out_dir: Path, min_pause: bool = False) -> dict:
    cpu_m = TinyVocaVi(model.config).eval()
    cpu_m.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    exp = TinyVocaViExportable(cpu_m, min_pause=min_pause).eval()

    utt = phonemize("Tổng Bí thư, Chủ tịch nước Tô Lâm khẳng định Việt Nam ủng hộ và tin tưởng Campuchia sẽ tổ chức thành công Hội nghị cấp cao Pháp ngữ lần thứ hai mươi.")
    inp = (
        torch.tensor([utt.phoneme_ids], dtype=torch.long),
        torch.tensor([utt.tone_ids], dtype=torch.long),
        torch.tensor([utt.syl_pos], dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([stress_features(utt)], dtype=torch.float32),
    )
    in_names = ["phoneme_ids", "tone_ids", "syl_pos", "voice_id", "speed", "pitch_shift", "pause", "stress"]
    out_names = ["audio", "durations"]
    dyn = {"phoneme_ids": {1: "tokens"}, "tone_ids": {1: "tokens"}, "syl_pos": {1: "tokens"}, "stress": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}

    fp32_p = out_dir / "tiny_voca_vi_v02_fp32.onnx"
    fp16_p = out_dir / "tiny_voca_vi_v02_fp16.onnx"
    with torch.no_grad():
        torch.onnx.export(exp, inp, str(fp32_p), input_names=in_names, output_names=out_names, dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
    convert_v02_fp16_storage(fp32_p, fp16_p)
    sizes = measure_sizes(fp16_p)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(fp16_p), sess_options=opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    graph_inputs = {i.name for i in sess.get_inputs()}  # voice_id is pruned when n_voices == 1
    feed = {k: v.numpy() for k, v in zip(in_names, inp) if k in graph_inputs}

    with torch.no_grad():
        pt_a, pt_d = exp(*inp)
    o_a, o_d = sess.run(None, feed)
    o_a2, _ = sess.run(None, feed)
    for _ in range(3):
        sess.run(None, feed)
    ts = []
    for _ in range(10):
        t = time.perf_counter()
        oa, _ = sess.run(None, feed)
        ts.append(time.perf_counter() - t)
    audio_sec = oa.shape[1] / 24000.0
    med_ms = float(np.median(ts) * 1000.0)
    ops = sorted({n.op_type for n in onnx.load(str(fp16_p)).graph.node})

    return {
        "sizes": sizes,
        "load_ms": round(load_ms, 1),
        "audio_sec": round(audio_sec, 2),
        "median_ms_1t": round(med_ms, 1),
        "rtf_1t": round((med_ms / 1000.0) / audio_sec, 4),
        "dur_exact": bool(np.array_equal(pt_d.numpy(), o_d)),
        "det_diff": float(np.max(np.abs(o_a - o_a2))),
        "has_dft": "DFT" in ops,
    }


def evaluate_all_voices(model: TinyVocaVi, eval_report_path: Path, out_dir: Path, device: str):
    model.eval()
    eval_items = json.loads(eval_report_path.read_text(encoding="utf-8"))["items"]
    proc = AutoProcessor.from_pretrained("vinai/PhoWhisper-medium")
    asr = AutoModelForSpeechSeq2Seq.from_pretrained("vinai/PhoWhisper-medium", dtype=torch.float16).to(device).eval()

    per_voice_summary = {}
    all_rows_by_id = {x["id"]: {"id": x["id"], "category": x["category"], "text": x["text"], "target_word": x["target_word"], "target_tone": x["target_tone"]} for x in eval_items}

    for vid, vname in enumerate(model.config.voices):
        vdir = out_dir / f"eval_wav_v{vid}"
        vdir.mkdir(parents=True, exist_ok=True)
        gen_cers, pair_ok = [], []
        per_tone = {t: [] for t in ("ngang", "huyền", "sắc", "hỏi", "ngã", "nặng")}

        for item in eval_items:
            utt = phonemize(item["text"])
            pids = torch.tensor([utt.phoneme_ids], dtype=torch.long, device=device)
            tids = torch.tensor([utt.tone_ids], dtype=torch.long, device=device)
            spos = torch.tensor([utt.syl_pos], dtype=torch.long, device=device)
            lens = torch.tensor([len(utt.phoneme_ids)], dtype=torch.long, device=device)
            vtensor = torch.tensor([vid], dtype=torch.long, device=device)
            wave, _, fl = model.synthesize(pids, tids, spos, lens, voice_ids=vtensor)
            w = wave[0, : int(fl[0].item()) * 256].cpu().numpy()
            peak = float(np.max(np.abs(w))) if w.size else 0.0
            if peak > 0.98:
                w = w * (0.98 / peak)
            sf.write(vdir / f"{item['id']}.wav", w, 24000)

            w16 = resample_poly(w, 2, 3).astype(np.float32)
            inp = proc(w16, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                ids = asr.generate(inp.input_features.to(device=device, dtype=torch.float16), language="vi", task="transcribe", max_new_tokens=128)
            hyp = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            cer = float(jiwer.cer(norm_cer(item["text"]), norm_cer(hyp)))
            all_rows_by_id[item["id"]][f"v{vid}_asr"] = hyp
            all_rows_by_id[item["id"]][f"v{vid}_cer"] = round(cer, 4)

            if item["category"] == "general":
                gen_cers.append(cer)
            else:
                hw = norm_cer(hyp).split()
                lw = hw[-1] if hw else ""
                ok = (extract_tone(lw) == item["target_tone"]) if lw else False
                pair_ok.append(ok)
                per_tone[item["target_tone"]].append(ok)
                all_rows_by_id[item["id"]][f"v{vid}_ok"] = ok

        per_voice_summary[vname] = {
            "voice_id": vid,
            "general_cer": round(float(np.mean(gen_cers)), 4),
            "pair_tone_acc": round(float(np.mean(pair_ok)), 4),
            "per_tone": {t: round(float(np.mean(v)), 4) for t, v in per_tone.items()},
        }
        print(f"  [Eval v{vid} {vname:10s}] general_cer={per_voice_summary[vname]['general_cer']*100:.2f}% | pair_tone_acc={per_voice_summary[vname]['pair_tone_acc']*100:.1f}%")

    del asr
    torch.cuda.empty_cache()

    onnx_info = export_and_bench_onnx(model, out_dir)
    summary = {
        "params": sum(p.numel() for p in model.parameters()),
        "voices": list(model.config.voices),
        "vocoder_type": model.config.vocoder_type,
        "per_voice": per_voice_summary,
        "onnx_fp16": onnx_info,
    }
    (out_dir / "eval_report.json").write_text(json.dumps({"summary": summary, "items": list(all_rows_by_id.values())}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3-voice listening page (also includes v0.1 Mai Anh for direct echo comparison!)
    rows = []
    for item in eval_items:
        cid = item["id"]
        r = all_rows_by_id[cid]
        rows.append(
            f"<tr><td>{cid}</td><td>{item['text']}</td>"
            f"<td><audio controls preload='none' src='../spike_b1_sylpos_on/eval_wav_24k/{cid}.wav'></audio></td>"
            f"<td>CER {r['v0_cer']:.3f}<br><audio controls preload='none' src='eval_wav_v0/{cid}.wav'></audio></td>"
            f"<td>CER {r['v1_cer']:.3f}<br><audio controls preload='none' src='eval_wav_v1/{cid}.wav'></audio></td>"
            f"<td>CER {r['v2_cer']:.3f}<br><audio controls preload='none' src='eval_wav_v2/{cid}.wav'></audio></td></tr>"
        )
    html = (
        "<!doctype html><meta charset='utf-8'><title>TinyVoca-Vi v0.2: 3-Voice Echo-Free HN-Vocos</title>"
        "<style>body{font-family:system-ui;margin:20px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ddd;padding:6px;text-align:left;font-size:13px}tr:nth-child(even){background:#f9f9f9}"
        "audio{width:185px}</style>"
        "<h1>TinyVoca-Vi v0.2: 3 Northern Female Voices + Voicing-Gated HN-Vocos</h1>"
        f"<pre>{json.dumps(summary, ensure_ascii=False, indent=2)}</pre>"
        "<table><thead><tr><th>ID</th><th>Text</th><th>v0.1 Mai Anh (Vocos echo)</th>"
        "<th>v0.2 Mai Anh (HN-Vocos)</th><th>v0.2 Quỳnh Anh (HN-Vocos)</th><th>v0.2 Trúc Ly (HN-Vocos)</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/home/dat/data/code/viii/artifacts/v02_3voice_hnvocos"))
    parser.add_argument("--eval-report", type=Path, default=Path("/home/dat/data/code/viii/artifacts/spike_c_mai_anh/report.json"))
    parser.add_argument("--steps", type=int, default=26000)
    parser.add_argument("--gan-start", type=int, default=12000)
    parser.add_argument("--gan-ramp", type=int, default=2500)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--smoke-onnx", action="store_true", help="Only export & benchmark untrained v0.2 ONNX")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ViModelConfig(
        n_voices=3,
        voices=("Mai Anh", "Quỳnh Anh", "Trúc Ly"),
        vocoder_type="hn_vocos",
        vocos_dim=192,
        vocos_hidden=384,
        vocos_layers=4,
        vocos_fft=1024,
    )

    if args.smoke_onnx:
        m = TinyVocaVi(cfg).eval()
        with torch.no_grad():
            m.duration.out.bias[0] = 1.9
            m.duration.out.bias[1] = 0.5
        print(f"v0.2 params: {sum(p.numel() for p in m.parameters()):,}")
        info = export_and_bench_onnx(m, args.out_dir)
        print("v0.2 ONNX smoke bench:", json.dumps(info, indent=2))
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261129)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_items = []
    for vid, vname, path_str in VOICE_SPECS:
        ds = torch.load(path_str, weights_only=False)
        hrs = sum(x["duration_sec"] for x in ds) / 3600.0
        for x in ds:
            x["voice_id"] = vid
            train_items.append(x)
        print(f"Loaded v{vid} ({vname}): {len(ds)} clips ({hrs:.2f}h)")
    print(f"Total 3-voice training set: {len(train_items)} clips ({sum(x['duration_sec'] for x in train_items)/3600:.2f}h)")

    system = TrainingWrapper(cfg).to(device)
    critics = Discriminators(periods=(2, 3, 5, 7, 11), resolutions=((1024, 256),)).to(device)
    print(f"TinyVocaVi v0.2 ready: {sum(p.numel() for p in system.model.parameters()):,} inference params")

    opt = torch.optim.AdamW(system.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    critic_opt = torch.optim.AdamW(critics.parameters(), lr=3e-4, betas=(0.8, 0.99), weight_decay=0.0)
    batcher = MultiVoiceBucketBatcher(train_items, max_frames=4800, max_batch=16, seed=20261129)

    t0 = time.perf_counter()
    scale_val = 1.0
    system.train()
    for step in range(1, args.steps + 1):
        lr_now = lr_schedule(step, args.lr, warmup=1000, total_steps=args.steps)
        for g in opt.param_groups:
            g["lr"] = lr_now
        t_prob = teacher_schedule(step, hold=3500, ramp=6000)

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
                (loss + scale_val * gan).backward()
            finally:
                critics.requires_grad_(True)
        else:
            loss.backward()

        nn.utils.clip_grad_norm_(system.parameters(), 10.0)
        opt.step()

        if step % 1000 == 0 or step == 1:
            el = time.perf_counter() - t0
            print(
                f"  step {step:5d}/{args.steps} | mel={m['mel']:.3f} stft={m['stft']:.3f} dur={m['dur']:.3f} "
                f"pitch={m['pitch']:.3f} spread={m['spread']:.3f} d={d_val:.3f} tp={t_prob:.2f} | "
                f"{step/max(el,1e-6):.1f} it/s ({el/60:.1f}m)",
                flush=True,
            )

        if step % 6000 == 0 or step == args.steps:
            torch.save(
                {"config": cfg.to_dict(), "model": system.model.state_dict(), "step": step},
                args.out_dir / f"ckpt_{step:06d}.pt",
            )

    print(f"\nTraining finished in {(time.perf_counter() - t0)/60:.1f} min. Evaluating all 3 voices + exporting ONNX...")
    summary = evaluate_all_voices(system.model, args.eval_report, args.out_dir, device)
    print("\n=== v0.2 3-VOICE SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
