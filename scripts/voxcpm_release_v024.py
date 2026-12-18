#!/usr/bin/env python3
"""v0.2.4 release build: export ckpt_final (v0.2.4 fine-tune) to ONNX with minimum pauses (as v0.2.1/v0.2.2), then run THE ONNX
FILE on the 120 test sentences for both voices, score it with PhoWhisper-medium, write sample wavs."""
import json, sys, shutil
from pathlib import Path
import numpy as np, onnxruntime as ort, soundfile as sf, torch, jiwer
from scipy.signal import resample_poly
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "refs/tiny-voca/src")]
from tiny_voca_vi.model import TinyVocaVi, ViModelConfig
from tiny_voca_vi.g2p import phonemize, stress_features
import voxcpm_train_2voice as T

out = ROOT / "artifacts/voxcpm_2voice_v024/release"; out.mkdir(parents=True, exist_ok=True)
ck = torch.load(ROOT / "artifacts/voxcpm_2voice_v024/ckpt_final.pt", weights_only=False)
m = TinyVocaVi(ViModelConfig.from_dict(ck["config"])); m.load_state_dict(ck["model"]); m.eval()
info = T.export_and_bench_onnx(m, out, min_pause=True)
print("export:", json.dumps(info))
onnx_path = out / "tiny-voca-vi-v0.2.4-hnvocos-fp16.onnx"
shutil.move(out / "tiny_voca_vi_2voice_fp16.onnx", onnx_path); (out / "tiny_voca_vi_2voice_fp32.onnx").unlink()
opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
print("inputs:", [i.name for i in sess.get_inputs()])

items = json.loads((ROOT / "artifacts/spike_c_mai_anh/report.json").read_text(encoding="utf-8"))["items"]
proc = AutoProcessor.from_pretrained("vinai/PhoWhisper-medium")
asr = AutoModelForSpeechSeq2Seq.from_pretrained("vinai/PhoWhisper-medium", dtype=torch.float16).cuda().eval()
def synth(text, vid):
    u = phonemize(text)
    feed = {"phoneme_ids": np.array([u.phoneme_ids], np.int64), "tone_ids": np.array([u.tone_ids], np.int64),
            "syl_pos": np.array([u.syl_pos], np.int64), "voice_id": np.array([vid], np.int64),
            "speed": np.array([1.0], np.float32), "pitch_shift": np.array([0.0], np.float32),
            "pause": np.array([1.0], np.float32), "stress": np.array([stress_features(u)], np.float32)}
    return sess.run(None, {k: v for k, v in feed.items() if k in {i.name for i in sess.get_inputs()}})[0][0]
res = {}
for vid, name in enumerate(("male-1", "female-2")):
    gen, ok, tone = [], [], {t: [] for t in ("ngang", "huyền", "sắc", "hỏi", "ngã", "nặng")}
    for it in items:
        w = synth(it["text"], vid)
        pk = np.abs(w).max(); w = w * (0.98 / pk) if pk > 0.98 else w
        w16 = resample_poly(w, 2, 3).astype(np.float32)
        x = proc(w16, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            ids = asr.generate(x.input_features.cuda().half(), language="vi", task="transcribe", max_new_tokens=128)
        hyp = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        if it["category"] == "general":
            gen.append(float(jiwer.cer(T.norm_cer(it["text"]), T.norm_cer(hyp))))
        else:
            hw = T.norm_cer(hyp).split(); good = bool(hw) and T.extract_tone(hw[-1]) == it["target_tone"]
            ok.append(good); tone[it["target_tone"]].append(good)
    res[name] = {"general_cer": round(float(np.mean(gen)), 4), "pair_tone_acc": round(float(np.mean(ok)), 4),
                 "per_tone": {k: round(float(np.mean(v)), 4) for k, v in tone.items()}}
    print(name, json.dumps(res[name], ensure_ascii=False))
SAMPLES = {"ho_hoan_kiem": "Mỗi ngày em đều dậy sớm chạy bộ quanh hồ Hoàn Kiếm khoảng ba mươi phút.",
           "ha_noi": "Hôm nay thời tiết Hà Nội mát mẻ, nắng nhẹ và không có mưa.",
           "sau_thanh": "Tiếng Việt có sáu thanh điệu rất rõ ràng, đặc biệt là thanh ngã và thanh nặng.",
           "so_nha": "Số nhà của tôi là ba trăm linh năm, ngõ bảy mươi hai."}
(out / "samples").mkdir(exist_ok=True)
for vid, name in enumerate(("male_1", "female_2")):
    for k, t in SAMPLES.items():
        w = synth(t, vid); pk = np.abs(w).max()
        sf.write(out / "samples" / f"v0.2.4_{name}_{k}.wav", w * (0.98 / pk) if pk > 0.98 else w, 24000)
(out / "eval_report.json").write_text(json.dumps({"onnx": info, "per_voice": res}, ensure_ascii=False, indent=2), encoding="utf-8")
print("RELEASE BUILD DONE")
