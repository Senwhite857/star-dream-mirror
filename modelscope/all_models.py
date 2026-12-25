#!/usr/bin/env python3
# Star Dream: best free ASR + subtitle translation models on ModelScope AMD GPU
# Downloads all weights to /mnt/workspace/models (persistent), tests each, one failure won't stop others.
import time, os, gc, sys, subprocess, urllib.request, traceback

OUT = "/mnt/workspace/all_models_result.txt"
lines = []
def log(s=""):
    print(s, flush=True); lines.append(str(s))
def save():
    os.makedirs("/mnt/workspace", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f: f.write("\n".join(lines))

import torch
log(f"torch {torch.__version__} hip={getattr(torch.version,'hip',None)} gpu={torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    log(f"GPU {p.name} VRAM {p.total_memory/1024**3:.1f} GiB")

from modelscope import snapshot_download
def dl(ids):
    last = None
    for i in ids:
        try:
            t = time.time(); path = snapshot_download(i, cache_dir="/mnt/workspace/models")
            log(f"[download OK] {i} -> {path} ({time.time()-t:.0f}s)"); return path
        except Exception as e:
            last = e; log(f"[download FAIL] {i}: {e}")
    raise last

# ---- test audios ----
AUDIOS = {}
samples = {
    "zh": "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/BAC009S0764W0121.wav",
    "en": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav",
    "ja": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_ja.wav",
    "ko": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_ko.wav",
}
os.makedirs("/mnt/workspace/test_audio", exist_ok=True)
for lang, url in samples.items():
    dst = f"/mnt/workspace/test_audio/{lang}.wav"
    try:
        if not os.path.exists(dst): urllib.request.urlretrieve(url, dst)
        if os.path.getsize(dst) > 10000: AUDIOS[lang] = dst; log(f"[audio] {lang} {os.path.getsize(dst)} bytes")
    except Exception as e:
        log(f"[audio skip] {lang}: {e}")

def free():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

# ---- 1) Qwen3-ASR-1.7B (best zh/ja/ko/en accuracy) ----
try:
    log("\n===== Qwen3-ASR-1.7B =====")
    path = dl(["Qwen/Qwen3-ASR-1.7B"])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "qwen-asr"], check=False)
    from qwen_asr import Qwen3ASRModel
    m = Qwen3ASRModel.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0",
                                      max_inference_batch_size=8, max_new_tokens=256)
    for lang, wav in AUDIOS.items():
        t = time.time(); r = m.transcribe(audio=wav, language=None)[0]
        log(f"[Qwen3-ASR {lang}] {time.time()-t:.1f}s lang={r.language} text={r.text}")
    del m; free()
except Exception:
    log("[Qwen3-ASR FAILED]\n" + traceback.format_exc()[-1500:]); free()
save()

# ---- 2) Whisper large-v3-turbo (99 languages, best Japanese) ----
try:
    log("\n===== Whisper-large-v3-turbo =====")
    path = dl(["openai/whisper-large-v3-turbo", "AI-ModelScope/whisper-large-v3-turbo"])
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=path, device="cuda",
                   torch_dtype=torch.float16)
    for lang, wav in AUDIOS.items():
        t = time.time(); r = asr(wav)
        log(f"[Whisper {lang}] {time.time()-t:.1f}s text={r['text']}")
    del asr; free()
except Exception:
    log("[Whisper FAILED]\n" + traceback.format_exc()[-1500:]); free()
save()

# ---- 3) SenseVoiceSmall (fastest, our current baseline) ----
try:
    log("\n===== SenseVoiceSmall =====")
    path = dl(["iic/SenseVoiceSmall"])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "funasr"], check=False)
    from funasr import AutoModel
    m = AutoModel(model=path, trust_remote_code=True, device="cuda:0", disable_update=True)
    for lang, wav in AUDIOS.items():
        t = time.time()
        r = m.generate(input=wav, cache={}, language=lang if lang in ("zh","en","ja","ko") else "auto",
                       use_itn=True, batch_size_s=60)
        log(f"[SenseVoice {lang}] {time.time()-t:.1f}s text={r[0]['text']}")
    del m; free()
except Exception:
    log("[SenseVoice FAILED]\n" + traceback.format_exc()[-1500:]); free()
save()

# ---- 4) HY-MT1.5-7B + 1.8B translation (subtitle) ----
TESTS = [
    "The old lighthouse keeper watched the storm roll in over the harbor, wondering if the fishing boats would make it back before dark.",
    "彼女は駅前の小さな喫茶店で、十年ぶりに再会した友人と静かにコーヒーを飲んでいた。",
    "그는 매일 아침 강변을 따라 달리며 하루를 시작하는 습관이 있다.",
    "Старый город спал под первым снегом, и только фонари горели вдоль пустой набережной.",
]
from transformers import AutoModelForCausalLM, AutoTokenizer
for name, ids in [("HY-MT1.5-7B", ["Tencent-Hunyuan/HY-MT1.5-7B", "tencent/HY-MT1.5-7B"]),
                  ("HY-MT1.5-1.8B", ["Tencent-Hunyuan/HY-MT1.5-1.8B", "tencent/HY-MT1.5-1.8B"])]:
    try:
        log(f"\n===== {name} translation =====")
        path = dl(ids)
        tok = AutoTokenizer.from_pretrained(path)
        try:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda")
        model.eval()
        for src in TESTS:
            prompt = f"将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n{src}"
            msgs = [{"role": "user", "content": prompt}]
            try:
                ids_in = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, return_tensors="pt")
            except Exception:
                ids_in = tok(prompt, return_tensors="pt")["input_ids"]
            if hasattr(ids_in, "input_ids"): ids_in = ids_in.input_ids
            ids_in = ids_in.to("cuda")
            t = time.time()
            with torch.no_grad():
                out = model.generate(ids_in, max_new_tokens=256, do_sample=False)
            dt = time.time() - t
            ans = tok.decode(out[0][ids_in.shape[1]:], skip_special_tokens=True).strip()
            log(f"[{name} {dt:.1f}s] {src[:30]}... => {ans}")
        del model, tok; free()
    except Exception:
        log(f"[{name} FAILED]\n" + traceback.format_exc()[-1500:]); free()
    save()

log("\n=== DONE_ALL ===")
save()
print(f"saved to {OUT}")
