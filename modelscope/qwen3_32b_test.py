#!/usr/bin/env python3
# Star Dream: Qwen3-32B BF16 on ModelScope AMD GPU (192G) - deploy + translation test
import time, json, os
import torch
from modelscope import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = "/mnt/workspace/qwen3_32b_result.txt"
lines = []
def log(s=""):
    print(s, flush=True)
    lines.append(str(s))

log("=== GPU check ===")
log(f"torch {torch.__version__} hip={getattr(torch.version,'hip',None)} cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    log(f"GPU {p.name} VRAM {p.total_memory/1024**3:.1f} GiB")

log("=== Download Qwen/Qwen3-32B (about 64GB, first time ~12 min) ===")
t0 = time.time()
path = snapshot_download("Qwen/Qwen3-32B", cache_dir="/mnt/workspace/models")
log(f"model path: {path}  download {time.time()-t0:.0f}s")

log("=== Load BF16 ===")
t0 = time.time()
tok = AutoTokenizer.from_pretrained(path)
try:
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()
log(f"loaded in {time.time()-t0:.0f}s, VRAM used {torch.cuda.memory_allocated()/1024**3:.1f} GiB")

def ask(prompt, max_new=256):
    msgs = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    t = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    dt = time.time() - t
    gen = out[0][inputs["input_ids"].shape[1]:]
    ans = tok.decode(gen, skip_special_tokens=True).strip()
    return ans, len(gen), dt

TESTS = [
    ("英文->中文", "将以下英文翻译为简体中文，只输出译文：The old lighthouse keeper watched the storm roll in over the harbor, wondering if the fishing boats would make it back before dark."),
    ("日文->中文", "将以下日文翻译为简体中文，只输出译文：彼女は駅前の小さな喫茶店で、十年ぶりに再会した友人と静かにコーヒーを飲んでいた。"),
    ("韩文->中文", "将以下韩文翻译为简体中文，只输出译文：그는 매일 아침 강변을 따라 달리며 하루를 시작하는 습관이 있다."),
    ("俄文->中文", "将以下俄文翻译为简体中文，只输出译文：Старый город спал под первым снегом, и только фонари горели вдоль пустой набережной."),
    ("中文->英文", "将以下中文翻译为英文，只输出译文：他把最后一块干粮掰成两半，一半递给身边的老人，一半留给自己。"),
    ("对话测试", "用三句话介绍你自己，并说说你能帮一个做英语学习软件的人做什么。"),
]

log("=== Tests ===")
for name, prompt in TESTS:
    ans, n, dt = ask(prompt)
    log(f"\n[{name}] {n} tokens / {dt:.1f}s = {n/max(dt,0.01):.1f} tok/s")
    log(ans)

log("\n=== DONE ===")
os.makedirs("/mnt/workspace", exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"saved to {OUT}")
