"""逐 token 对比 forge 与 HF 的贪心解码结果。

用法：
    python benchmarks/check_real_parity.py <模型目录或 HF 仓库 id> [max_new_tokens]

这是发现 RoPE 频率读错那次 bug 的脚本：单测用 tiny 模型覆盖不到真实
模型的 rope_theta，只有拿真实权重跑一次逐 token 对比才暴露得出来。
"""
import gc
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FORGE_PARITY_MODEL")
if not MODEL:
    raise SystemExit("用法: python benchmarks/check_real_parity.py <模型目录或 HF 仓库 id>")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 24

tokenizer = AutoTokenizer.from_pretrained(MODEL)
prompt = tokenizer.encode("用一句话解释什么是分页注意力。", add_special_tokens=False)

hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16)
hf = hf.cuda().eval()

hf_ids = []
with torch.inference_mode():
    out = hf(input_ids=torch.tensor([prompt], device="cuda"), use_cache=True)
    top1 = int(out.logits[0, -1].argmax())
    nxt = out.logits[0, -1].argmax().view(1, 1)
    hf_ids.append(int(nxt))
    cache = out.past_key_values
    for _ in range(N - 1):
        out = hf(input_ids=nxt, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = out.logits[0, -1].argmax().view(1, 1)
        hf_ids.append(int(nxt))

del hf, out, cache
gc.collect()
torch.cuda.empty_cache()

from forge import LLM, SamplingParams

llm = LLM(MODEL, dtype="float16", gpu_memory_utilization=0.70, enable_prefix_caching=False)
forge_ids = llm.generate(
    [prompt], SamplingParams(temperature=0.0, max_tokens=N, ignore_eos=True), verbose=False
)[0]["token_ids"]

agree = 0
for a, b in zip(forge_ids, hf_ids):
    if a != b:
        break
    agree += 1

print("PROMPT", prompt)
print("FORGE", forge_ids)
print("HF   ", hf_ids)
print("AGREE", agree, "of", len(hf_ids))
print("HF top1 id", top1)
print("DECODED", tokenizer.decode(forge_ids))
