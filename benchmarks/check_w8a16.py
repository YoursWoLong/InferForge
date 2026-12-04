"""对照 FP16 检查 w8a16 / w8a8 的吞吐与输出一致性。

用法：
    python benchmarks/check_w8a16.py <模型目录或 HF 仓库 id>
"""
import gc
import os
import statistics
import sys
import time

import torch
from transformers import AutoTokenizer

from forge import LLM, SamplingParams

MODEL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FORGE_BENCH_MODEL")
if not MODEL:
    raise SystemExit("用法: python benchmarks/check_w8a16.py <模型目录或 HF 仓库 id>")
tokenizer = AutoTokenizer.from_pretrained(MODEL)

base = tokenizer.encode(
    "Inference engines schedule requests, store key value tensors in paged blocks, "
    "and generate tokens with deterministic sampling.",
    add_special_tokens=False,
)
prompt = [base[i % len(base)] for i in range(128)]
sampling = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)


def run(quantization):
    llm = LLM(
        MODEL,
        dtype="float16",
        quantization=quantization,
        gpu_memory_utilization=0.70,
        enable_prefix_caching=False,
    )
    llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True), verbose=False)
    timings = []
    ids = None
    for _ in range(3):
        start = time.perf_counter()
        ids = llm.generate([prompt], sampling, verbose=False)[0]["token_ids"]
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
    elapsed = statistics.median(timings)
    llm.close()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return ids, elapsed


fp16_ids, fp16_time = run(None)
print(f"FP16   {64 / fp16_time:6.2f} tok/s  ({fp16_time:.3f}s)")

for method in ("w8a16", "w8a8"):
    q_ids, q_time = run(method)
    print(
        f"{method.upper():5s} {64 / q_time:6.2f} tok/s  ({q_time:.3f}s)  "
        f"speedup {fp16_time / q_time:.2f}x"
    )
    agree = 0
    for a, b in zip(fp16_ids, q_ids):
        if a != b:
            break
        agree += 1
    print(f"AGREE {agree}/{len(fp16_ids)} tokens")
    print("FP16 ", fp16_ids[:16])
    print(method.upper(), q_ids[:16])
