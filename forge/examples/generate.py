
from __future__ import annotations

import argparse
import time

from forge import LLM, SamplingParams


def _image_request(llm, images: list[str], question: str) -> dict:
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": question}]
    text = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    placeholder = llm.tokenizer.convert_ids_to_tokens(llm.config.hf_config.image_token_id)
    if placeholder not in text:
        block = "<|vision_start|>" + placeholder + "<|vision_end|>"
        text = block * len(images) + text
    return {"prompt": text, "multi_modal_data": {"image": list(images)}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stop", action="append", default=[])
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    parser.add_argument(
        "--dtype",
        default="auto",
        help="auto 会在 sm_80+ 用 bf16，Pascal/Turing 退回 fp16",
    )
    parser.add_argument(
        "--attention-backend",
        default="auto",
        choices=["auto", "cuda", "torch", "flash"],
    )
    parser.add_argument(
        "--cuda-graphs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="decode 阶段按 batch size 捕获 CUDA Graph",
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--quantization",
        default=None,
        choices=["w4a16", "w8a16", "w8a8", "fp16"],
        help="权重量化：w4a16 = 权重 int4 分组量化，激活仍 bf16/fp16",
    )
    parser.add_argument(
        "--quant-config",
        default=None,
        help="逐模块混合精度配置：JSON/YAML 路径或内联 JSON 字符串",
    )
    parser.add_argument(
        "--quant-checkpoint",
        default=None,
        help="预量化 checkpoint 目录（跳过在线量化）",
    )
    parser.add_argument("--prompt", default=None, help="自定义提问，配合 --image 使用")
    parser.add_argument(
        "--image",
        action="append",
        default=None,
        help="图片路径，可重复传入；仅 Qwen2-VL / Qwen2.5-VL 支持",
    )
    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        attention_backend=args.attention_backend,
        enable_cuda_graphs=args.cuda_graphs,
        quantization=args.quantization,
        quant_config=args.quant_config,
        quant_checkpoint=args.quant_checkpoint,
        enable_prefix_caching=args.enable_prefix_caching,
    )

    prompts = [
        "你好，请用一句话介绍你自己。",
        "用 Python 写一个快速排序，只要函数本身。",
    ]
    chat_prompts = [
        llm.tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for p in prompts
    ]

    sp = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        stop=args.stop,
    )
    t0 = time.time()
    if args.image:
        outs = llm.generate(
            [_image_request(llm, args.image, args.prompt or "描述这张图")], sp
        )
        prompts = [args.prompt or "描述这张图"]
    else:
        outs = llm.generate(chat_prompts, sp)
    dt = time.time() - t0

    for i, (p, o) in enumerate(zip(prompts, outs)):
        print("=" * 60)
        print(f"[{i}] user: {p}")
        print(f"[{i}] assistant: {o['text']}")
        print(f"[{i}] tokens: {len(o['token_ids'])} finish={o.get('finish_reason')}")
    print("=" * 60)
    print(f"done in {dt:.2f}s")
    llm.close()


if __name__ == "__main__":
    main()
