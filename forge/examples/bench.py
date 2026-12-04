
from __future__ import annotations

import argparse
import time
from random import randint, seed

from forge import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--num-seqs", type=int, default=32)
    parser.add_argument("--max-input-len", type=int, default=256)
    parser.add_argument("--max-output-len", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quantization", default=None, choices=["w4a16", "w8a16", "w8a8"])
    parser.add_argument("--quant-config", default=None, help="逐模块混合精度配置路径")
    parser.add_argument("--quant-checkpoint", default=None, help="预量化 checkpoint 目录")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument(
        "--attention-backend", default="auto", choices=["auto", "cuda", "torch", "flash"]
    )
    parser.add_argument(
        "--cuda-graphs",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    seed(args.seed)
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
        [randint(0, 10000) for _ in range(randint(32, args.max_input_len))]
        for _ in range(args.num_seqs)
    ]
    sps = [
        SamplingParams(
            temperature=0.6,
            ignore_eos=True,
            max_tokens=randint(16, args.max_output_len),
        )
        for _ in range(args.num_seqs)
    ]

    llm.generate([[1, 2, 3, 4]], SamplingParams(max_tokens=8, ignore_eos=True), verbose=False)

    t0 = time.perf_counter()
    outs = llm.generate(prompts, sps, verbose=False)
    dt = time.perf_counter() - t0

    total_out = sum(len(o["token_ids"]) for o in outs)
    total_in = sum(len(p) for p in prompts)
    print("=" * 60)
    print(f"seqs          : {args.num_seqs}")
    print(f"input tokens  : {total_in}")
    print(f"output tokens : {total_out}")
    print(f"wall time     : {dt:.3f} s")
    print(f"throughput    : {total_out / dt:.2f} tok/s   (output only)")
    print(f"incl. prefill : {(total_in + total_out) / dt:.2f} tok/s")
    print("=" * 60)
    llm.close()


if __name__ == "__main__":
    main()
