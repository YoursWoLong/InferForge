from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer


def parse_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def token_digest(token_ids: list[int]) -> str:
    return hashlib.sha256(str(token_ids).encode()).hexdigest()[:16]


def prompts_for(tokenizer, length: int, batch_size: int) -> list[list[int]]:
    base = tokenizer.encode(
        "Inference engines schedule requests, store key value tensors in paged blocks, "
        "and generate tokens with deterministic sampling. Explain how continuous batching "
        "improves utilization while preserving correct causal attention.",
        add_special_tokens=False,
    )
    prompt = [base[i % len(base)] for i in range(length)]
    return [prompt.copy() for _ in range(batch_size)]


def summarize_steps(records: list[dict], output_tokens: int) -> tuple[float | None, float | None]:
    ttft = 0.0
    decode_time = 0.0
    seen_decode = False
    for record in records:
        if record["phase"] == "prefill" and not seen_decode:
            ttft += record["seconds"]
        elif record["phase"] == "decode":
            seen_decode = True
            decode_time += record["seconds"]
    tpot_ms = decode_time * 1000 / max(output_tokens - 1, 1) if seen_decode else None
    return ttft if records else None, tpot_ms


def run_forge(args, cases):
    from forge import LLM, SamplingParams

    max_batch = max(args.batch_sizes)
    max_prompt = max(args.prompt_lengths)
    llm = LLM(
        args.model,
        dtype="float16",
        quantization=args.quantization,
        quant_config=getattr(args, "quant_config", None),
        max_model_len=args.max_model_len,
        max_num_seqs=max_batch,
        max_num_batched_tokens=max(2048, max_prompt * max_batch),
        gpu_memory_utilization=args.gpu_memory_utilization,
        block_size=16,
        enable_prefix_caching=False,
        enable_cuda_graphs=not args.enforce_eager,
        cuda_graph_sizes=",".join(str(x) for x in args.batch_sizes),
        attention_backend="cuda",
    )
    sampling = SamplingParams(
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        max_tokens=args.output_tokens,
        ignore_eos=True,
    )
    warmup_sampling = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    llm.generate(cases[0]["prompts"][:1], warmup_sampling, verbose=False)

    results = []
    for case in cases:
        elapsed_runs = []
        last_outputs = None
        last_steps = None
        for _ in range(args.repeats):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            last_outputs = llm.generate(case["prompts"], sampling, verbose=False)
            torch.cuda.synchronize()
            elapsed_runs.append(time.perf_counter() - start)
            last_steps = list(getattr(llm, "llm_engine", llm).last_step_records)
        output_ids = [item["token_ids"] for item in last_outputs]
        count = min(len(ids) for ids in output_ids)
        ttft, tpot_ms = summarize_steps(last_steps, count)
        elapsed = statistics.median(elapsed_runs)
        results.append(
            {
                **case["metadata"],
                "elapsed_seconds": elapsed,
                "all_elapsed_seconds": elapsed_runs,
                "ttft_seconds": ttft,
                "tpot_ms": tpot_ms,
                "output_tokens_per_second": sum(map(len, output_ids)) / elapsed,
                "per_request_tokens_per_second": count / elapsed,
                "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "output_lengths": [len(ids) for ids in output_ids],
                "output_hashes": [token_digest(ids) for ids in output_ids],
                "output_token_ids": output_ids,
                "step_records": last_steps,
            }
        )
        print(
            f"forge batch={case['metadata']['batch_size']} "
            f"prompt={case['metadata']['prompt_tokens']} "
            f"latency={elapsed:.4f}s total={results[-1]['output_tokens_per_second']:.2f} tok/s",
            flush=True,
        )
    llm.close()
    return results


def run_hf(args, cases):
    from transformers import AutoModelForCausalLM

    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    model.generation_config.eos_token_id = None

    def generate_one(prompt: list[int], limit: int) -> tuple[list[int], float, float]:
        ids = torch.tensor([prompt], device="cuda")
        produced: list[int] = []
        start = time.perf_counter()
        out = model(input_ids=ids, use_cache=True)
        torch.cuda.synchronize()
        ttft = time.perf_counter() - start
        nxt = out.logits[0, -1].argmax().view(1, 1)
        produced.append(int(nxt))
        past = out.past_key_values
        decode_start = time.perf_counter()
        for _ in range(limit - 1):
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[0, -1].argmax().view(1, 1)
            produced.append(int(nxt))
        torch.cuda.synchronize()
        return produced, ttft, (time.perf_counter() - decode_start) * 1000 / max(limit - 1, 1)

    warmup_ids, _, _ = generate_one(cases[0]["prompts"][0], 8)

    results = []
    for case in cases:
        elapsed_runs = []
        last_ids = None
        ttfts = []
        tpots = []
        for _ in range(args.repeats):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            outputs = [generate_one(prompt, args.output_tokens) for prompt in case["prompts"]]
            elapsed_runs.append(time.perf_counter() - start)
            last_ids = [item[0] for item in outputs]
            ttfts = [item[1] for item in outputs]
            tpots = [item[2] for item in outputs]
        elapsed = statistics.median(elapsed_runs)
        count = min(len(ids) for ids in last_ids)
        results.append(
            {
                **case["metadata"],
                "elapsed_seconds": elapsed,
                "all_elapsed_seconds": elapsed_runs,
                "ttft_seconds": statistics.mean(ttfts),
                "tpot_ms": statistics.mean(tpots),
                "output_tokens_per_second": sum(map(len, last_ids)) / elapsed,
                "per_request_tokens_per_second": count / elapsed,
                "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "output_lengths": [len(ids) for ids in last_ids],
                "output_hashes": [token_digest(ids) for ids in last_ids],
                "output_token_ids": last_ids,
            }
        )
        print(
            f"hf batch={case['metadata']['batch_size']} "
            f"prompt={case['metadata']['prompt_tokens']} "
            f"latency={elapsed:.4f}s total={results[-1]['output_tokens_per_second']:.2f} tok/s",
            flush=True,
        )
    return results


def run_vllm(args, cases):
    from vllm import LLM, SamplingParams

    max_batch = max(args.batch_sizes)
    max_prompt = max(args.prompt_lengths)
    llm = LLM(
        model=args.model,
        dtype="float16",
        max_model_len=args.max_model_len,
        max_num_seqs=max_batch,
        max_num_batched_tokens=max(2048, max_prompt * max_batch),
        gpu_memory_utilization=args.gpu_memory_utilization,
        block_size=16,
        enable_prefix_caching=False,
        enforce_eager=args.enforce_eager,
        disable_log_stats=False,
        tensor_parallel_size=1,
    )
    sampling = SamplingParams(
        temperature=0.0,
        top_k=-1,
        top_p=1.0,
        repetition_penalty=1.0,
        max_tokens=args.output_tokens,
        ignore_eos=True,
    )
    warmup_sampling = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    llm.generate([{"prompt_token_ids": cases[0]["prompts"][0]}], warmup_sampling)

    results = []
    for case in cases:
        prompts = [{"prompt_token_ids": ids} for ids in case["prompts"]]
        elapsed_runs = []
        last_outputs = None
        for _ in range(args.repeats):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            last_outputs = llm.generate(prompts, sampling)
            torch.cuda.synchronize()
            elapsed_runs.append(time.perf_counter() - start)
        output_ids = [list(item.outputs[0].token_ids) for item in last_outputs]
        count = min(len(ids) for ids in output_ids)
        ttfts = []
        tpots = []
        for output, ids in zip(last_outputs, output_ids):
            metrics = getattr(output, "metrics", None)
            if metrics is None:
                continue
            first = getattr(metrics, "first_token_ts", 0.0)
            scheduled = getattr(metrics, "scheduled_ts", 0.0)
            last = getattr(metrics, "last_token_ts", 0.0)
            if first and scheduled:
                ttfts.append(first - scheduled)
            if first and last and len(ids) > 1:
                tpots.append((last - first) * 1000 / (len(ids) - 1))
        elapsed = statistics.median(elapsed_runs)
        results.append(
            {
                **case["metadata"],
                "elapsed_seconds": elapsed,
                "all_elapsed_seconds": elapsed_runs,
                "ttft_seconds": statistics.mean(ttfts) if ttfts else None,
                "tpot_ms": statistics.mean(tpots) if tpots else None,
                "output_tokens_per_second": sum(map(len, output_ids)) / elapsed,
                "per_request_tokens_per_second": count / elapsed,
                "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "output_lengths": [len(ids) for ids in output_ids],
                "output_hashes": [token_digest(ids) for ids in output_ids],
                "output_token_ids": output_ids,
            }
        )
        print(
            f"vllm batch={case['metadata']['batch_size']} "
            f"prompt={case['metadata']['prompt_tokens']} "
            f"latency={elapsed:.4f}s total={results[-1]['output_tokens_per_second']:.2f} tok/s",
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("forge", "vllm", "hf"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt-lengths", type=parse_ints, default=parse_ints("128,512"))
    parser.add_argument("--batch-sizes", type=parse_ints, default=parse_ints("1,4"))
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--quantization", choices=("none", "w4a16", "w8a16"), default="none")
    parser.add_argument("--quant-config", default=None, help="逐模块混合精度配置路径")
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()
    args.quantization = None if args.quantization == "none" else args.quantization

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cases = [
        {
            "prompts": prompts_for(tokenizer, prompt, batch),
            "metadata": {
                "prompt_tokens": prompt,
                "batch_size": batch,
                "input_hash": token_digest(prompts_for(tokenizer, prompt, batch)[0]),
            },
        }
        for prompt in args.prompt_lengths
        for batch in args.batch_sizes
    ]
    metadata = {
        "engine": args.engine,
        "model": str(Path(args.model).resolve()),
        "model_files": sorted(p.name for p in Path(args.model).glob("*.safetensors")),
        "dtype": "float16",
        "kv_dtype": "float16",
        "sampling": "greedy",
        "ignore_eos": True,
        "prefix_caching": False,
        "block_size": 16,
        "output_tokens": args.output_tokens,
        "repeats": args.repeats,
        "enforce_eager": args.enforce_eager,
        "quantization": args.quantization,
        "gpu": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    if args.engine == "forge":
        results = run_forge(args, cases)
    elif args.engine == "hf":
        results = run_hf(args, cases)
    else:
        results = run_vllm(args, cases)
    output = {"metadata": metadata, "results": results}
    Path(args.output).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
