from __future__ import annotations

import argparse
from pathlib import Path

import torch

from forge import LLM
from forge.quantization.checkpoint import (
    describe_manifest,
    export_quant_checkpoint,
    iter_quant_layers,
    load_quant_state,
)


def module_bytes(model) -> int:
    total = 0
    for param in model.parameters():
        total += param.numel() * param.element_size()
    for _, module in iter_quant_layers(model):
        total += module.qweight.numel() * module.qweight.element_size()
        total += module.weight_scale.numel() * module.weight_scale.element_size()
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 InferForge 量化 checkpoint")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--quant-config",
        default="w4a16",
        help="量化方法名（w4a16/w8a16/w8a8/fp16）或 JSON/YAML 配置文件路径",
    )
    parser.add_argument("--output", required=True, help="导出目录")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--check", action="store_true", help="导出后重新读回并校验逐元素一致")
    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        quant_config=args.quant_config,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_cuda_graphs=args.cuda_graphs,
    )
    spec = llm.runner.quant_config
    if spec is None:
        raise SystemExit("没有启用量化，拒绝导出空 checkpoint")

    output = Path(args.output)
    export_quant_checkpoint(
        llm.runner.model,
        output,
        spec,
        metadata={
            "source_model": str(Path(args.model).resolve())
            if Path(args.model).exists()
            else args.model,
            "device": llm.runner.profile.name,
            "dtype": llm.config.dtype,
        },
    )

    weight_bytes = module_bytes(llm.runner.model)
    print(f"[export] {output}")
    print(f"[export] {describe_manifest(output)}")
    print(f"[export] 权重约 {weight_bytes / 1024**3:.2f} GiB（{len(list(iter_quant_layers(llm.runner.model)))} 个量化层）")

    if args.check:
        before = {
            name: (module.qweight.clone(), module.weight_scale.clone())
            for name, module in iter_quant_layers(llm.runner.model)
        }
        for _, module in iter_quant_layers(llm.runner.model):
            module.qweight.zero_()
            module.weight_scale.zero_()
        load_quant_state(llm.runner.model, output)
        for name, module in iter_quant_layers(llm.runner.model):
            qweight, scales = before[name]
            if not torch.equal(module.qweight, qweight):
                raise SystemExit(f"[check] {name} qweight 读回不一致")
            if not torch.equal(module.weight_scale, scales):
                raise SystemExit(f"[check] {name} weight_scale 读回不一致")
        print(f"[check] {len(before)} 个量化层读回一致")

    llm.close()


if __name__ == "__main__":
    main()
