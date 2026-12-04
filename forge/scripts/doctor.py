from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _jetpack() -> str | None:
    release = Path("/etc/nv_tegra_release")
    if not release.exists():
        return None
    try:
        return release.read_text(encoding="utf-8").strip().splitlines()[0]
    except OSError:
        return None


def collect() -> dict:
    info = {
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "jetpack": _jetpack(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        info["torch"] = None
        info["cuda_available"] = False
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:
        info["transformers"] = None

    if info.get("cuda_available"):
        from forge.platforms import detect_device_profile

        profile = detect_device_profile(0)
        info["device"] = profile.to_dict()
        info["device"]["description"] = profile.describe()
        info["device"]["recommend_runtime"] = profile.recommend_runtime()

    try:
        from forge import _C  # noqa: F401

        info["cuda_extension"] = True
        info["cuda_extension_ops"] = [
            name
            for name in ("w8a16_gemm", "w8a8_gemm", "w4a16_gemm", "paged_attention")
            if hasattr(_C, name)
        ]
    except Exception as exc:  # noqa: BLE001
        info["cuda_extension"] = False
        info["cuda_extension_error"] = f"{type(exc).__name__}: {exc}"
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="InferForge 环境体检")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = parser.parse_args()

    info = collect()
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    print("InferForge 环境体检")
    print(f"  python        : {info['python']} ({info['machine']})")
    print(f"  torch         : {info.get('torch')} (cuda {info.get('torch_cuda')})")
    print(f"  transformers  : {info.get('transformers')}")
    print(f"  git           : {info['git_commit']}")
    if info["jetpack"]:
        print(f"  jetpack       : {info['jetpack']}")
    device = info.get("device")
    if device:
        print(f"  device        : {device['description']}")
        print(f"  bf16/fp8      : {device['supports_bf16']} / {device['supports_fp8']}")
        print(f"  recommend     : {device['recommend_runtime']}")
    else:
        print("  device        : 无可用 CUDA 设备")
    if info["cuda_extension"]:
        print(f"  cuda ext      : OK {info['cuda_extension_ops']}")
    else:
        print(f"  cuda ext      : 未加载（{info.get('cuda_extension_error')}）")
        print("                  此时算子走 PyTorch 兜底，不能用于性能实验")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
