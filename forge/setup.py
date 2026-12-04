import os
import sys
from pathlib import Path

from setuptools import setup

HERE = Path(__file__).parent

SOURCES = [
    "csrc/bindings.cpp",
    "csrc/rms_norm.cu",
    "csrc/silu_and_mul.cu",
    "csrc/rotary_embedding.cu",
    "csrc/reshape_and_cache.cu",
    "csrc/paged_attention.cu",
    "csrc/w8a16_gemm.cu",
    "csrc/w4a16_gemm.cu",
]

# 目标机架构：4090 是 8.9，Jetson Orin 是 8.7。留空时按当前显卡推断；
# 无 GPU 时提示后按 8.0 编译，所以交叉编译 Jetson 必须显式给 8.7。
DEFAULT_ARCH_WITHOUT_GPU = "8.0"


def resolve_arch_list() -> str:
    explicit = os.environ.get("FORGE_CUDA_ARCHS") or os.environ.get("TORCH_CUDA_ARCH_LIST")
    if explicit:
        return explicit
    import torch

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        return f"{major}.{minor}"
    print(
        f"[forge] 检测不到 CUDA 设备，按 {DEFAULT_ARCH_WITHOUT_GPU} 编译；"
        "交叉编译 Jetson 时请显式设置 FORGE_CUDA_ARCHS=8.7",
        file=sys.stderr,
    )
    return DEFAULT_ARCH_WITHOUT_GPU


def build_ext_modules():
    """拿到 CUDA 工具链才编扩展，否则退化为纯 Python 安装。

    forge 每层算子都有 PyTorch 实现兜底，所以没编到 _C 也能跑通（只是慢）。
    这样只装了 PyTorch、没有 CUDA Toolkit 的学习者也能 `pip install` 后直接 import。
    """
    require_cuda = os.environ.get("FORGE_REQUIRE_CUDA") == "1"
    if os.environ.get("FORGE_NO_CUDA") == "1":
        if require_cuda:
            raise RuntimeError("FORGE_NO_CUDA 与 FORGE_REQUIRE_CUDA 冲突")
        print("[forge] FORGE_NO_CUDA=1，跳过 CUDA 扩展编译", file=sys.stderr)
        return []
    if not os.environ.get("CUDA_HOME"):
        message = (
            "[forge] 未检测到 CUDA_HOME，跳过 CUDA 扩展编译。\n"
            "        forge 会运行在 PyTorch 实现上（结果正确，但 decode 明显更慢）。\n"
            "        要启用自研 kernel：设置 CUDA_HOME 指向 CUDA Toolkit 后重新安装。"
        )
        if require_cuda:
            raise RuntimeError(message)
        print(message, file=sys.stderr)
        return []

    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    os.environ["TORCH_CUDA_ARCH_LIST"] = resolve_arch_list()

    nvcc_flags = [
        "-O3",
        "--fmad=true",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
    ]
    if sys.platform == "win32":
        # /utf-8：源码里有中文注释与报错文案，不加会按本地代码页解析成 C2001
        cxx_flags = ["/O2", "/std:c++20", "/utf-8"]
        nvcc_flags[1:1] = ["-std=c++20", "-Xcompiler", "/std:c++20"]
        nvcc_flags += ["-Xcompiler", "/utf-8"]
    else:
        cxx_flags = ["-O3", "-std=c++17"]
        nvcc_flags.insert(1, "-std=c++17")

    return [
        CUDAExtension(
            name="forge._C",
            sources=SOURCES,
            include_dirs=[str(HERE / "csrc")],
            extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        )
    ], {"build_ext": BuildExtension}


ext_modules, cmdclass = (None, {})
built = build_ext_modules()
if isinstance(built, tuple):
    ext_modules, cmdclass = built

setup(ext_modules=ext_modules, cmdclass=cmdclass)
