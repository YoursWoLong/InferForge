# InferForge

单卡 LLM 推理框架。目标不是复刻 vLLM，而是把真正吃性能的那几件事用小代码写清楚，并且每一步都能对拍验证。

> **这是初版**，后续会继续优化（kernel、量化、平台默认参数与文档都会迭代）。

同一套源码支持两类设备：数据中心卡（RTX 4090 / sm_89）与边缘 SoC（Jetson Orin Nano 8GB / sm_87），差异收敛到「编译架构 + 运行参数 + 量化 checkpoint」三处。

## 特性一览

| 模块 | 能力 |
|------|------|
| 调度 | 统一 token budget，prefill/decode 混排 |
| KV | 自研 PagedAttention decode、分页 block、Prefix Cache + LRU、持久化 workspace |
| 批处理 | Continuous Batching、Chunked Prefill、`BatchBuffers` 复用 |
| CUDA Graph | 按 decode batch size 捕获，命中重放 |
| 模型 | Qwen3、Qwen3-MoE、Llama 3.x、Qwen2-VL / Qwen2.5-VL |
| 平台 | `DeviceProfile` 探测能力并填默认运行参数 |
| 量化 | W8A16 / W8A8 / W4A16，混合精度与 checkpoint 导出 |
| 服务 | OpenAI 兼容 API、增量流式解码 |

## 安装

桌面卡（x86_64 + cu126）：

```bash
conda create -n inforge python=3.11 -y
conda activate inforge
pip install torch --index-url https://download.pytorch.org/whl/cu126

cd forge
FORGE_CUDA_ARCHS=8.9 pip install -e . --no-build-isolation
```

Jetson Orin（JetPack 自带 ARM 版 PyTorch）：

```bash
source scripts/env.jetson.sh.example   # CUDA_HOME / FORGE_CUDA_ARCHS=8.7
pip install -e . --no-build-isolation
```

编译架构必须显式给出：`FORGE_CUDA_ARCHS` 或 `TORCH_CUDA_ARCH_LIST`。装完可跑：

```bash
python scripts/doctor.py
```

## 快速开始

```bash
cd forge

python examples/generate.py --model /path/to/Qwen3-0.6B
python examples/bench.py --model /path/to/Qwen3-0.6B --num-seqs 32
forge-serve --model /path/to/Qwen3-0.6B --port 8000
```

```python
from forge import LLM, SamplingParams

llm = LLM("Qwen/Qwen3-0.6B", quant_config="w4a16")
outs = llm.generate(["你好"], SamplingParams(temperature=0.0, max_tokens=64))
```

更细的设计取舍、量化配置与 attention backend 说明见 [`forge/README.md`](forge/README.md)。

---

## 代码阅读顺序（按模块，从外到内）

路径相对 `forge/forge/`。建议顺着一次请求怎么跑来读。

### 1. 对外接口 `entrypoints/`

1. `entrypoints/openai_api.py` — FastAPI：`/v1/chat/completions`、`/v1/completions`、流式 SSE；`LLM(...)` 起服务
2. `__init__.py` + `llm.py` — 包导出；`LLM` 是 `LLMEngine` 的薄壳
3. `sampling_params.py` — 温度 / top-k / stop 等采样参数

### 2. 引擎门面 `engine/`（请求生命周期）

4. `engine/llm_engine.py` — `add_request` → `step` → `generate` / `chat` / 流式
5. `engine/sequence.py` — 单条请求状态
6. `engine/scheduler.py` — token budget、prefill/decode 混排、抢占
7. `engine/block_manager.py` — 分页 KV + Prefix Cache
8. `engine/batch.py` — `Batch` / `BatchBuffers`（pinned 复用）
9. `engine/model_runner.py` — 建模型、加载权重、量化、KV、warmup、每步前向
10. `engine/cuda_graph.py` — decode 按 batch size 捕获/重放
11. `engine/workspace.py` — paged attention 的 partial 缓冲

### 3. 配置与平台

12. `config.py` — 全部旋钮
13. `platforms.py` — `DeviceProfile`：SM / 显存 / 默认运行参数

### 4. 工具层 `utils/`

14. `utils/context.py` — forward 期间的 batch 上下文
15. `utils/loader.py` — safetensors / fused 权重映射
16. `utils/detokenizer.py` — 增量解码（流式 UTF-8）
17. `utils/multimodal.py` — 图 token 展开、mRoPE（有 VL 需求再读）

### 5. 模型 `models/`

18. `models/registry.py` — 按 `architectures` / `model_type` 选模型
19. `models/qwen3.py` → `llama.py` → `qwen3_moe.py` → `qwen_vl.py`

### 6. 层与算子 `layers/`

20. `layers/attention.py` — prefill / decode 与 backend 选择
21. `layers/ops.py` — 自定义 op 入口 + PyTorch 兜底
22. `layers/linear.py` — Linear / QKV / GateUp（接量化）
23. `layers/rotary_embedding.py`、`layernorm.py`、`activation.py`、`embed_head.py`
24. `layers/sampler.py` — GPU 侧采样

### 7. 量化 `quantization/`

25. `quantization/base.py` → `formats.py` → `config.py` → `methods.py` → `checkpoint.py`

### 8. CUDA 扩展 `forge/csrc/`

26. `bindings.cpp` / `ops.h`
27. `paged_attention.cu` → `reshape_and_cache.cu` → `rms_norm.cu` / `rotary_embedding.cu` / `silu_and_mul.cu`
28. `w8a16_gemm.cu` / `w4a16_gemm.cu`

### 最短主链路

想先把请求跑通，按这条线读即可：

`openai_api` → `llm` / `llm_engine` → `scheduler` + `sequence` → `model_runner` → `batch` → `attention` / `ops` →（需要时）`csrc`

### 可选对照

- `examples/generate.py`、`bench.py`、`export_quant.py`
- `tests/` 按模块对拍
- `scripts/doctor.py` 看环境

---

## 目录结构

```
InferForge/
├── forge/                        # Python 包 + CUDA 扩展
│   ├── csrc/                     # CUDA 扩展 → forge._C
│   ├── forge/
│   │   ├── entrypoints/          # OpenAI API
│   │   ├── engine/               # 调度 / KV / batch / runner / graph
│   │   ├── layers/               # attention / ops / linear / sampler
│   │   ├── models/               # registry + 各架构
│   │   ├── quantization/         # 格式 / 方法 / checkpoint
│   │   ├── utils/                # loader / detokenizer / multimodal
│   │   ├── config.py / platforms.py / llm.py
│   ├── examples/  tests/  scripts/  configs/
│   └── README.md                 # 框架细节与设计取舍
├── benchmarks/
└── LICENSE
```

## 测试

```bash
cd forge
python -m unittest discover -s tests -t . -v
```

真实权重与 HF 贪心对拍：

```bash
python benchmarks/check_real_parity.py <模型目录或 HF id>
```

## 已知限制（初版）

- 单卡、无 TP/EP、无 torch.compile、无 LoRA、无 KV offload、无投机解码
- 量化只覆盖 Linear / QKV / GateUp；embedding、lm_head、MoE 专家、KV cache 未量化
- W4A16 不能直接加载 AWQ / GPTQ 原始 checkpoint，需先用 `export_quant.py` 转换
- prefill 未装 flash-attn 时走 PyTorch fallback，长 prompt 偏慢
- W4A16 的 `M > 1` 路径正确性优先，尚未按卡搜最优 tile

## License

见 [LICENSE](LICENSE)。
