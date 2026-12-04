# forge

单卡 LLM 推理框架。目标不是复刻 vLLM，而是把 vLLM V1 里真正吃性能的那几件事用小代码写清楚，并且每一步都能对拍验证。

支持架构：**Qwen3**、**Qwen3-MoE**（Qwen3-30B-A3B 系列）、**Llama 3.x**。三条路径共用同一套 engine / layers / CUDA kernel，只换 model 文件。

同一套源码支持 **RTX 4090（x86_64 / sm_89）** 与 **Jetson Orin Nano 8GB（aarch64 / sm_87）**：不新增后端，只换编译架构、运行参数和量化位宽。

## 目录结构

```
forge/
├── csrc/                     # CUDA 扩展 → forge._C
│   ├── paged_attention.cu    # decode 专用：split-context + online softmax，workspace 由外部传入
│   ├── w8a16_gemm.cu         # M=1 走 warp GEMV，M>1 走 16×16×32 tile
│   ├── w4a16_gemm.cu         # INT4 分组反量化 + GEMV / tiled GEMM
│   ├── rms_norm.cu           # rms_norm + add_rms_norm 融合
│   ├── rotary_embedding.cu   # 支持非连续 q/k
│   └── bindings.cpp, ops.h
├── forge/
│   ├── platforms.py          # DeviceProfile：能力探测、dtype 决策、默认运行参数
│   ├── config.py             # 所有旋钮；未显式指定时由设备填默认值
│   ├── engine/
│   │   ├── model_runner.py   # 量化生命周期、权重加载、KV 分配、warmup、graph 捕获
│   │   ├── cuda_graph.py     # 按 batch size 捕获 decode graph
│   │   ├── batch.py          # Batch + BatchBuffers（pinned 复用，graph 与 eager 各一套）
│   │   ├── workspace.py      # paged attention 的 partial 缓冲复用
│   │   ├── scheduler.py      # token budget 调度、prefill/decode 混排、preempt
│   │   ├── block_manager.py  # 分页 KV + Prefix Cache（LRU）
│   │   ├── sequence.py       # 请求状态
│   │   └── llm_engine.py     # 对外 API：generate / generate_stream
│   ├── quantization/
│   │   ├── formats.py        # int4/int8 打包、分组量化、QuantFormat（含 layout 版本号）
│   │   ├── config.py         # MixedQuantConfig：规则 + 逐层覆盖 → 每层方法
│   │   ├── methods.py        # W8A16 / W8A8 / W4A16 / 未量化，四段生命周期
│   │   ├── checkpoint.py     # 量化 checkpoint 导出 / 读回 / 清单
│   │   └── base.py           # QuantizeMethodBase 与遍历工具
│   ├── layers/
│   │   ├── attention.py      # prefill(SDPA/flash) + decode(paged kernel)，backend 可切换
│   │   ├── ops.py            # 所有自定义 op 的入口，每个都有 PyTorch 兜底
│   │   ├── rotary_embedding.py  # default / linear / llama3 三种 rope scaling
│   │   ├── layernorm.py, linear.py, sampler.py
│   ├── models/
│   │   ├── registry.py       # 先看 architectures，再看 model_type
│   │   ├── qwen3.py, qwen3_moe.py, llama.py, qwen_vl.py
│   ├── utils/
│   │   ├── loader.py         # fused / stacked expert 权重映射，支持 buffer 与 skip_missing
│   │   ├── detokenizer.py    # 增量解码，处理跨 token 的 UTF-8 撕裂
│   │   └── context.py        # forward 期间的 batch 上下文
│   └── entrypoints/openai_api.py
├── configs/                  # 混合精度配置示例
├── examples/                 # generate.py / bench.py / export_quant.py
├── scripts/                  # doctor.py / env.windows.ps1.example / env.jetson.sh.example
└── tests/                    # 对拍与端到端测试
```

## 从 vLLM 借了什么，没借什么

借的：

- **统一 token budget**：prefill 和 decode 放在同一次 `schedule()` 里按剩余 token 数切，避免 prefill 把 decode 饿死。
- **持久化 batch 缓冲**：`BatchBuffers` 预分配 pinned CPU + GPU 双向缓冲，每个 step 只做 `copy_`，不再 new tensor。
- **按 decode batch size 捕获 CUDA Graph**：`cuda_graph_sizes` 里的每个档位一张图，命中即重放，未命中回退 eager。
- **采样参数常驻 GPU**：temperature/top-k/top-p/penalty 以张量形式传进 sampler，不在 host 上逐条判断。
- **Prefix Cache + LRU**：`block_manager` 里按 block 哈希命中复用，LRU 淘汰。
- **量化四段生命周期**：`create_weights` → `load_weights` → `process_weights_after_loading` → `apply`，按模块 prefix 分派；canonical 存储格式与 kernel 计算格式分离。
- **设备描述层**：仿 vLLM Platform 的 `get_device_capability` / 集成显存判断，把"这张卡能不能跑 bf16/fp8"这类判断从散落的 `if` 收敛到一处。

没借：TP/EP、torch.compile、LoRA、KV offload、speculative decoding、vLLM 那一整套量化格式与在线校准。这些在单卡小模型上要么吃不到收益，要么会把代码量翻几倍。多模态（Qwen2-VL / Qwen2.5-VL）本仓库已支持，视觉塔复用 transformers，语言侧走自研引擎。

也没有搬整个 Marlin kernel：只借了它的"canonical 格式 / 内核格式分离 + shape 校验 + repack + workspace 复用"思路，kernel 仍是本仓库自己的。

## 安装与双平台构建

前置：NVIDIA GPU + CUDA 12.x + 能跑的 PyTorch。

```bash
conda create -n inforge python=3.11 -y
conda activate inforge
pip install torch --index-url https://download.pytorch.org/whl/cu126

cd forge
FORGE_CUDA_ARCHS=8.9 pip install -e . --no-build-isolation
```

Jetson Orin Nano（JetPack 6.x，Python 3.10，ARM 版 PyTorch 由 JetPack 提供）：

```bash
source scripts/env.jetson.sh.example     # CUDA_HOME / FORGE_CUDA_ARCHS=8.7
pip install -e . --no-build-isolation
```

要点：

- 架构必须显式给。`FORGE_CUDA_ARCHS` 优先于 `TORCH_CUDA_ARCH_LIST`；两者都没有且本机无 GPU 时，`setup.py` 会提示并按 `8.0` 编译——**不会**静默退回 6.1。
- `FORGE_REQUIRE_CUDA=1` 让扩展编译失败变成硬错误。做性能实验时建议打开，否则 kernel 没编上会悄悄走 PyTorch 兜底。
- 4090 的 `forge._C` 不能拷到 Jetson 上用，反之亦然；同架构的机器之间可以拷。
- 装完跑 `python scripts/doctor.py`，它打印 SM、显存、集成/独立、torch/CUDA 版本、扩展是否加载、以及推荐运行参数。

## 平台层

`DeviceProfile`（`forge/platforms.py`）是唯一判断"这台机器是什么"的地方：

| 字段/属性 | 含义 |
|-----------|------|
| `capability` / `arch` / `sm_tag` | 计算能力，如 `(8,7)` → `8.7` → `sm_87` |
| `integrated_memory` / `is_edge` | Jetson 这类 CPU/GPU 共享内存的设备 |
| `supports_bf16` / `supports_fp8` / `supports_dp4a` | 算子/精度门控 |
| `resolve_dtype("auto")` | sm_80+ → bf16，Pascal/Turing → fp16，不支持的组合直接报错 |
| `recommend_runtime()` | 给出 `max_num_seqs` / `max_model_len` / graph 档位 / 显存预留等默认值 |

`Config` 里这些字段默认是 `None`，由 `recommend_runtime()` 填充并打印，日志里能直接看到"这次用的是默认值还是你传的值"。Jetson 8GB 的默认值是保守启动值（`max_num_seqs=8`、`max_model_len=2048`、`gpu_memory_utilization=0.75`、`memory_reserve_mb=2048`），**不是实测最优**。

## 配置

`Config` 里常用的几个：

| 参数 | 默认 | 说明 |
|------|------|------|
| `dtype` | `auto` | sm_80+ 用 bf16，Pascal/Turing 自动退 fp16 |
| `block_size` | 16 | KV 页大小，必须是 2 的幂 |
| `gpu_memory_utilization` | 设备推荐 | 显存预算比例，剩下的给 KV cache |
| `enable_cuda_graphs` | True | decode 阶段按 batch size 捕获图 |
| `cuda_graph_sizes` | 设备推荐 | 要捕获的 decode batch 档位 |
| `attention_backend` | `auto` | `auto`/`cuda`/`torch`/`flash`，见下 |
| `enable_prefix_caching` | True | 公共前缀复用 |
| `max_num_batched_tokens` | 设备推荐 | 单 step 的 token 预算 |
| `quant_config` | None | 量化方法名 / JSON / YAML 路径 / dict |
| `quantization` | None | 旧接口，等价于只给 `default` 的 `quant_config` |
| `quant_checkpoint` | None | 预量化 checkpoint 目录 |

### attention 的四条路径

| 值 | prefill | decode | 用途 |
|----|---------|--------|------|
| `auto` | 装了 flash-attn 用 flash，否则 SDPA | 装了 flash-attn 用 flash，否则自研 kernel | 默认 |
| `cuda` | SDPA（逐序列） | `csrc/paged_attention.cu` | 只想跑自研 kernel |
| `torch` | SDPA | `ops.paged_attention` 的 PyTorch 兜底 | 排查 kernel 问题 |
| `flash` | flash-attn varlen | flash-attn kvcache | 装了 flash-attn |

启动日志会打印实际选中的 backend，不会静默切换：

```
[forge] ready | attention=cuda quant=w4a16×24, w8a16×60 blocks=29184 block_size=16 graphs=[1, 2, 4] workspace=12.0MiB
```

## 量化

### 生命周期

`MixedQuantConfig.assign(model, pre_quantized=False)` 遍历所有 Linear 类模块，按 `prefix`（如 `model.layers.3.self_attn.qkv_proj`）问出方法，然后：

1. `create_weights` —— 注册 `qweight` / `weight_scale`（预量化模式下 `weight` 直接注册为 `None`）；
2. 权重加载 —— 在线量化时照常加载 FP16 权重，预量化时从 checkpoint 灌 buffer；
3. `process_weights_after_loading` —— 在线量化在这里把 FP16 权重按块量化后丢弃（`finalize_quantization`）；
4. `apply` —— 前向时选 kernel：`w4a16_gemm` / `w8a16_gemm` / `w8a8` DP4A，未量化走 `F.linear`。

这条链路的好处是**量化只发生一次**，且 FP16 权重的峰值只出现在加载阶段，不会和 KV cache 抢显存（KV 在加载之后才分配）。

### 格式

| 方法 | 权重 | scale | 粒度 |
|------|------|-------|------|
| `w8a16` | int8，per-output-channel 对称 | `absmax/127` | 输出通道 |
| `w8a8` | int8 + `__dp4a` | 同上 | 输出通道 |
| `w4a16` | **uint8 打包的 int4**，两个 K 元素一字节（低半字节存偶数下标） | `absmax/7` | 每 `group_size`（默认 128）个 K |

W4A16 是对称量化、无 zero point，`group_size` 不能整除 K 时自动退化为 per-channel 并打印提示，而不是直接报错。存储布局带版本号（`layout="row_major_packed_v1"`, `version=1`），换布局时读数会明确失败而不是读出垃圾。

### 逐模块混合精度

```json
{
  "default": "w4a16",
  "group_size": 128,
  "rules": [
    { "match": "*.self_attn.qkv_proj", "method": "w8a16" },
    { "match": "*.mlp.down_proj", "method": "w8a16" }
  ],
  "layer_overrides": { "model.layers.0.mlp.down_proj": "fp16" }
}
```

- `rules` 用 `fnmatch` 匹配完整 prefix，`*` 会跨 `.`，所以 `*.mlp.*` 能命中所有层；先匹配先生效。
- `layer_overrides` 优先级最高，用来钉死个别层（通常是实测最敏感的那几层）。
- 方法名支持 `w4a16` / `w8a16` / `w8a8` / `fp16`；`fp16` 表示这层保持浮点。

### 量化 checkpoint

```bash
python examples/export_quant.py --model /path/to/Qwen3-0.6B \
  --quant-config configs/qwen3_mixed.json \
  --output /path/to/Qwen3-0.6B-mixed --check
```

导出目录里三个东西：

- `quant_config.json` —— 方法、group_size、规则、每层实际方法、shape、`layout` 版本、元数据（源模型、导出设备、dtype）；
- `quant_state.safetensors` —— 所有 `qweight` / `weight_scale`；
- 原始模型的 tokenizer / config 不在里面，运行时用 `--model` 指原目录补齐 embedding、norm、lm_head。

`--check` 会把 buffer 清零后重新读回并逐元素比对，用来验证导出没有写坏。加载侧：

```bash
python examples/generate.py --model /path/to/Qwen3-0.6B --quant-checkpoint /path/to/Qwen3-0.6B-mixed
```

运行时如果同时给了 `--quant-config` 且和 checkpoint 里不一致，会打印警告并以 checkpoint 为准。

跨平台要点：**同一份 checkpoint 可以在 4090 和 Orin 上跑**（格式与位宽一致），但两端的时延表必须各自实测——4090 上最优的 group_size / 混合精度分配，搬到 Orin 上大概率不是最优。

## 用法

```bash
# 单条推理
python examples/generate.py --model /path/to/Qwen3-0.6B --gpu-memory-utilization 0.45

# 吞吐
python examples/bench.py --model /path/to/Qwen3-0.6B --num-seqs 32

# W8A16 / W8A8 / W4A16 量化
python examples/generate.py --model /path/to/Qwen3-0.6B --quantization w8a16
python examples/generate.py --model /path/to/Qwen3-0.6B --quantization w4a16

# 视觉多模态（Qwen2-VL / Qwen2.5-VL）
python examples/generate.py --model /path/to/Qwen2.5-VL-3B-Instruct \
  --image /path/to/cat.jpg --prompt "描述这张图"

# OpenAI 兼容服务
forge-serve --model /path/to/Qwen3-0.6B --port 8000
```

视觉输入走字典接口，与 vLLM 的写法一致；`messages` 会套模型自带的 chat template：

```python
llm = LLM(model="/path/to/Qwen2.5-VL-3B-Instruct")
out = llm.generate([{
    "prompt": "<|vision_start|><|image_pad|><|vision_end|>这张图里有什么？",
    "multi_modal_data": {"image": "cat.jpg"},
}], SamplingParams(temperature=0.0, max_tokens=64))
```

多模态的实现取向：视觉塔直接复用 transformers 的 SDPA 版本（窗口注意力容易写出
静默错误），语言侧仍然是本仓库的调度、KV Cache、CUDA Graph 和 decode kernel；
视觉只在含图请求的 prefill 跑一次，decode 不碰视觉塔。带图请求会自动关闭 Prefix
Cache——token 前缀相同不代表图片相同。

Python API：

```python
from forge import LLM, SamplingParams

llm = LLM(model="/path/to/Qwen3-0.6B", quant_config="w4a16")
outs = llm.generate(["你好"], SamplingParams(temperature=0.0, max_tokens=64))
print(outs[0]["text"])
```

## 测试

```bash
cd forge
python -m unittest tests.test_quantization -v   # 打包/误差/规则/checkpoint，纯 CPU
python -m unittest tests.test_platforms -v      # 设备描述层，纯 CPU
python -m unittest tests.test_cuda_ops -v       # 自研 kernel 与 PyTorch 对拍
python -m unittest tests.test_hf_parity -v      # 三种架构 logits 与 HF 逐位置对齐
python -m unittest tests.test_model_runner -v   # tiny 模型端到端 + graph 捕获
python -m unittest discover -s tests -t .       # 全量
```

`test_hf_parity` 的流程是：随机权重建 HF 模型 → 转成 forge 的 checkpoint 布局写盘 → `load_weights` 装进 forge → 同一 batch 前向 → `assert_close(atol=3e-3, rtol=3e-3)`。它同时验证权重映射和模型结构，改 loader 或模型时先跑它。

## 已知限制

- 只有 decode 走 CUDA Graph；prefill 变长，走 eager。
- 自研 paged attention kernel 只覆盖 decode，prefill 用 SDPA / flash-attn。
- MoE 是 token 循环 + `index_add_`，没有 group GEMM，专家多时是瓶颈；MoE 专家层未量化。
- DeepSeek V2/V3 的 MLA 还没做：它要存压缩后的 KV latent，跟现在这套 per-head cache 不是一条路径。
- 没有 TP，单卡放不下的模型跑不了；Orin Nano 8GB 上实际只适合 0.6B–1.7B。
- W4A16 是正确性优先实现：`M=1` 走 GEMV，`M>1` 走 16×16×32 tile，没有 split-K、没有 `ldmatrix`/`mma` 的 INT4 原生指令；4090 与 Orin 各自的最优 tile 还没搜。
- 预量化加载仍会在模型实例化时先分配一层 FP16 权重（非严格 meta 构建），峰值显存比理论值高一层。
- 不支持 AWQ / GPTQ 原始权重直读（缺 zero point），需要先转成本仓库格式。
