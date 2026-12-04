from __future__ import annotations

import gc

import torch
from transformers import AutoConfig

from forge.config import Config
from forge.engine.batch import Batch, BatchBuffers
from forge.engine.sequence import Sequence
from forge.engine.workspace import clear_paged_workspaces, paged_workspace
from forge.layers.attention import configure_backend
from forge.layers.sampler import Sampler
from forge.models.registry import build_model
from forge.platforms import detect_device_profile
from forge.quantization.config import resolve_quant_config
from forge.quantization.methods import finalize_quantization
from forge.utils.context import reset_context, set_context
from forge.utils.loader import load_weights


class ModelRunner:
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device("cuda:0")
        self.block_size = config.block_size
        self.decode_graphs = {}
        self.profile = config.profile or detect_device_profile(0)
        torch.cuda.set_device(self.device)

        hf = config.hf_config or AutoConfig.from_pretrained(
            config.model, trust_remote_code=config.trust_remote_code
        )
        config.hf_config = hf
        config.eos = int(getattr(hf, "eos_token_id", -1) or -1)

        print(
            f"[forge] loading {config.model} | dtype={config.dtype} | "
            f"{self.profile.describe()}",
            flush=True,
        )

        self.quant_config = self._resolve_quant_plan()
        pre_quantized = config.quant_checkpoint is not None

        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(config.torch_dtype)
        try:
            with torch.device(self.device):
                self.model = build_model(hf)
                if self.quant_config is not None:
                    counts = self.quant_config.assign(
                        self.model, pre_quantized=pre_quantized
                    )
                    self._load_quantized_weights(pre_quantized)
                    self.quant_histogram = finalize_quantization(self.model)
                    print(
                        f"[forge] quant {self.quant_config.describe()} | "
                        f"{_format_histogram(self.quant_histogram)}",
                        flush=True,
                    )
                else:
                    load_weights(self.model, config.model)
                    self.quant_histogram = {"fp16": _count_linear(self.model)}
        finally:
            torch.set_default_dtype(previous_dtype)

        self.model.eval()
        self.sampler = Sampler()
        self.attention_backend = configure_backend(config.attention_backend)
        self.buffers = BatchBuffers(
            max_tokens=config.max_num_batched_tokens,
            max_seqs=config.max_num_seqs,
            max_model_len=config.max_model_len,
            block_size=self.block_size,
            device=self.device,
            always_mrope=getattr(self.model, "is_multimodal", False),
        )

        self._warmup_prefill()
        self._allocate_kv_cache()
        self._warmup_decode()
        self._capture_decode_graphs()
        print(
            f"[forge] ready | attention={self.attention_backend} "
            f"quant={_format_histogram(self.quant_histogram)} "
            f"blocks={config.num_blocks} block_size={self.block_size} "
            f"graphs={sorted(self.decode_graphs)} "
            f"workspace={self.workspace.nbytes / 1024**2:.1f}MiB",
            flush=True,
        )

    def _resolve_quant_plan(self):
        """预量化 checkpoint 自带配置；同时给了运行期配置就要求两者一致。"""
        runtime_spec = resolve_quant_config(self.config)
        if self.config.quant_checkpoint is None:
            return runtime_spec
        from forge.quantization.checkpoint import checkpoint_config

        ckpt_spec = checkpoint_config(self.config.quant_checkpoint)
        if runtime_spec is not None and runtime_spec.to_dict() != ckpt_spec.to_dict():
            print(
                "[forge] 运行期量化配置与 checkpoint 不一致，以 checkpoint 为准",
                flush=True,
            )
        return ckpt_spec

    def _load_quantized_weights(self, pre_quantized: bool) -> None:
        if pre_quantized:
            from forge.quantization.checkpoint import load_quant_state

            manifest = load_quant_state(self.model, self.config.quant_checkpoint)
            print(
                f"[forge] quant checkpoint {self.config.quant_checkpoint} | "
                f"{len(manifest.get('layers', {}))} layers",
                flush=True,
            )
            # 量化层没有浮点权重，其余张量（embedding/norm/lm_head）仍来自原始权重
            load_weights(
                self.model,
                manifest.get("metadata", {}).get("source_model", self.config.model),
                skip_missing=True,
            )
            return
        load_weights(self.model, self.config.model)

    def close(self):
        # 同进程里重建 LLM 时必须真的把模型和 KV 放掉，否则第二次构造会 OOM
        self.decode_graphs.clear()
        self._kv_pool = None
        self.model = None
        self.sampler = None
        clear_paged_workspaces()
        gc.collect()
        torch.cuda.empty_cache()

    @property
    def workspace(self):
        return paged_workspace(self.device)

    def _warmup_prefill(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        count = min(512, self.config.max_model_len, self.config.max_num_batched_tokens)
        seq = Sequence([0] * count)
        seq.num_scheduled_tokens = count
        self.run([seq], True)
        torch.cuda.empty_cache()

    def _warmup_decode(self) -> None:
        seq = Sequence([0])
        seq.block_table = [0]
        self._kv_pool[:, :, 0].zero_()
        self.run([seq], False)
        torch.cuda.empty_cache()

    def _allocate_kv_cache(self) -> None:
        cfg = self.config

        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        used = total - free
        dtype_size = cfg.torch_dtype.itemsize
        block_bytes = (
            2 * cfg.num_layers * cfg.block_size * cfg.num_kv_heads * cfg.head_dim * dtype_size
        )
        budget = int(total * cfg.gpu_memory_utilization) - used

        # Jetson 这类共享内存设备必须给系统和其他进程留出余量，
        # 固定 512MiB 的预留不够，改由 profile / 配置决定。
        budget -= int(cfg.memory_reserve_mb) * 1024**2
        if cfg.max_kv_cache_bytes is not None:
            budget = min(budget, cfg.max_kv_cache_bytes)
        num_blocks = budget // max(block_bytes, 1)
        if num_blocks < 1:
            raise RuntimeError(
                f"显存不足以分配 KV Cache：整卡 {total/1024**3:.2f} GiB，"
                f"当前已用 {used/1024**3:.2f} GiB，预留 {cfg.memory_reserve_mb} MiB 后"
                f"预算为 {budget/1024**3:.2f} GiB，"
                f"单个 block 需要 {block_bytes/1024**2:.2f} MiB。"
                "请调高 gpu_memory_utilization、缩短 max_model_len，或改用 w4a16/w8a16 量化。"
            )
        cfg.num_blocks = int(num_blocks)

        shape = (
            2,
            cfg.num_layers,
            cfg.num_blocks,
            cfg.block_size,
            cfg.num_kv_heads,
            cfg.head_dim,
        )
        self._kv_pool = torch.empty(shape, dtype=cfg.torch_dtype, device=self.device)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self._kv_pool[0, layer_id]
                module.v_cache = self._kv_pool[1, layer_id]
                layer_id += 1
        if layer_id != cfg.num_layers:
            raise RuntimeError(f"KV layer 数不匹配: {layer_id} != {cfg.num_layers}")
        capacity = cfg.num_blocks * cfg.block_size
        if capacity < cfg.max_model_len:
            print(
                f"[forge] KV 只放得下 {capacity} tokens，max_model_len 由 "
                f"{cfg.max_model_len} 收到 {capacity}（想更长就调大 gpu_memory_utilization）",
                flush=True,
            )
            cfg.max_model_len = capacity
        print(
            f"[forge] KV ~{block_bytes * num_blocks / 1024**3:.2f} GiB "
            f"({num_blocks} blocks, reserve={cfg.memory_reserve_mb}MiB)",
            flush=True,
        )

    def _capture_decode_graphs(self) -> None:
        if not self.config.enable_cuda_graphs or self.attention_backend != "cuda":
            return
        from forge.engine.cuda_graph import DecodeGraph

        pool = None
        try:
            for size in self.config.graph_batch_sizes():
                graph = DecodeGraph(self, size, pool=pool)
                pool = graph.pool
                self.decode_graphs[size] = graph
        except Exception as exc:
            self.decode_graphs.clear()
            torch.cuda.empty_cache()
            print(f"[forge] CUDA Graph 捕获失败，回退 eager: {exc}", flush=True)

    @staticmethod
    def _is_simple_greedy(seqs: list[Sequence]) -> bool:
        return all(
            seq.temperature <= 0
            and seq.top_k == 0
            and seq.top_p >= 1.0
            and abs(seq.repetition_penalty - 1.0) < 1e-6
            for seq in seqs
        )

    def forward_logits(self, batch: Batch, is_prefill: bool) -> torch.Tensor:
        set_context(is_prefill, batch)
        try:
            hidden = (
                self.model(batch.input_ids, batch.positions, batch.inputs_embeds)
                if batch.inputs_embeds is not None
                else self.model(batch.input_ids, batch.positions)
            )
            if is_prefill:
                last = batch.cu_seqlens_q[1:].long() - 1
                hidden = hidden.index_select(0, last)
            return self.model.compute_logits(hidden)
        finally:
            reset_context()

    def forward_greedy(self, batch: Batch, is_prefill: bool) -> torch.Tensor:
        return self.forward_logits(batch, is_prefill).argmax(dim=-1)

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        simple_greedy = self._is_simple_greedy(seqs)
        if not is_prefill and simple_greedy and self.decode_graphs:
            size = next(
                (size for size in sorted(self.decode_graphs) if size >= len(seqs)),
                None,
            )
            if size is not None:
                sampled = self.decode_graphs[size].run(seqs)
                return sampled.cpu().tolist()

        batch = (
            self.buffers.prepare_prefill(seqs)
            if is_prefill
            else self.buffers.prepare_decode(seqs)
        )
        if is_prefill and getattr(self.model, "is_multimodal", False):
            embeddings = []
            for seq in seqs:
                if seq.prompt_embeds is None:
                    seq.prompt_embeds = self.model.encode_prompt(
                        seq.token_ids[: seq.num_prompt_tokens], seq.mrope_positions,
                        seq.multi_modal_inputs,
                    )
                start = seq.num_cached_tokens
                end = start + seq.num_scheduled_tokens
                embeddings.append(seq.prompt_embeds[start:end])
            batch.inputs_embeds = embeddings[0] if len(embeddings) == 1 else torch.cat(embeddings)
            for seq in seqs:
                if seq.num_cached_tokens + seq.num_scheduled_tokens >= seq.num_prompt_tokens:
                    seq.prompt_embeds = None
                    seq.multi_modal_inputs = None
        if simple_greedy:
            sampled = self.forward_greedy(batch, is_prefill)
        else:
            logits = self.forward_logits(batch, is_prefill)
            sampled = self.sampler(
                logits,
                batch.temperatures,
                top_ks=batch.top_ks,
                top_ps=batch.top_ps,
                repetition_penalties=batch.repetition_penalties,
                token_ids=[s.token_ids for s in seqs],
                seeds=[s.seed for s in seqs],
            )
        return sampled.cpu().tolist()


def _count_linear(model) -> int:
    from forge.layers.linear import Linear, MergedGateUpLinear, QKVLinear

    return sum(
        1
        for module in model.modules()
        if isinstance(module, (Linear, QKVLinear, MergedGateUpLinear))
    )


def _format_histogram(histogram: dict[str, int]) -> str:
    return ",".join(f"{name}:{count}" for name, count in sorted(histogram.items()))
