from __future__ import annotations

from dataclasses import fields
from time import perf_counter

from transformers import AutoTokenizer

from forge.config import Config
from forge.engine.model_runner import ModelRunner
from forge.engine.scheduler import Scheduler
from forge.engine.sequence import Sequence
from forge.sampling_params import SamplingParams
from forge.utils.detokenizer import IncrementalDetokenizer

class LLMEngine:
    def __init__(self, model: str, **kwargs):
        allowed = {f.name for f in fields(Config)}
        cfg_kwargs = {k: v for k, v in kwargs.items() if k in allowed}
        self.config = Config(model, **cfg_kwargs)
        Sequence.block_size = self.config.block_size

        self.tokenizer = AutoTokenizer.from_pretrained(
            model, trust_remote_code=self.config.trust_remote_code, use_fast=True
        )
        self.runner = ModelRunner(self.config)
        self.scheduler = Scheduler(self.config)
        self.mm_processor = None
        if self.tokenizer.eos_token_id is not None:
            self.config.eos = self.tokenizer.eos_token_id
            self.scheduler.eos = self.config.eos

    def _prepare_prompt(self, prompt):
        if not isinstance(prompt, dict):
            token_ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
            return token_ids, None, None
        if not getattr(self.runner.model, "is_multimodal", False):
            raise ValueError("当前模型不是多模态模型，请传入文本 prompt")
        if self.mm_processor is None:
            from transformers import AutoImageProcessor


            self.mm_processor = AutoImageProcessor.from_pretrained(
                self.config.model, trust_remote_code=self.config.trust_remote_code
            )
        from forge.utils.multimodal import expand_image_tokens, load_images, mrope_positions

        text = prompt.get("prompt")
        if text is None and "messages" in prompt:
            text = self.tokenizer.apply_chat_template(
                prompt["messages"], tokenize=False, add_generation_prompt=True
            )
        if not isinstance(text, str):
            raise ValueError("多模态输入需要 prompt 字符串或 messages")
        data = prompt.get("multi_modal_data", {})
        images = load_images(data.get("image", prompt.get("image")))
        if "video" in data or "video" in prompt:
            raise NotImplementedError("当前版本支持图像输入，视频输入尚未开放")
        if not images:
            raise ValueError("多模态输入缺少 image")
        inputs = self.mm_processor(images=images, return_tensors="pt")
        grid = inputs["image_grid_thw"]
        hf_config = self.config.hf_config
        token_ids = expand_image_tokens(self.tokenizer, text, grid.numpy(), hf_config)
        mm_inputs = {"pixel_values": inputs["pixel_values"], "image_grid_thw": grid}
        positions = mrope_positions(token_ids, grid.numpy(), hf_config)
        return token_ids, mm_inputs, positions

    def add_request(
        self, prompt: str | list[int] | dict, sampling_params: SamplingParams | None = None
    ) -> int:
        sp = sampling_params or SamplingParams()
        token_ids, mm_inputs, positions = self._prepare_prompt(prompt)
        if len(token_ids) > self.config.max_model_len:
            raise ValueError(f"prompt 太长: {len(token_ids)} > {self.config.max_model_len}")
        seq = Sequence(token_ids, sp)
        seq.multi_modal_inputs = mm_inputs
        seq.mrope_positions = positions
        if positions is not None:
            seq.mrope_delta = int(positions.max()) + 1 - len(token_ids)
        self._resolve_stops(seq, sp)
        self.scheduler.add(seq)
        return seq.seq_id

    def _resolve_stops(self, seq: Sequence, sp: SamplingParams) -> None:
        stop_ids = set(sp.stop_token_ids)
        stop_seqs: list[list[int]] = []
        for s in sp.stop:
            ids = self.tokenizer.encode(s, add_special_tokens=False)
            if not ids:
                continue
            if len(ids) == 1:
                stop_ids.add(ids[0])
            else:
                stop_seqs.append(ids)
        seq.stop_token_ids = stop_ids
        seq.stop_seqs = stop_seqs

    def step(self) -> tuple[list[tuple[int, list[int], str | None]], int]:
        seqs, is_prefill = self.scheduler.schedule()
        scheduled = sum(s.num_scheduled_tokens for s in seqs)
        token_ids = self.runner.run(seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [
            (s.seq_id, list(s.completion_token_ids), s.finish_reason)
            for s in seqs
            if s.is_finished
        ]
        return outputs, (scheduled if is_prefill else -len(seqs))

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
        verbose: bool = True,
    ) -> list[dict]:
        if sampling_params is None:
            sampling_params = SamplingParams()
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prompts)

        order = [self.add_request(p, sp) for p, sp in zip(prompts, sampling_params)]
        self.last_step_records: list[dict] = []

        finished: dict[int, list[int]] = {}
        finished_reason: dict[int, str | None] = {}
        while not self.scheduler.is_finished():
            t0 = perf_counter()
            outputs, n = self.step()
            dt = perf_counter() - t0
            self.last_step_records.append(
                {"phase": "prefill" if n > 0 else "decode", "tokens": abs(n), "seconds": dt}
            )
            if verbose and n > 0:
                # decode 每步只产出 batch 个 token，逐行打印会把终端刷满，改为循环结束后汇总
                print(f"[forge] prefill {n} tok | {n/max(dt,1e-6):.0f} tok/s")
            for sid, toks, reason in outputs:
                finished[sid] = toks
                finished_reason[sid] = reason

        if verbose:
            dec = [r for r in self.last_step_records if r["phase"] == "decode"]
            if dec:
                total_tok = sum(r["tokens"] for r in dec)
                total_s = sum(r["seconds"] for r in dec)
                print(
                    f"[forge] decode {total_tok} tok / {len(dec)} steps | "
                    f"{total_tok/max(total_s,1e-6):.0f} tok/s"
                )

        results = []
        for sid in order:
            toks = finished[sid]
            results.append(
                {
                    "text": self.tokenizer.decode(toks, skip_special_tokens=True),
                    "token_ids": toks,
                    "finish_reason": finished_reason.get(sid),
                }
            )
        return results

    def generate_stream(self, prompt: str | list[int], sampling_params: SamplingParams | None = None):
        sid = self.add_request(prompt, sampling_params)
        detokenizer = IncrementalDetokenizer(self.tokenizer)
        decoded_tokens = 0
        while True:
            outputs, _ = self.step()
            seq = next(
                (
                    s
                    for s in list(self.scheduler.running) + list(self.scheduler.waiting)
                    if s.seq_id == sid
                ),
                None,
            )
            done = next(((toks, reason) for oid, toks, reason in outputs if oid == sid), None)
            current_ids = done[0] if done is not None else (
                seq.completion_token_ids if seq is not None else []
            )
            delta = ""
            for token_id in current_ids[decoded_tokens:]:
                delta += detokenizer.push(token_id)
            decoded_tokens = len(current_ids)

            if done is not None:
                delta += detokenizer.end()
                yield {
                    "text": delta,
                    "finished": True,
                    "finish_reason": done[1],
                }
                return
            if done is None and self.scheduler.is_finished():
                # 请求被丢弃（abort / 预算不足）时不能死等：引擎已经空了，直接收尾
                delta += detokenizer.end()
                yield {"text": delta, "finished": True, "finish_reason": "aborted"}
                return
            if delta:
                yield {"text": delta, "finished": False}

    def render_chat(self, messages: list[dict]) -> str:
        """统一 serving 的 chat template 入口，原生 CUDA API 仍保留 token 粒度。"""
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    def chat(self, messages: list[dict], **sampling) -> str:
        prompt = self.render_chat(messages)
        params = SamplingParams(**sampling)
        return self.generate([prompt], params, verbose=False)[0]["text"]

    def chat_stream(self, messages: list[dict], **sampling):
        prompt = self.render_chat(messages)
        params = SamplingParams(**sampling)
        for chunk in self.generate_stream(prompt, params):
            if chunk["text"]:
                yield chunk["text"]

    def close(self):
        self.runner.close()
