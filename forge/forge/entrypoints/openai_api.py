from __future__ import annotations

import argparse
import json
import time
import uuid
from typing import Any, Iterator

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from forge.llm import LLM
from forge.sampling_params import SamplingParams

app = FastAPI(title="forge OpenAI-compatible API")
_llm: LLM | None = None
_model_name: str = "forge-model"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    temperature: float = 0.0
    max_tokens: int = 256
    stream: bool = False
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None
    stop: list[str] | str | None = None
    stop_token_ids: list[int] | None = None


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str | list[str]
    temperature: float = 0.0
    max_tokens: int = 256
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None
    stop: list[str] | str | None = None
    stop_token_ids: list[int] | None = None
    stream: bool = False


def _ensure_llm() -> LLM:
    if _llm is None:
        raise RuntimeError("engine 还没初始化")
    return _llm


def _stop_list(stop: list[str] | str | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    return list(stop)


def _sampling_kwargs(req) -> dict:
    return {
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "top_k": req.top_k,
        "top_p": req.top_p,
        "repetition_penalty": req.repetition_penalty,
        "seed": req.seed,
        "stop": _stop_list(req.stop),
        "stop_token_ids": list(req.stop_token_ids or []),
    }


def _sampling(req) -> SamplingParams:
    return SamplingParams(**_sampling_kwargs(req))


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/v1/models")
def list_models():
    llm = _ensure_llm()
    return {
        "object": "list",
        "data": [{"id": _model_name, "object": "model", "owned_by": "forge"}],
    }


def _sse_chat(messages: list[dict], sampling: dict, model: str) -> Iterator[str]:
    llm = _ensure_llm()
    cid = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    for text in llm.chat_stream(messages, **sampling):
        if not text:
            continue
        payload = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": text},
                 "finish_reason": None}
            ],
        }
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    done = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest) -> Any:
    llm = _ensure_llm()
    messages = [{"role": m.role, "content": m.content} for m in req.messages]
    sampling = _sampling_kwargs(req)
    model = req.model or _model_name
    if req.stream:
        return StreamingResponse(
            _sse_chat(messages, sampling, model), media_type="text/event-stream"
        )

    text = llm.chat(messages, **sampling)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": -1, "completion_tokens": -1, "total_tokens": -1},
    }


def _ensure_completion_engine():
    llm = _ensure_llm()
    if not hasattr(llm, "generate_stream"):
        raise HTTPException(
            status_code=501,
            detail="当前引擎不支持原始 completions，请使用 /v1/chat/completions",
        )
    return llm


@app.post("/v1/completions")
def completions(req: CompletionRequest) -> Any:
    llm = _ensure_completion_engine()
    prompts = req.prompt if isinstance(req.prompt, list) else [req.prompt]
    sp = _sampling(req)
    if req.stream:
        if len(prompts) != 1:
            raise HTTPException(status_code=400, detail="stream 模式一次只支持一个 prompt")

        def _gen():
            cid = f"cmpl-{uuid.uuid4().hex[:8]}"
            for chunk in llm.generate_stream(prompts[0], sp):
                payload = {
                    "id": cid,
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": req.model or _model_name,
                    "choices": [{"index": 0, "text": chunk["text"], "finish_reason": None}],
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                if chunk["finished"]:
                    yield "data: [DONE]\n\n"
                    return
            yield "data: [DONE]\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    outs = llm.generate(prompts, sp)
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:8]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": req.model or _model_name,
        "choices": [
            {"index": i, "text": o["text"], "finish_reason": o.get("finish_reason") or "stop"}
            for i, o in enumerate(outs)
        ],
    }


def main():
    global _llm, _model_name
    parser = argparse.ArgumentParser(description="forge OpenAI API server")
    parser.add_argument("--model", required=True, help="HF 模型目录（safetensors）")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.4)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument(
        "--attention-backend", default="auto", choices=["auto", "cuda", "torch", "flash"]
    )
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantization", default=None, choices=["w4a16", "w8a16", "w8a8"])
    parser.add_argument("--quant-config", default=None, help="逐模块混合精度配置路径")
    parser.add_argument("--quant-checkpoint", default=None, help="预量化 checkpoint 目录")
    parser.add_argument(
        "--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True
    )

    args = parser.parse_args()

    _model_name = args.model
    _llm = LLM(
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
    print(f"[forge] serving {_model_name} on {args.host}:{args.port}")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        _llm.close()


if __name__ == "__main__":
    main()
