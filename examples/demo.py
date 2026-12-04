"""Run the Flume API with an in-process vLLM fixture and an in-memory database."""

import json
import secrets

import httpx
from fastapi import FastAPI

from flume.api import create_app
from flume.compiler import ContextPackCompiler, DeterministicByteTokenizer
from flume.config import Settings

ANSWER = "Demo answer: You can request a refund within 30 days."


def _worker(request: httpx.Request) -> httpx.Response:
    if request.method == "GET" and request.url.path == "/health":
        return httpx.Response(200)
    if request.method != "POST" or request.url.path != "/v1/completions":
        return httpx.Response(404)

    payload = json.loads(request.content)
    words = ANSWER.split()[: payload["max_tokens"]]
    prompt_tokens = len(payload["prompt"])
    body = {
        "id": "cmpl-demo",
        "object": "text_completion",
        "created": 0,
        "model": payload["model"],
        "choices": [{"text": " ".join(words), "index": 0, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(words),
            "total_tokens": prompt_tokens + len(words),
        },
    }
    if payload["stream"]:
        return httpx.Response(
            200,
            stream=httpx.ByteStream(f"data: {json.dumps(body)}\n\ndata: [DONE]\n\n".encode()),
            headers={"Content-Type": "text/event-stream"},
        )
    return httpx.Response(200, json=body)


def create_demo_app() -> FastAPI:
    tokenizer = DeterministicByteTokenizer()
    settings = Settings(
        database_url="sqlite://",
        model_id="flume-demo",
        tokenizer_id=tokenizer.tokenizer_id,
        tokenizer_revision=tokenizer.revision,
        vllm_workers=["http://demo-worker"],
        cache_salt_secret=secrets.token_hex(32),
    )
    return create_app(
        settings,
        compiler=ContextPackCompiler(tokenizer, model_id=settings.model_id),
        vllm_transport=httpx.MockTransport(_worker),
    )
