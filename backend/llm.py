"""Streaming client for any OpenAI-compatible server (vLLM, SGLang, Ollama /v1).

All requests share one HTTP/1.1 connection pool; vLLM's continuous batching +
PagedAttention turns hundreds of concurrent streams into a few large GPU batches.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator

import httpx

import config

log = logging.getLogger("llm")


class LLMClient:
    def __init__(self) -> None:
        limits = httpx.Limits(max_connections=config.LLM_CONCURRENCY + 16,
                              max_keepalive_connections=config.LLM_CONCURRENCY)
        self.client = httpx.AsyncClient(
            base_url=config.LLM_BASE_URL.rstrip("/"),
            headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
            timeout=httpx.Timeout(config.LLM_TIMEOUT_S, connect=10),
            limits=limits,
        )
        self.sem = asyncio.Semaphore(config.LLM_CONCURRENCY)

    async def wait_ready(self, attempts: int = 600) -> None:
        if config.LLM_BACKEND == "mock":
            return
        for i in range(attempts):
            try:
                r = await self.client.get("/models")
                if r.status_code == 200:
                    log.info("LLM server ready at %s (models: %s)", config.LLM_BASE_URL,
                             [m.get("id") for m in r.json().get("data", [])])
                    return
            except httpx.HTTPError:
                pass
            if i % 10 == 0:
                log.info("Waiting for LLM server at %s ...", config.LLM_BASE_URL)
            await asyncio.sleep(2)
        raise RuntimeError("LLM server never became ready")

    async def stream(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> AsyncIterator[str]:
        if config.LLM_BACKEND == "mock":
            async for tok in _mock_stream(messages):
                yield tok
            return
        payload = {
            "model": config.LLM_MODEL,
            "messages": messages,
            "stream": True,
            "temperature": config.LLM_TEMPERATURE,
            "max_tokens": max_tokens or config.LLM_MAX_TOKENS,
        }
        async with self.sem, self.client.stream("POST", "/chat/completions", json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode(errors="replace")[:500]
                raise RuntimeError(f"LLM HTTP {resp.status_code}: {body}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                except (KeyError, IndexError, json.JSONDecodeError):
                    continue
                if delta:
                    yield delta

    async def aclose(self) -> None:
        await self.client.aclose()


async def _mock_stream(messages: list[dict[str, str]]) -> AsyncIterator[str]:
    """Deterministic fake LLM for tests: strips fillers from the transcript."""
    import re

    last = messages[-1]["content"]
    m = re.search(r"<transcript>(.*)</transcript>", last, re.S)
    text = m.group(1) if m else last
    text = re.sub(r"\b(um+|uh+|so yeah|like)\b,?\s*", "", text, flags=re.I).strip()
    text = (text[:1].upper() + text[1:]).rstrip(".") + "."
    for word in text.split(" "):
        await asyncio.sleep(0.005)
        yield word + " "
