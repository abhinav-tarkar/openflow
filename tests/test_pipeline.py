"""End-to-end: real Redis + gateway (2 uvicorn procs) + 2 worker processes, mock models."""
from __future__ import annotations

import asyncio
import json
import time
import urllib.request
import uuid

import numpy as np
import pytest
import websockets

from conftest import Stack



@pytest.fixture(scope="module")
def stack():
    s = Stack(MAX_AUDIO_S="20")
    s.start_worker("w1")
    s.start_worker("w2")
    s.wait_workers(2)
    yield s
    s.stop()


def pcm(seconds: float) -> bytes:
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.2 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2").tobytes()


async def utterance(url, audio: bytes, **stop) -> list[dict]:
    async with websockets.connect(url) as ws:
        uid = uuid.uuid4().hex
        await ws.send(json.dumps({"type": "start", "uid": uid}))
        for i in range(0, len(audio), 8000):
            await ws.send(audio[i:i + 8000])
        await ws.send(json.dumps({"type": "stop", "uid": uid, **stop}))
        msgs = []
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), 30))
            assert m.get("uid") == uid
            msgs.append(m)
            if m["type"] in ("done", "error"):
                return msgs


def metrics(stack) -> dict:
    # /metrics is per uvicorn process; good enough for monotonic checks only
    with urllib.request.urlopen(stack.http + "/metrics") as r:
        return dict(line.split(" ") for line in r.read().decode().strip().splitlines())


def test_dictation_roundtrip(stack):
    msgs = asyncio.run(utterance(stack.ws_auth, pcm(2.0), active_app="Slack", selected_text="",
                                 mode="dictate"))
    kinds = [m["type"] for m in msgs]
    assert kinds[0] == "queued" and kinds[1] == "transcript" and kinds[-1] == "done"
    assert "token" in kinds
    done = msgs[-1]
    assert done["text"] == "So this is a test of 2.0 seconds of audio."  # "um" removed by mock LLM
    assert done["transcript"].startswith("um so")
    assert {"stt_ms", "llm_ttft_ms", "llm_ms", "queue_ms"} <= done["timings"].keys()


def test_raw_mode_skips_llm(stack):
    msgs = asyncio.run(utterance(stack.ws_auth, pcm(1.0), mode="raw"))
    assert "token" not in [m["type"] for m in msgs]
    assert msgs[-1]["text"] == msgs[-1]["transcript"]


def test_too_short_audio_returns_empty_without_queueing(stack):
    msgs = asyncio.run(utterance(stack.ws_auth, pcm(0.1)))
    assert msgs == [{"type": "done", "uid": msgs[0]["uid"], "text": "", "transcript": ""}]


def test_too_long_audio_is_rejected(stack):
    msgs = asyncio.run(utterance(stack.ws_auth, pcm(21)))
    assert msgs[-1]["type"] == "error" and "longer than" in msgs[-1]["message"]


def test_auth_is_enforced(stack):
    async def go():
        async with websockets.connect(stack.ws) as ws:
            await ws.recv()
    with pytest.raises((websockets.exceptions.InvalidStatus, websockets.exceptions.ConnectionClosed)):
        asyncio.run(go())


def test_cancel_discards_audio(stack):
    async def go():
        async with websockets.connect(stack.ws_auth) as ws:
            await ws.send(json.dumps({"type": "start", "uid": "a"}))
            await ws.send(pcm(2.0))
            await ws.send(json.dumps({"type": "cancel", "uid": "a"}))
            await ws.send(json.dumps({"type": "start", "uid": "b"}))
            await ws.send(json.dumps({"type": "stop", "uid": "b"}))
            return json.loads(await asyncio.wait_for(ws.recv(), 10))
    m = asyncio.run(go())
    assert m["uid"] == "b" and m["type"] == "done" and m["text"] == ""


def test_many_utterances_on_one_socket_are_routed_by_uid(stack):
    async def go():
        async with websockets.connect(stack.ws_auth) as ws:
            uids = []
            for _ in range(5):
                uid = uuid.uuid4().hex
                uids.append(uid)
                await ws.send(json.dumps({"type": "start", "uid": uid}))
                await ws.send(pcm(1.0))
                await ws.send(json.dumps({"type": "stop", "uid": uid}))
            done = set()
            while len(done) < 5:
                m = json.loads(await asyncio.wait_for(ws.recv(), 20))
                if m["type"] == "done":
                    done.add(m["uid"])
            return set(uids), done
    sent, done = asyncio.run(go())
    assert sent == done


def test_200_concurrent_users(stack):
    async def go():
        t = time.perf_counter()
        res = await asyncio.gather(*(utterance(stack.ws_auth, pcm(3.0), active_app="Gmail")
                                     for _ in range(200)), return_exceptions=True)
        return res, time.perf_counter() - t
    results, wall = asyncio.run(go())
    errors = [r for r in results if isinstance(r, Exception) or r[-1]["type"] != "done"]
    assert not errors, errors[:3]
    assert wall < 30


def test_health_reports_workers(stack):
    with urllib.request.urlopen(stack.http + "/health") as r:
        h = json.load(r)
    assert h["ok"] and h["workers"] == 2 and h["queue_depth"] == 0
