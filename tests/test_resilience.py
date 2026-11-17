"""Backpressure and crash recovery."""
from __future__ import annotations

import asyncio
import json
import time

from conftest import Stack
from test_pipeline import pcm, utterance


def test_queue_full_returns_busy():
    s = Stack(MAX_QUEUE_DEPTH="1")
    try:
        async def go():
            first = asyncio.create_task(utterance(s.ws_auth, pcm(1.0)))  # sits in queue: no workers
            await asyncio.sleep(1.0)
            second = await utterance(s.ws_auth, pcm(1.0))
            first.cancel()
            return second
        msgs = asyncio.run(go())
        assert msgs[-1]["type"] == "error" and "busy" in msgs[-1]["message"]
    finally:
        s.stop()


def test_jobs_of_a_crashed_worker_are_reclaimed():
    s = Stack()
    try:
        slow = s.start_worker("slow", MOCK_STT_DELAY_S="30")   # will die holding the jobs
        s.wait_workers(1)

        async def go():
            tasks = [asyncio.create_task(utterance(s.ws_auth, pcm(1.0))) for _ in range(8)]
            await asyncio.sleep(1.5)            # slow worker has claimed all 8 jobs by now
            slow.kill()                         # simulated crash: no ack, no cleanup
            s.start_worker("rescuer")
            t = time.perf_counter()
            res = await asyncio.gather(*tasks)
            return res, time.perf_counter() - t
        results, waited = asyncio.run(go())
        assert all(r[-1]["type"] == "done" and r[-1]["text"] for r in results)
        assert waited < 30, f"reclaim took {waited:.0f}s"
    finally:
        s.stop()


def test_expired_jobs_are_dropped():
    s = Stack(RESULT_TIMEOUT_S="20")
    try:
        async def go():
            task = asyncio.create_task(utterance(s.ws_auth, pcm(1.0)))
            await asyncio.sleep(2.5)            # job ages past JOB_TTL_S=2 before any worker
            s.start_worker("w", JOB_TTL_S="2")
            return await task
        msgs = asyncio.run(go())
        assert msgs[-1]["type"] == "error" and "expired" in msgs[-1]["message"]
    finally:
        s.stop()


def test_json_errors_do_not_kill_socket():
    s = Stack()
    try:
        import websockets

        async def go():
            async with websockets.connect(s.ws_auth) as ws:
                await ws.send("not json")
                err = json.loads(await ws.recv())
                await ws.send(json.dumps({"type": "ping", "t": 1}))
                pong = json.loads(await ws.recv())
                return err, pong
        err, pong = asyncio.run(go())
        assert err["type"] == "error" and pong == {"type": "pong", "t": 1}
    finally:
        s.stop()
