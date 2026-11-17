"""Inference worker: Redis Streams consumer -> dynamic STT batching -> streaming LLM.

Pipeline per worker process
    Redis Stream (consumer group)  --XREADGROUP-->  stt_queue
    stt_loop:   drain queue into a micro-batch (size/time bounded) -> ONE batched Whisper pass
    llm tasks:  one asyncio task per job, streamed from vLLM (continuous batching on the GPU)
    results:    PUBLISH to the gateway's reply channel -> gateway forwards over WebSocket

Horizontal scaling: start more workers (same or different hosts) pointing at the same Redis.
Each job is delivered to exactly one consumer in the group; jobs held by a crashed worker
are re-claimed by a live one (liveness keys + XCLAIM).
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import signal
import socket
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
import redis.asyncio as aioredis
from redis.exceptions import ResponseError

import config
from llm import LLMClient
from prompts import build_messages, postprocess
from stt import STTRequest, create_engine

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("worker")

CONSUMER = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
ALIVE_KEY = "openflow:worker:alive:{}"


@dataclass
class Job:
    msg_id: bytes
    job_id: str
    reply: str
    audio: np.ndarray
    meta: dict
    t_recv: float = field(default_factory=time.time)


class Worker:
    def __init__(self) -> None:
        self.r = aioredis.from_url(config.REDIS_URL, decode_responses=False,
                                   health_check_interval=30)
        self.stt = create_engine()
        self.llm = LLMClient()
        self.tts = None
        if config.ENABLE_TTS:
            from tts import TTSEngine
            self.tts = TTSEngine()
        self.stt_queue: asyncio.Queue[Job] = asyncio.Queue()
        self.inflight = 0
        self.slot_free = asyncio.Event()
        self.slot_free.set()
        self.stopping = False
        self.tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ plumbing
    async def publish(self, job: Job, type_: str, **payload) -> None:
        msg = {"job_id": job.job_id, "type": type_, **payload}
        await self.r.publish(job.reply, json.dumps(msg, ensure_ascii=False))

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)

    def _release(self) -> None:
        self.inflight -= 1
        self.slot_free.set()

    async def _ack(self, job: Job) -> None:
        pipe = self.r.pipeline(transaction=False)
        pipe.xack(config.JOB_STREAM, config.JOB_GROUP, job.msg_id)
        pipe.xdel(config.JOB_STREAM, job.msg_id)
        await pipe.execute()

    @staticmethod
    def _decode(msg_id: bytes, fields: dict[bytes, bytes]) -> Job | None:
        try:
            meta = json.loads(fields[b"meta"])
            pcm = np.frombuffer(fields[b"audio"], dtype=np.int16).astype(np.float32) / 32768.0
            return Job(msg_id, fields[b"job_id"].decode(), fields[b"reply"].decode(), pcm, meta)
        except Exception:  # malformed entry
            log.exception("Bad job %s", msg_id)
            return None

    # ------------------------------------------------------------------ loops
    async def ensure_group(self) -> None:
        try:
            await self.r.xgroup_create(config.JOB_STREAM, config.JOB_GROUP, id="0", mkstream=True)
        except ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    async def heartbeat_loop(self) -> None:
        while not self.stopping:
            await self.r.set(ALIVE_KEY.format(CONSUMER), self.inflight, ex=10)
            await asyncio.sleep(3)

    async def reader_loop(self) -> None:
        while not self.stopping:
            free = config.WORKER_MAX_INFLIGHT - self.inflight
            if free <= 0:
                self.slot_free.clear()
                await self.slot_free.wait()
                continue
            resp = await self.r.xreadgroup(config.JOB_GROUP, CONSUMER, {config.JOB_STREAM: ">"},
                                           count=min(free, 64), block=1000)
            for _, entries in resp or []:
                await self._enqueue(entries)

    async def _enqueue(self, entries) -> None:
        for msg_id, fields in entries:
            if not fields:  # deleted entry delivered via claim
                await self.r.xack(config.JOB_STREAM, config.JOB_GROUP, msg_id)
                continue
            job = self._decode(msg_id, fields)
            if job is None:
                await self.r.xack(config.JOB_STREAM, config.JOB_GROUP, msg_id)
                continue
            self.inflight += 1
            await self.stt_queue.put(job)

    async def reclaim_loop(self) -> None:
        """Take over jobs held by consumers whose heartbeat expired (crashed workers)."""
        while not self.stopping:
            await asyncio.sleep(5)
            try:
                pending = await self.r.xpending_range(config.JOB_STREAM, config.JOB_GROUP,
                                                      min="-", max="+", count=200)
                dead: dict[str, list[bytes]] = {}
                alive_cache: dict[str, bool] = {}
                for p in pending:
                    consumer = p["consumer"].decode() if isinstance(p["consumer"], bytes) else p["consumer"]
                    if consumer == CONSUMER:
                        continue
                    if consumer not in alive_cache:
                        alive_cache[consumer] = bool(await self.r.exists(ALIVE_KEY.format(consumer)))
                    if not alive_cache[consumer]:
                        dead.setdefault(consumer, []).append(p["message_id"])
                for consumer, ids in dead.items():
                    claimed = await self.r.xclaim(config.JOB_STREAM, config.JOB_GROUP, CONSUMER,
                                                  min_idle_time=3000, message_ids=ids)
                    log.warning("Reclaimed %d jobs from dead worker %s", len(claimed), consumer)
                    await self._enqueue(claimed)
                    await self.r.xgroup_delconsumer(config.JOB_STREAM, config.JOB_GROUP, consumer)
            except Exception:
                log.exception("reclaim loop error")

    async def stt_loop(self) -> None:
        """Dynamic batching: while the GPU is busy, new jobs pile up and form the next batch."""
        window = config.STT_BATCH_WINDOW_MS / 1000
        max_jobs = max(1, config.STT_BATCH_SIZE)
        while not self.stopping:
            first = await self.stt_queue.get()
            batch = [first]
            deadline = time.monotonic() + window
            while len(batch) < max_jobs:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.stt_queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            # drop stale jobs (client already timed out)
            live: list[Job] = []
            for job in batch:
                if time.time() - job.meta.get("enqueued_at", job.t_recv) > config.JOB_TTL_S:
                    await self.publish(job, "error", message="job expired in queue")
                    await self._ack(job)
                    self._release()
                else:
                    live.append(job)
            if not live:
                continue
            t0 = time.perf_counter()
            try:
                texts = await self.stt.transcribe_batch(
                    [STTRequest(j.audio, j.meta.get("language")) for j in live])
            except Exception as e:
                log.exception("STT batch failed")
                for job in live:
                    await self.publish(job, "error", message=f"stt failed: {e}")
                    await self._ack(job)
                    self._release()
                continue
            stt_ms = (time.perf_counter() - t0) * 1000
            audio_s = sum(j.audio.shape[0] for j in live) / config.SAMPLE_RATE
            log.info("STT batch=%d audio=%.1fs took %.0fms (%.0fx realtime)",
                     len(live), audio_s, stt_ms, audio_s / max(stt_ms / 1000, 1e-6))
            for job, text in zip(live, texts, strict=True):
                self._spawn(self.finish_job(job, text, stt_ms))

    async def finish_job(self, job: Job, transcript: str, stt_ms: float) -> None:
        try:
            await self.publish(job, "transcript", text=transcript)
            mode = job.meta.get("mode", "dictate")
            if not transcript.strip():
                await self.publish(job, "done", text="", transcript="", timings={"stt_ms": stt_ms})
                return
            if mode == "raw":  # dictation without LLM clean-up
                await self.publish(job, "done", text=transcript, transcript=transcript,
                                   timings={"stt_ms": stt_ms})
                return
            messages = build_messages(transcript, job.meta.get("active_app", ""),
                                      job.meta.get("selected_text", ""), mode,
                                      config.MAX_SELECTED_CHARS)
            t0 = time.perf_counter()
            first_token_ms = None
            parts: list[str] = []
            max_tokens = 200 if mode == "conversation" else None
            async for tok in self.llm.stream(messages, max_tokens=max_tokens):
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t0) * 1000
                parts.append(tok)
                await self.publish(job, "token", text=tok)
            final = postprocess("".join(parts), transcript)
            timings = {"stt_ms": round(stt_ms), "llm_ttft_ms": round(first_token_ms or 0),
                       "llm_ms": round((time.perf_counter() - t0) * 1000),
                       "queue_ms": round((job.t_recv - job.meta.get("enqueued_at", job.t_recv)) * 1000)}
            if mode == "conversation" and self.tts is not None and final:
                wav, sr = await self.tts.synthesize(final)
                await self.publish(job, "tts", audio_b64=base64.b64encode(wav).decode(), sample_rate=sr)
            await self.publish(job, "done", text=final, transcript=transcript, timings=timings)
        except Exception as e:
            log.exception("job %s failed", job.job_id)
            await self.publish(job, "error", message=str(e)[:300])
        finally:
            await self._ack(job)
            self._release()

    # ------------------------------------------------------------------ main
    async def run(self) -> None:
        await self.ensure_group()
        await self.llm.wait_ready()
        log.info("Worker %s consuming %s (group %s)", CONSUMER, config.JOB_STREAM, config.JOB_GROUP)
        loops = [self.heartbeat_loop(), self.reader_loop(), self.reclaim_loop(), self.stt_loop()]
        runners = [asyncio.create_task(c) for c in loops]
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:  # Windows
                pass
        await stop.wait()
        log.info("Shutting down: draining %d in-flight jobs", self.inflight)
        self.stopping = True
        for t in runners:
            t.cancel()
        if self.tasks:
            await asyncio.wait(self.tasks, timeout=30)
        await self.r.delete(ALIVE_KEY.format(CONSUMER))
        await self.llm.aclose()
        await self.r.aclose()


if __name__ == "__main__":
    asyncio.run(Worker().run())
