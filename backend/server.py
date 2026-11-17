"""WebSocket gateway: ingests VAD-filtered audio bursts, enqueues jobs, streams results back.

Wire protocol (one WebSocket per desktop client, many utterances per socket):
  client -> {"type":"start","uid":"..."}                       begin an utterance
  client -> <binary PCM16 LE mono 16 kHz frames>               speech-only audio (client-side VAD)
  client -> {"type":"stop","uid":"...","active_app":"...","selected_text":"...",
             "mode":"dictate|raw|conversation","language":null} finish + submit
  client -> {"type":"cancel","uid":"..."} | {"type":"ping"}
  server -> {"type":"queued"|"transcript"|"token"|"tts"|"done"|"error", "uid":"...", ...}

The gateway is stateless apart from open sockets: it can run with many uvicorn workers
and many replicas behind a load balancer. Each process subscribes to its own Redis reply
channel, so results always come back to the process holding the socket.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

import config

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("gateway")

GATEWAY_ID = f"openflow:reply:{uuid.uuid4().hex}"
BYTES_PER_S = config.SAMPLE_RATE * 2


class Dispatcher:
    """One Redis subscription per gateway process; routes results to per-job queues."""

    def __init__(self, r: aioredis.Redis) -> None:
        self.r = r
        self.queues: dict[str, asyncio.Queue] = {}
        self.task: asyncio.Task | None = None

    async def start(self) -> None:
        self.pubsub = self.r.pubsub(ignore_subscribe_messages=True)
        await self.pubsub.subscribe(GATEWAY_ID)
        self.task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        while True:
            try:
                msg = await self.pubsub.get_message(timeout=1.0)
                if msg is None:
                    continue
                data = json.loads(msg["data"])
                q = self.queues.get(data.get("job_id"))
                if q is not None:
                    q.put_nowait(data)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("dispatcher error")
                await asyncio.sleep(0.5)

    def register(self, job_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self.queues[job_id] = q
        return q

    def unregister(self, job_id: str) -> None:
        self.queues.pop(job_id, None)

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
        await self.pubsub.aclose()


class Stats:
    connections = 0
    jobs_submitted = 0
    jobs_done = 0
    jobs_failed = 0
    rejected_busy = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.redis = aioredis.from_url(config.REDIS_URL, decode_responses=False,
                                        max_connections=512, health_check_interval=30)
    await app.state.redis.ping()
    app.state.dispatcher = Dispatcher(app.state.redis)
    await app.state.dispatcher.start()
    log.info("Gateway up; reply channel %s; auth %s", GATEWAY_ID, "on" if config.API_TOKEN else "OFF")
    yield
    await app.state.dispatcher.stop()
    await app.state.redis.aclose()


app = FastAPI(title="OpenFlow gateway", lifespan=lifespan)


@app.get("/health")
async def health():
    r: aioredis.Redis = app.state.redis
    depth = await r.xlen(config.JOB_STREAM)
    workers = [k async for k in r.scan_iter(match="openflow:worker:alive:*", count=100)]
    return {"ok": True, "queue_depth": depth, "workers": len(workers),
            "connections": Stats.connections}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    depth = await app.state.redis.xlen(config.JOB_STREAM)
    return (f"openflow_connections {Stats.connections}\n"
            f"openflow_jobs_submitted_total {Stats.jobs_submitted}\n"
            f"openflow_jobs_done_total {Stats.jobs_done}\n"
            f"openflow_jobs_failed_total {Stats.jobs_failed}\n"
            f"openflow_rejected_busy_total {Stats.rejected_busy}\n"
            f"openflow_queue_depth {depth}\n")


class Connection:
    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.lock = asyncio.Lock()
        self.uid: str | None = None
        self.buf = bytearray()
        self.too_long = False
        self.tasks: set[asyncio.Task] = set()

    async def send(self, msg: dict) -> None:
        async with self.lock:
            await self.ws.send_text(json.dumps(msg, ensure_ascii=False))


async def _forward(conn: Connection, uid: str, job_id: str, q: asyncio.Queue) -> None:
    dispatcher: Dispatcher = app.state.dispatcher
    deadline = time.monotonic() + config.RESULT_TIMEOUT_S
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError
            msg = await asyncio.wait_for(q.get(), remaining)
            msg.pop("job_id", None)
            msg["uid"] = uid
            await conn.send(msg)
            if msg["type"] in ("done", "error"):
                if msg["type"] == "done":
                    Stats.jobs_done += 1
                else:
                    Stats.jobs_failed += 1
                return
    except asyncio.TimeoutError:
        Stats.jobs_failed += 1
        await conn.send({"type": "error", "uid": uid, "message": "timed out waiting for result"})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        dispatcher.unregister(job_id)


async def _submit(conn: Connection, msg: dict) -> None:
    uid = msg.get("uid") or conn.uid or uuid.uuid4().hex
    audio = bytes(conn.buf)
    conn.buf.clear()
    conn.uid = None
    if conn.too_long:
        conn.too_long = False
        await conn.send({"type": "error", "uid": uid,
                         "message": f"utterance longer than {config.MAX_AUDIO_S:.0f}s"})
        return
    if len(audio) < config.MIN_AUDIO_S * BYTES_PER_S:
        await conn.send({"type": "done", "uid": uid, "text": "", "transcript": ""})
        return
    r: aioredis.Redis = app.state.redis
    if await r.xlen(config.JOB_STREAM) >= config.MAX_QUEUE_DEPTH:
        Stats.rejected_busy += 1
        await conn.send({"type": "error", "uid": uid, "message": "server busy, try again"})
        return
    mode = msg.get("mode", "dictate")
    if mode not in ("dictate", "raw", "conversation"):
        mode = "dictate"
    meta = {
        "active_app": str(msg.get("active_app", ""))[:200],
        "selected_text": str(msg.get("selected_text", ""))[: config.MAX_SELECTED_CHARS],
        "mode": mode,
        "language": msg.get("language") or None,
        "enqueued_at": time.time(),
    }
    job_id = uuid.uuid4().hex
    q = app.state.dispatcher.register(job_id)  # register BEFORE enqueue: no lost results
    await r.xadd(config.JOB_STREAM, {"job_id": job_id, "reply": GATEWAY_ID,
                                     "audio": audio, "meta": json.dumps(meta)})
    Stats.jobs_submitted += 1
    await conn.send({"type": "queued", "uid": uid, "audio_s": round(len(audio) / BYTES_PER_S, 2)})
    t = asyncio.create_task(_forward(conn, uid, job_id, q))
    conn.tasks.add(t)
    t.add_done_callback(conn.tasks.discard)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    token = ws.query_params.get("token", "") or ws.headers.get("x-api-token", "")
    if config.API_TOKEN and not secrets.compare_digest(token, config.API_TOKEN):
        await ws.close(code=1008)
        return
    await ws.accept()
    conn = Connection(ws)
    Stats.connections += 1
    max_bytes = int(config.MAX_AUDIO_S * BYTES_PER_S)
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            data = message.get("bytes")
            if data:
                if len(conn.buf) + len(data) > max_bytes:
                    conn.too_long = True
                else:
                    conn.buf.extend(data)
                continue
            text = message.get("text")
            if not text:
                continue
            try:
                msg = json.loads(text)
            except json.JSONDecodeError:
                await conn.send({"type": "error", "message": "invalid json"})
                continue
            kind = msg.get("type")
            if kind == "start":
                conn.uid = msg.get("uid") or uuid.uuid4().hex
                conn.buf.clear()
                conn.too_long = False
            elif kind == "stop":
                await _submit(conn, msg)
            elif kind == "cancel":
                conn.buf.clear()
                conn.uid = None
            elif kind == "ping":
                await conn.send({"type": "pong", "t": msg.get("t")})
    except WebSocketDisconnect:
        pass
    finally:
        Stats.connections -= 1
        for t in list(conn.tasks):
            t.cancel()
