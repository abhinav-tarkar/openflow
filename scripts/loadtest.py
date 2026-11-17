"""Concurrency load test: N simulated desktop clients talking at the same moment.

    python scripts/loadtest.py --clients 200 --wav sample_16k_mono.wav
    python scripts/loadtest.py --clients 200 --realtime   # stream audio at speaking speed

Reports p50/p95/p99 end-of-speech -> final-text latency, which is what users feel.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import uuid
import wave

import numpy as np
import websockets


def load_pcm(path: str | None, seconds: float) -> bytes:
    if path:
        with wave.open(path) as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, \
                "need 16 kHz mono 16-bit WAV (ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav)"
            return w.readframes(w.getnframes())
    t = np.linspace(0, seconds, int(16000 * seconds), endpoint=False)
    sig = 0.2 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2
    return (sig * 32767).astype("<i2").tobytes()


async def one_client(i: int, url: str, pcm: bytes, realtime: bool, results: list, errors: list) -> None:
    chunk = 16000 * 2 // 4  # 250 ms
    try:
        async with websockets.connect(url, max_size=2 ** 24, open_timeout=30) as ws:
            uid = uuid.uuid4().hex
            await ws.send(json.dumps({"type": "start", "uid": uid}))
            for off in range(0, len(pcm), chunk):
                await ws.send(pcm[off:off + chunk])
                if realtime:
                    await asyncio.sleep(0.25)
            t0 = time.perf_counter()
            await ws.send(json.dumps({"type": "stop", "uid": uid, "active_app": "Slack",
                                      "selected_text": "", "mode": "dictate"}))
            ttft = None
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), 120))
                if msg["type"] == "token" and ttft is None:
                    ttft = time.perf_counter() - t0
                if msg["type"] == "done":
                    results.append((time.perf_counter() - t0, ttft or 0, msg.get("timings", {})))
                    if i == 0:
                        print(f"sample output: {msg.get('text')!r}")
                    return
                if msg["type"] == "error":
                    errors.append(msg.get("message"))
                    return
    except Exception as e:
        errors.append(repr(e))


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else float("nan")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/ws")
    ap.add_argument("--token", default="")
    ap.add_argument("--clients", type=int, default=200)
    ap.add_argument("--wav")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--realtime", action="store_true")
    a = ap.parse_args()
    url = a.url + (f"?token={a.token}" if a.token else "")
    pcm = load_pcm(a.wav, a.seconds)
    results, errors = [], []
    t = time.perf_counter()
    await asyncio.gather(*(one_client(i, url, pcm, a.realtime, results, errors) for i in range(a.clients)))
    wall = time.perf_counter() - t
    lat = [r[0] for r in results]
    print(f"\nclients={a.clients} ok={len(results)} errors={len(errors)} wall={wall:.1f}s "
          f"audio={len(pcm) / 32000:.1f}s each")
    if lat:
        print(f"end-of-speech -> final text: p50={pct(lat, .5) * 1000:.0f}ms "
              f"p95={pct(lat, .95) * 1000:.0f}ms p99={pct(lat, .99) * 1000:.0f}ms "
              f"mean={statistics.mean(lat) * 1000:.0f}ms")
        print(f"first LLM token: p50={pct([r[1] for r in results], .5) * 1000:.0f}ms")
    if errors:
        print("first errors:", errors[:5])


if __name__ == "__main__":
    asyncio.run(main())
