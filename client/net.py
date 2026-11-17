"""Persistent, auto-reconnecting WebSocket link to the gateway (runs its own asyncio loop)."""
from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable
from urllib.parse import urlencode

import websockets


class NetClient:
    def __init__(self, url: str, token: str, on_message: Callable[[dict], None],
                 on_status: Callable[[bool], None] = lambda ok: None) -> None:
        self.url = url + (("&" if "?" in url else "?") + urlencode({"token": token}) if token else "")
        self.on_message, self.on_status = on_message, on_status
        self.loop = asyncio.new_event_loop()
        self.connected = False
        self._queue: asyncio.Queue | None = None
        self._ready = threading.Event()
        threading.Thread(target=self._thread, daemon=True, name="net").start()
        self._ready.wait(5)

    # -------------------------------------------------- thread-safe API
    def send_json(self, obj: dict) -> None:
        self.loop.call_soon_threadsafe(self._queue.put_nowait, json.dumps(obj))

    def send_bytes(self, data: bytes) -> None:
        self.loop.call_soon_threadsafe(self._queue.put_nowait, data)

    # -------------------------------------------------- loop
    def _thread(self) -> None:
        asyncio.set_event_loop(self.loop)
        self._queue = asyncio.Queue()
        self._ready.set()
        self.loop.run_until_complete(self._run())

    async def _run(self) -> None:
        backoff = 0.5
        while True:
            try:
                async with websockets.connect(self.url, max_size=32 * 1024 * 1024,
                                              ping_interval=20, ping_timeout=20,
                                              open_timeout=10) as ws:
                    self.connected, backoff = True, 0.5
                    self.on_status(True)
                    sender = asyncio.create_task(self._sender(ws))
                    try:
                        async for raw in ws:
                            if isinstance(raw, str):
                                try:
                                    self.on_message(json.loads(raw))
                                except Exception as e:  # never kill the socket on a UI bug
                                    print(f"[net] handler error: {e}")
                    finally:
                        sender.cancel()
            except Exception as e:
                if self.connected:
                    print(f"[net] disconnected: {e}")
                    self.on_message({"type": "error", "message": "connection lost"})
                else:
                    print(f"[net] cannot reach {self.url.split('?')[0]}: {e}")
            self.connected = False
            self.on_status(False)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 10)

    async def _sender(self, ws) -> None:
        while True:
            item = await self._queue.get()
            await ws.send(item)
