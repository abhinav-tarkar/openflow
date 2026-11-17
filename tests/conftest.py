"""Shared fixtures. Backend tests spin up real processes: a Redis/Valkey server, the
FastAPI gateway (uvicorn) and worker processes running the mock STT/LLM engines."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
CLIENT = ROOT / "client"
for p in (BACKEND, CLIENT):
    sys.path.insert(0, str(p))

TOKEN = "test-token"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def redis_binary() -> str | None:
    return shutil.which("redis-server") or shutil.which("valkey-server")


class Stack:
    """Starts and tears down backend processes for one test module."""

    def __init__(self, **gateway_env: str) -> None:
        binary = redis_binary()
        if not binary:
            pytest.skip("redis-server / valkey-server not installed")
        self.procs: dict[str, subprocess.Popen] = {}
        self.redis_port, self.http_port = free_port(), free_port()
        self.redis_url = f"redis://127.0.0.1:{self.redis_port}/0"
        self.procs["redis"] = subprocess.Popen(
            [binary, "--port", str(self.redis_port), "--save", "", "--appendonly", "no"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._wait_redis()
        env = {"API_TOKEN": TOKEN, **gateway_env}
        self.procs["gateway"] = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "server:app", "--port", str(self.http_port),
             "--workers", "2", "--log-level", "warning"],
            cwd=BACKEND, env=self.env(**env))
        self._wait_http()
        self.ws = f"ws://127.0.0.1:{self.http_port}/ws"
        self.ws_auth = f"{self.ws}?token={TOKEN}"
        self.http = f"http://127.0.0.1:{self.http_port}"

    def env(self, **extra: str) -> dict:
        return {**os.environ, "REDIS_URL": self.redis_url, "STT_BACKEND": "mock",
                "LLM_BACKEND": "mock", "LOG_LEVEL": "WARNING", **extra}

    def start_worker(self, name: str, **env: str) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "worker.py"], cwd=BACKEND, env=self.env(**env))
        self.procs[name] = proc
        return proc

    def wait_workers(self, n: int, timeout: float = 20) -> None:
        import json

        deadline = time.time() + timeout
        while time.time() < deadline:
            with urllib.request.urlopen(self.http + "/health") as r:
                if json.load(r)["workers"] >= n:
                    return
            time.sleep(0.2)
        raise TimeoutError(f"{n} workers never registered")

    def _wait_redis(self) -> None:
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", self.redis_port), 0.2):
                    return
            except OSError:
                time.sleep(0.05)
        raise TimeoutError("redis did not start")

    def _wait_http(self) -> None:
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.http_port}/health", timeout=1)
                return
            except Exception:
                time.sleep(0.1)
        raise TimeoutError("gateway did not start")

    def stop(self) -> None:
        for p in reversed(list(self.procs.values())):
            if p.poll() is None:
                p.terminate()
        for p in self.procs.values():
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
