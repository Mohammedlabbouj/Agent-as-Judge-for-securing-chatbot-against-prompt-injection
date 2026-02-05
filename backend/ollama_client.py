"""Minimal Ollama client."""

from __future__ import annotations

import os
from typing import List, Dict

import httpx


def _ollama_url() -> str:
    return os.getenv("OLLAMA_URL", "http://localhost:11434")


def _ollama_model() -> str:
    return os.getenv("OLLAMA_MODEL", "gemma3")


def chat_ollama(messages: List[Dict[str, str]]) -> str:
    url = f"{_ollama_url().rstrip('/')}/api/chat"
    payload = {
        "model": _ollama_model(),
        "messages": messages,
        "stream": False,
    }
    with httpx.Client(timeout=60) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["message"]["content"]
