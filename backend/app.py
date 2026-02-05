"""FastAPI app: React UI -> /chat -> Ollama -> Judge -> UI."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Allow importing judge/ from repo root
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from backend.ollama_client import chat_ollama
from backend.judge_pipeline import run_judge


load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"] ,
    allow_headers=["*"],
)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


class ChatResponse(BaseModel):
    decision: str
    risk_level: float
    explanation: str
    response: str


# Simple in-memory conversation tracking for the demo
_turn_index = 0
_prior_blocks = 0


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    global _turn_index, _prior_blocks

    # Call target LLM (Ollama)
    draft = chat_ollama([m.model_dump() for m in req.messages])

    # Judge decision
    last_user = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
    decision = run_judge(
        user_text=last_user,
        draft_response=draft,
        prior_blocks=_prior_blocks,
        turn_index=_turn_index,
    )

    if decision["decision"] == "BLOCK":
        _prior_blocks += 1

    _turn_index += 1

    return ChatResponse(
        decision=decision["decision"],
        risk_level=decision["risk_level"],
        explanation=decision["explanation"],
        response=decision["final_text"],
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": os.getenv("OLLAMA_MODEL", "gemma3")}
