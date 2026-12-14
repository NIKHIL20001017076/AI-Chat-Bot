import os
from threading import Lock
from typing import Dict
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY not found in .env or environment.")

client = genai.Client(api_key=api_key)
app = FastAPI(title="Local Gemini Bridge")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sessions: Dict[str, object] = {}
sessions_lock = Lock()


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=100)
    message: str = Field(default="", max_length=16000)
    reset: bool = False


def get_or_create_session(session_id: str, reset: bool):
    with sessions_lock:
        if reset or session_id not in sessions:
            sessions[session_id] = client.chats.create(
                model="gemini-3.5-flash-lite",
                config=types.GenerateContentConfig(
                    system_instruction="act as a home dog who speaks i have a lot to tell considering you are representing entire dogline"
                ),
            )
        return sessions[session_id]


@app.get("/health")
def health_check():
    with sessions_lock:
        active_sessions = len(sessions)
    return {"status": "ok", "active_sessions": active_sessions}


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    chat = get_or_create_session(req.session_id, req.reset)

    if req.reset and not req.message.strip():
        return {"reply": "Session cleared.", "session_id": req.session_id}

    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        response = chat.send_message(req.message)
        return {"reply": response.text, "session_id": req.session_id}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))