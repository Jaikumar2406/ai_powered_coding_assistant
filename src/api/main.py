import asyncio
import base64
import json
import logging
import os
import re
import sys
import time

from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
logger.info("API logger initialized")
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

load_dotenv()

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from src.graph.main_graph import build_agent_graph
from src.layer1.database import Database
from src.layer1.tts_client import TTSClient

AUDIO_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

db = Database()
tts = TTSClient()

latest_frames: dict[str, bytes] = {}

app = FastAPI(title="Voice Assistant API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    text: str
    session: str = "default"


class ScreenFrameRequest(BaseModel):
    session_id: str
    image: str  # base64-encoded JPEG


class HistoryResponse(BaseModel):
    session: str
    messages: list[dict[str, str]]


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


@app.post("/screen-frame")
async def receive_screen_frame(req: ScreenFrameRequest):
    try:
        image_bytes = base64.b64decode(req.image)
        latest_frames[req.session_id] = image_bytes
        logger.info("Screen frame received — session: %s | size: %d bytes", req.session_id, len(image_bytes))
        return {"status": "ok", "bytes": len(image_bytes)}
    except Exception as e:
        logger.error("Failed to decode screen frame: %s", e)
        raise HTTPException(status_code=400, detail=str(e))


async def generate_sse_events(session: str, text: str):
    history = db.get_history(session)
    db.save_message(session, "user", text)

    memory_context = ""
    if history:
        memory_context = "\n".join(
            f"{m['role']}: {m['content']}" for m in history[-10:]
        )

    frame = latest_frames.get(session)
    logger.info("Chat request — session: %s | text: %s | frame available: %s | frame size: %s",
                 session, text, bool(frame), len(frame) if frame else 0)
    initial_state: dict = {
        "query": text,
        "selected_agent": None,
        "supervisor_confidence": 0.0,
        "supervisor_context": "",
        "intent": "",
        "pipeline": [],
        "pipeline_index": 0,
        "missing_information": [],
        "image_path": None,
        "image_bytes": frame,
        "image_mime_type": "image/jpeg" if frame else "image/png",
        "observations": None,
        "reasoning_steps": [],
        "conclusion": "",
        "reasoning_confidence": 0.0,
        "plan": [],
        "current_step_index": 0,
        "execution_results": [],
        "execution_summary": "",
        "plan_steps": [],
        "memory_context": memory_context,
        "action_result": "",
        "tutor_explanation": "",
        "verification_result": "",
        "verification_confidence": 0.0,
        "error": None,
    }

    graph = build_agent_graph()
    final_state = await asyncio.to_thread(graph.invoke, initial_state)

    response = (
        final_state.get("action_result")
        or final_state.get("tutor_explanation")
        or "I processed your request."
    )

    sentences = _split_sentences(response)
    full_response = ""

    for sentence in sentences:
        full_response += sentence + " "

        ts = int(time.time() * 1000)
        safe = re.sub(r"\W+", "_", sentence[:40])
        audio_name = f"{session}_{ts}_{safe}.mp3"
        audio_path = os.path.join(AUDIO_DIR, audio_name)
        await tts.save_audio(sentence, audio_path)

        yield {
            "type": "sentence",
            "content": sentence,
            "audio_url": f"/audio/{audio_name}",
        }

    db.save_message(session, "assistant", full_response.strip())
    yield {"type": "done", "content": full_response.strip()}


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    async def event_stream():
        async for event in generate_sse_events(req.session, req.text):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/audio/{filename}")
async def get_audio(filename: str):
    path = os.path.join(AUDIO_DIR, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(path, media_type="audio/mpeg")


@app.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str):
    messages = db.get_history(session_id)
    return HistoryResponse(session=session_id, messages=messages)


@app.delete("/history/{session_id}")
async def clear_history(session_id: str):
    conn = db.conn
    with conn.cursor() as cur:
        cur.execute("DELETE FROM conversations WHERE session_id = %s", (session_id,))
        conn.commit()
    return {"session": session_id, "status": "cleared"}


@app.get("/health")
async def health():
    return {"status": "ok"}
