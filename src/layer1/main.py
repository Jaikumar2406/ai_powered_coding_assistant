from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys

from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from src.graph.main_graph import build_agent_graph
from src.layer1.database import Database
from src.layer1.tts_client import TTSClient


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


async def tts_worker(queue: asyncio.Queue, tts: TTSClient) -> None:
    while True:
        sentence = await queue.get()
        if sentence is None:
            queue.task_done()
            break
        await tts.speak_async(sentence)
        queue.task_done()


async def handle_turn(
    db: Database,
    tts: TTSClient | None,
    session: str,
    text: str,
) -> None:
    history = db.get_history(session)
    db.save_message(session, "user", text)

    memory_context = ""
    if history:
        memory_context = "\n".join(
            f"{m['role']}: {m['content']}" for m in history[-10:]
        )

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
        "image_bytes": None,
        "image_mime_type": "image/png",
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

    queue: asyncio.Queue = asyncio.Queue()
    tts_task = None
    if tts:
        tts_task = asyncio.create_task(tts_worker(queue, tts))

    full_response = ""
    print(f"[{session}] Assistant: ", end="", flush=True)
    for sentence in sentences:
        full_response += sentence + " "
        print(sentence, end=" ", flush=True)
        if tts:
            await queue.put(sentence)

    print()
    db.save_message(session, "assistant", full_response.strip())

    if tts_task:
        await queue.put(None)
        await tts_task


async def main_async(args: argparse.Namespace) -> None:
    db = Database()
    tts = TTSClient(voice=args.voice) if not args.no_tts else None

    try:
        if args.text:
            await handle_turn(db, tts, args.session, args.text)
            return

        print(f"Interactive mode [session: {args.session}]. Type 'exit' to quit.\n")
        while True:
            text = input("You: ").strip()
            if text.lower() in ("exit", "quit", "bye"):
                print("Goodbye!")
                break
            if not text:
                continue
            await handle_turn(db, tts, args.session, text)
    finally:
        db.close()


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Multi-agent voice assistant with supervision graph"
    )
    parser.add_argument("text", nargs="?", help="Single prompt (omit for interactive mode)")
    parser.add_argument("--voice", default="en-US-JennyNeural", help="Edge TTS voice name")
    parser.add_argument("--session", default="default", help="Conversation session ID")
    parser.add_argument("--no-tts", action="store_true", help="Disable text-to-speech")

    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
