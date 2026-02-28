import json
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from app.config import settings
from app.ingestion import ingest_directory, start_watcher
from app.rag_pipeline import run_pipeline
from app.vector_store import vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_observer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: ingest existing docs + start file watcher. Shutdown: stop watcher."""
    global _observer
    logger.info("Startup: scanning documents directory for initial ingestion...")
    try:
        n = ingest_directory(settings.documents_dir)
        logger.info(f"Startup ingestion complete: {n} chunks indexed")
    except Exception as e:
        logger.error(f"Startup ingestion error: {e}")

    _observer = start_watcher(settings.documents_dir)
    yield

    # Shutdown
    if _observer:
        _observer.stop()
        _observer.join()
        logger.info("File watcher stopped.")


app = FastAPI(
    title="Voice RAG API (Urdu)",
    description="Real-time Urdu voice-powered RAG with FAISS + Gemini",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
#  REST Endpoints
# ──────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "total_chunks": vector_store.total_chunks,
        "indexed_files": len(vector_store.hashes),
    }


@app.post("/ingest")
async def trigger_ingest():
    """Manually trigger re-ingestion of all documents."""
    try:
        n = ingest_directory(settings.documents_dir)
        return {"message": f"Ingestion complete: {n} new chunks added"}
    except Exception as e:
        logger.error(f"Manual ingestion error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


# ──────────────────────────────────────────────
#  WebSocket Endpoint
# ──────────────────────────────────────────────

@app.websocket("/ws/query")
async def websocket_query(websocket: WebSocket):
    """
    WebSocket protocol:
    - Client sends JSON: {"type": "audio_chunk", "data": <base64-encoded bytes>}
    - Client sends JSON: {"type": "end"}  → triggers pipeline
    - Server responds with JSON: {"type": "result", "transcript": ..., "answer": ..., "sources": [...]}
    - Or: {"type": "error", "message": ...}
    """
    await websocket.accept()
    logger.info("WebSocket client connected")
    audio_buffer = bytearray()

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type")

            if msg_type == "audio_chunk":
                import base64
                chunk_data = base64.b64decode(msg["data"])
                audio_buffer.extend(chunk_data)
                await websocket.send_text(
                    json.dumps({"type": "ack", "buffered_bytes": len(audio_buffer)})
                )

            elif msg_type == "end":
                if not audio_buffer:
                    await websocket.send_text(
                        json.dumps({"type": "error", "message": "No audio received."})
                    )
                    audio_buffer = bytearray()
                    continue

                await websocket.send_text(
                    json.dumps({"type": "status", "message": "Processing audio..."})
                )

                result = await run_pipeline(bytes(audio_buffer))
                audio_buffer = bytearray()

                await websocket.send_text(
                    json.dumps({
                        "type": "result",
                        "transcript": result["transcript"],
                        "answer": result["answer"],
                        "sources": result["sources"],
                        "chunks_found": result["chunks_found"],
                    })
                )

            elif msg_type == "text_query":
                # Direct text query — skip Whisper, use the transcript from on-device STT
                transcript = msg.get("transcript", "").strip()
                if not transcript:
                    await websocket.send_text(
                        json.dumps({"type": "error", "message": "No transcript provided."})
                    )
                    continue

                await websocket.send_text(
                    json.dumps({"type": "status", "message": "Processing query..."})
                )

                # Retrieve + answer (skip Whisper + embedding if no FAISS index)
                try:
                    from app.ingestion import get_single_embedding
                    query_embedding = get_single_embedding(transcript)
                    chunks = vector_store.search(query_embedding, top_k=settings.top_k)
                except Exception:
                    chunks = []

                from app.llm import generate_answer
                answer = await generate_answer(transcript, chunks)
                sources = list({c.get("source", "") for c in chunks if c.get("source")})

                await websocket.send_text(
                    json.dumps({
                        "type": "result",
                        "transcript": transcript,
                        "answer": answer,
                        "sources": sources,
                        "chunks_found": len(chunks),
                    })
                )

            elif msg_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))

            else:
                await websocket.send_text(
                    json.dumps({"type": "error", "message": f"Unknown type: {msg_type}"})
                )

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        try:
            await websocket.send_text(
                json.dumps({"type": "error", "message": str(e)})
            )
        except Exception:
            pass
