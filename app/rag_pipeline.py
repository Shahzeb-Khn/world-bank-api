from typing import Dict, Any, List

from app.config import settings
from app.ingestion import get_single_embedding
from app.speech_to_text import transcribe_audio
from app.vector_store import vector_store
from app.llm import generate_answer


async def run_pipeline(audio_bytes: bytes) -> Dict[str, Any]:
    """
    Full RAG pipeline:
    1. Transcribe audio → Urdu text (Whisper)
    2. Embed query (OpenAI)
    3. Retrieve top-K chunks (FAISS)
    4. Generate grounded Urdu answer (Gemini)

    Returns:
        {
            "transcript": str,
            "answer": str,
            "sources": List[str],
            "chunks_found": int
        }
    """
    # Step 1: Urdu transcription
    transcript = await transcribe_audio(audio_bytes)

    if not transcript.strip():
        return {
            "transcript": "",
            "answer": "آڈیو میں کوئی آواز نہیں ملی۔ براہ کرم دوبارہ بولیں۔",
            "sources": [],
            "chunks_found": 0,
        }

    # Step 2: Embed query
    query_embedding = get_single_embedding(transcript)

    # Step 3: Retrieve from FAISS
    chunks: List[Dict] = vector_store.search(query_embedding, top_k=settings.top_k)

    sources = list({c.get("source", "") for c in chunks if c.get("source")})

    # Step 4: Gemini answer
    answer = await generate_answer(transcript, chunks)

    return {
        "transcript": transcript,
        "answer": answer,
        "sources": sources,
        "chunks_found": len(chunks),
    }
