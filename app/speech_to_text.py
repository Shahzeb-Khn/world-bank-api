import io
from typing import Optional

import openai

from app.config import settings

client = openai.OpenAI(api_key=settings.openai_api_key)


async def transcribe_audio(audio_bytes: bytes, filename: str = "audio.webm") -> str:
    """
    Send raw audio bytes to OpenAI Whisper API and return Urdu transcript.
    The `language='ur'` parameter forces Urdu transcription.
    """
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = filename  # Whisper needs a filename hint for format detection

    response = client.audio.transcriptions.create(
        model=settings.whisper_model,
        file=audio_file,
        language=settings.whisper_language,  # "ur" = Urdu
        response_format="text",
    )
    return response.strip() if isinstance(response, str) else response.text.strip()
