from typing import List, Dict, Any

import google.generativeai as genai

from app.config import settings

genai.configure(api_key=settings.gemini_api_key)

_model = genai.GenerativeModel(model_name=settings.gemini_model)

SYSTEM_PROMPT = """آپ ایک ماہر اردو معلوماتی اسسٹنٹ ہیں۔
اگر ماخذ اقتباسات (context) فراہم کیے گئے ہوں، تو پہلے ان کی بنیاد پر جواب دیں۔
اگر ماخذ اقتباسات میں جواب موجود نہ ہو، یا کوئی اقتباس فراہم نہ کیا گیا ہو، تو اپنے عام علم (general knowledge) کی بنیاد پر بہترین اردو جواب فراہم کریں۔

قوانین:
1. ہمیشہ اردو میں جواب دیں۔
2. اگر معلومات آپ کو نہیں معلوم تو واضح بتا دیں کہ آپ کو اس کا علم نہیں ہے۔
3. مہذب اور پیشہ ورانہ انداز میں بات کریں۔"""


def build_prompt(query: str, context_chunks: List[Dict[str, Any]]) -> str:
    """Construct the RAG prompt with retrieved chunks (if any)."""
    if not context_chunks:
        context_text = "(کوئی ماخذ اقتباس فراہم نہیں کیا گیا، براہ کرم اپنے عام علم سے جواب دیں)"
    else:
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            source = chunk.get("source", "نامعلوم")
            text = chunk.get("text", "")
            context_parts.append(f"[{i}] ماخذ: {source}\n{text}")
        context_text = "\n\n".join(context_parts)

    return f"""{SYSTEM_PROMPT}

---
ماخذ اقتباسات:
{context_text}
---

سوال: {query}

جواب:"""


async def generate_answer(query: str, context_chunks: List[Dict[str, Any]]) -> str:
    """
    Call Gemini with the RAG prompt + fallback logic.
    """
    prompt = build_prompt(query, context_chunks)

    response = _model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            temperature=0.3,  # Slightly higher temperature for better conversational flow
            max_output_tokens=1024,
        ),
    )

    answer = response.text.strip() if response.text else ""
    return answer if answer else "معذرت، میں اس وقت اس سوال کا جواب دینے سے قاصر ہوں۔"
