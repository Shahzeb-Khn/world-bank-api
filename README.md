# Voice RAG App (Urdu) 🎙️

A **real-time Urdu voice-powered RAG system** using:
- **Flutter** frontend (real-time Urdu speech-to-text)
- **FastAPI** backend with WebSocket
- **OpenAI Whisper** (Urdu STT) + **text-embedding-3-small**
- **FAISS** vector store (persistent, hash-deduplicated)
- **Google Gemini 1.5 Flash** (grounded Urdu answers, no hallucinations)
- Auto ingestion of **PDF**, **DOCX**, **TXT** files

---

## 📁 Project Structure

```
voice_rag_app/        ← FastAPI backend
flutter_app/          ← Flutter mobile frontend
```

---

## ⚙️ Backend Setup

### 1. Create virtual environment
```bash
cd voice_rag_app
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY and GEMINI_API_KEY
```

### 4. Add documents
Drop any **PDF**, **DOCX**, or **TXT** files into:
```
voice_rag_app/data/documents/
```

### 5. Run the server
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

On startup the server will:
- Auto-ingest all files in `data/documents/`
- Watch the folder for new/modified files
- Be ready to accept WebSocket queries at `ws://localhost:8000/ws/query`

### 6. Health check
```bash
curl http://localhost:8000/health
# {"status":"ok","total_chunks":42,"indexed_files":3}
```

### 7. Manual re-ingest
```bash
curl -X POST http://localhost:8000/ingest
```

---

## 📱 Flutter App Setup

```bash
cd flutter_app
flutter pub get
flutter run
```

> Update `baseUrl` in `lib/services/websocket_service.dart` to match your backend IP.

---

## 🔑 Required API Keys

| Key | Where to get |
|-----|-------------|
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com) |
| `GEMINI_API_KEY` | [aistudio.google.com](https://aistudio.google.com) |

---

## 🚫 No Hallucinations

The system will **only** answer from documents in `data/documents/`.  
If the answer is not found: **"یہ جواب نالج بیس میں موجود نہیں ہے۔"**
