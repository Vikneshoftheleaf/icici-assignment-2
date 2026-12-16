# Local YouTube knowledge base

The index is built from `kb_output/chunks.jsonl` and `data/raw/metadata/*.json`.
It uses the local `intfloat/multilingual-e5-small` model and an embedded,
persistent Qdrant store at `kb_output/qdrant_storage`; no Qdrant server or
embedding API is required.

## Install and build

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-kb.txt
.\venv\Scripts\python.exe build_knowledge_base.py build
```

The default `--device auto` uses CUDA when available and otherwise uses CPU.
E5-small is designed to run locally without a GPU. For an NVIDIA GPU, install
a CUDA-enabled PyTorch build after the requirements. For example, on Windows
with CUDA 12.8:

```powershell
.\venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
```

The first run downloads the E5-small model weights. Retrieval queries are
encoded with the `query: ` prefix and indexed text with the `passage: ` prefix,
as required by the model.

To re-embed and replace both collections:

```powershell
.\venv\Scripts\python.exe build_knowledge_base.py build --reset
```

`--reset` deletes the two collections before rebuilding. A normal build
upserts stable point IDs, so repeated runs do not duplicate records; they do
recompute embeddings for the source records.

## Retrieval modes

```powershell
.\venv\Scripts\python.exe build_knowledge_base.py search-basic "liquid fund"
.\venv\Scripts\python.exe build_knowledge_base.py search-advanced "impact of interest rates on debt funds" --language en
```

Basic chat searches titles and descriptions with semantic and BM25 retrieval,
then reranks by metadata-term coverage and phrase match. BM25 searches the
title and description fields separately; semantic search uses the stored
metadata vectors. Advanced chat searches transcripts with hybrid dense/BM25
retrieval and uses the same title-and-description search for metadata. The CLI
search commands use hybrid dense/BM25 retrieval over `search_text`. Advanced
chat can filter transcript results by language.

## Qdrant schema

Both collections use a named vector and a full-text `search_text` payload
index. Metadata also has full-text indexes on `title` and `description`,
created or refreshed when the chat opens the existing Qdrant store:

- `dense`: 384 dimensions, cosine distance.
- `search_text`: Qdrant BM25 index over prepared metadata or transcript text.
- `title` and `description`: Qdrant BM25 indexes used with stored metadata
  vectors for basic chat and metadata results in advanced chat.

Metadata points contain one record per video with title, description, tags,
channel, publication date, statistics, and YouTube URL. Transcript points
contain one record per chunk with video/chunk IDs, language, chapter, original
text, timestamp, start time, and timestamped YouTube URL. Stable UUIDs derived
from source IDs make ingestion idempotent.

## Chat assistant

Install the chat dependencies and add a Gemini key to the existing `.env`
file without removing its current entries:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_LIVE_MODEL=gemini-4-live
```

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\venv\Scripts\python.exe chat_app.py
```

Open `http://127.0.0.1:5000`. Text chat retrieves and displays all sources for
each question without generating an LLM answer. Click a source title to open
its details in the off-canvas panel. Basic mode only queries video metadata;
Advanced mode queries transcript chunks and metadata. Chat ranks every fetched
candidate and returns only sources with a score greater than `0.088`.
Each source displays its raw search score; higher scores rank earlier. Scores
are ranking values, not calibrated confidence percentages, and metadata and
transcript scores use different ranking calculations.
Gemini Live voice remains available separately.

The voice button starts a Gemini Live conversation through a persistent Flask
WebSocket connection. The server keeps the API key private and forwards audio
between the browser and Gemini. When Gemini needs video knowledge, it calls the
server-side `search_knowledge_base` tool, which searches the same Qdrant
collection used by text chat. The voice session plays Gemini's audio response
only after the research result is available. Live voice requires a persistent
server and is not available on Vercel's serverless deployment.

## Deploy to Vercel

The Vercel deployment serves the current Qdrant index as a read-only snapshot.
The function copies it to temporary storage because Qdrant's local client needs
a writable directory. Each deployment includes its own snapshot; rebuild the
index and redeploy to publish data changes.

The Vercel runtime uses an int8 ONNX export of the same
`intfloat/multilingual-e5-small` encoder, so it remains compatible with the
existing vectors without shipping PyTorch in the function bundle. Generate the
runtime model locally before deploying:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-export.txt
.\venv\Scripts\python.exe export_vercel_model.py
```

Stop the local Flask server before exporting if memory is constrained; the
export temporarily creates a full-precision model before producing the smaller
int8 runtime model.

The generated files under `runtime_models/multilingual-e5-small` must be
included in the Vercel deployment. The model weights are split into files
smaller than GitHub's per-file limit. Install the smaller serverless runtime
dependencies and deploy:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
npx vercel
npx vercel --prod
```

Set `GEMINI_API_KEY` and, optionally, `GEMINI_MODEL` in the Vercel project's
Environment Variables. The local `.env` file is excluded from deployment.
Vercel serves `public/chat.css` and `public/chat.js` as static assets. The
included Qdrant snapshot is `kb_output/qdrant_storage`; keep that directory
available when deploying.
