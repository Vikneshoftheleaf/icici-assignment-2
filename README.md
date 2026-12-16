# YT RAG

YT RAG is a local YouTube research assistant. It retrieves relevant video
metadata and timestamped transcript chunks from a persistent Qdrant index,
then displays the retrieved sources with links back to YouTube. Text chat
currently returns sources only; Gemini-powered voice is still available.

The app supports:

- Basic search over video titles only.
- Advanced hybrid search over transcripts and metadata.
- Complete source lists with timestamped YouTube links.
- A browser voice conversation powered by Gemini Live on local/Persistent
  deployments.
- A serverless deployment to Vercel using an ONNX embedding model and a read-only
  Qdrant snapshot.

## Architecture

```text
YouTube channel
  -> collect IDs
  -> fetch metadata
  -> fetch transcripts
  -> chunk transcripts
  -> embed with multilingual-e5-small
  -> store dense and BM25 data in Qdrant
  -> Flask app or Vercel function
  -> all retrieved sources displayed with YouTube links
```

Local serving uses PyTorch and `intfloat/multilingual-e5-small`.
Vercel serving uses an exported int8 ONNX copy of the same model so the
deployed vectors remain compatible.

## Prerequisites

- Git
- Python 3.10 or newer
- Node.js and npm for the Vercel CLI
- A Google Gemini API key
- A YouTube Data API key, if rebuilding the video list and metadata
- A SerpApi key, if fetching transcripts
- Internet access for the first model download and API calls
- An NVIDIA GPU is optional

## Clone the repository

```powershell
git clone https://github.com/Vikneshoftheleaf/icici-assignment-2.git
cd icici-assignment-2
```

## Create the Python environment

```powershell
py -3 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-app.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

To rebuild the knowledge base with PyTorch instead of only serving an existing
index, install the KB dependencies:

```powershell
python -m pip install -r requirements-kb.txt
```

## Configure environment variables

Copy `.env.example` to `.env`, then fill in the keys you need:

```powershell
Copy-Item .env.example .env
```

```dotenv
GEMINI_API_KEY=replace_with_your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_LIVE_MODEL=gemini-4-live
YOUTUBE_API_KEY=replace_with_your_youtube_api_key
CHANNEL_HANDLE=replace_with_the_channel_handle
SERPAPI_API_KEY=replace_with_your_serpapi_api_key
```

`GEMINI_API_KEY` is required for source summaries and Gemini Live voice.
`YOUTUBE_API_KEY` and `CHANNEL_HANDLE` are only needed to collect a new channel library.
`SERPAPI_API_KEY` is only needed to fetch transcripts. `GOOGLE_API_KEY` is also
accepted as a fallback for Gemini.

Keep `.env` private. It is excluded from Git and Vercel deployments.

## Rebuild or replace the knowledge base

The repository already contains a source snapshot in `data/`,
`kb_output/chunks.jsonl`, and `kb_output/qdrant_storage`. You can serve this
snapshot immediately after configuration. To create a new knowledge base for
another channel or source corpus, run the pipeline below.

### 1. Collect YouTube video IDs

Set `YOUTUBE_API_KEY` and `CHANNEL_HANDLE` in `.env`, then run:

```powershell
python collect_ids.py
```

This writes unique video IDs to `data/video_ids.json`.

### 2. Fetch video metadata

```powershell
python fetch_metadata.py
```

This writes one JSON record per video under
`data/raw/metadata/`. The script skips metadata files that already exist.

### 3. Fetch and chunk transcripts

Set `SERPAPI_API_KEY` in `.env`, then run:

```powershell
python fetch_transcripts.py
```

The script creates:

- `kb_output/transcripts.jsonl`: transcript records.
- `kb_output/chunks.jsonl`: timestamped RAG chunks.
- `kb_output/failed.jsonl`: videos without usable captions or with permanent
  errors.

Useful resumable options:

```powershell
python fetch_transcripts.py --retry-failed
python fetch_transcripts.py --upgrade-english
python fetch_transcripts.py --chunks-only
python fetch_transcripts.py --workers 4
```

Rerunning transcript fetching resumes progress; transient failures are retried
on a later run.

### 4. Build the Qdrant index

The first build downloads `intfloat/multilingual-e5-small`. CPU is supported;
CUDA is optional.

```powershell
python build_knowledge_base.py build
```

To rebuild from scratch:

```powershell
python build_knowledge_base.py build --reset
```

`--reset` recreates both collections. A normal build upserts stable point IDs,
so repeated runs do not duplicate records.

The resulting index is stored at `kb_output/qdrant_storage`.

Optional smoke build:

```powershell
python build_knowledge_base.py build --limit 25 --reset
```

Verify retrieval from the command line:

```powershell
python build_knowledge_base.py search-basic "mutual fund"
python build_knowledge_base.py search-advanced "interest rates and debt funds" --language en
```

## Run the app locally

Start Flask after configuring `GEMINI_API_KEY` and building or restoring the
Qdrant index:

```powershell
python chat_app.py
```

Open <http://127.0.0.1:5000>.

- **Basic** searches video titles only.
- **Advanced** searches transcripts and metadata.
- **AI Suggestion** chooses the best place to start from up to 10 sources in the current search.
- Citations open source details and timestamped YouTube links.
- Voice mode uses a persistent WebSocket server and is available locally.

You can also use the Flask app entry point:

```powershell
python app.py
```

Set `PORT` to change the local port:

```powershell
$env:PORT="5050"
python chat_app.py
```

## Test the implementation

Run the focused knowledge-base and chat test suites:

```powershell
python -m unittest test_knowledge_base.py
python -m unittest test_chat_app.py
```

## Export the Vercel embedding model

The export requires the export dependencies:

```powershell
python -m pip install -r requirements-export.txt
python export_vercel_model.py
```

This creates the int8 ONNX model, tokenizer, and runtime metadata under
`runtime_models/multilingual-e5-small/`. Stop a memory-heavy local server before
exporting if needed.

Use `--force` to replace a previously valid export:

```powershell
python export_vercel_model.py --force
```

Keep the generated model and `kb_output/qdrant_storage/` in the repository so
they are included in the deployment.

## Deploy to Vercel

Install the Vercel CLI and log in:

```powershell
npm install -g vercel
vercel login
```

Install the serverless runtime dependencies:

```powershell
python -m pip install -r requirements.txt
```

Set `GEMINI_API_KEY` and optionally `GEMINI_MODEL` in the Vercel project
environment variables. Then preview or deploy:

```powershell
vercel
vercel --prod
```

Before deploying new source data, rebuild `kb_output/qdrant_storage`, export or
validate the runtime model, commit the generated snapshot and model files,
and redeploy.

The Vercel function copies the Qdrant snapshot into temporary storage because
Qdrant requires writable local storage. Gemini Live voice is not available in
the Vercel serverless deployment.

## Common troubleshooting

### `No Qdrant index found`

Run `python build_knowledge_base.py build`, or restore the existing
`kb_output/qdrant_storage/` directory.

### `Set GEMINI_API_KEY`

Copy `.env.example` to `.env` and set a valid key, or set `GEMINI_API_KEY`
in the deployment environment.

### The first build is slow

The multilingual E5 model is downloaded on the first use. Subsequent builds
and searches reuse the cached model.

### CUDA or PyTorch issues

The default `--device auto` falls back to CPU if CUDA is unavailable. CPU is
supported and is the simplest setup.

### Transcript fetching stops

Confirm `SERPAPI_API_KEY`, rerun without `--retry-failed` to retain known
failures, or rerun with `--retry-failed` to try them again.

## Project layout

```text
collect_ids.py              Collect channel uploads
fetch_metadata.py           Fetch YouTube metadata
fetch_transcripts.py        Fetch and chunk transcripts
build_knowledge_base.py     Build/search the Qdrant index
chat_app.py                 Local Flask application
app.py                      WSGI entry point
templates/index.html        Chat page
public/                     Browser CSS and JavaScript
runtime_models/             Exported Vercel ONNX model
data/                       Video IDs and raw metadata
kb_output/                  Transcript/chunk data and Qdrant snapshot
vercel.json                 Vercel function configuration
```
