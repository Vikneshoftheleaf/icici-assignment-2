"""Build and query the local multilingual YouTube knowledge base.

Build the persistent Qdrant index with:
    python build_knowledge_base.py build

The first run downloads multilingual-e5-small. CPU is used if CUDA is unavailable.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
DEFAULT_CHUNKS = ROOT / "kb_output" / "chunks.jsonl"
DEFAULT_METADATA_DIR = ROOT / "data" / "raw" / "metadata"
DEFAULT_STORAGE = ROOT / "kb_output" / "qdrant_storage"
RELEVANCE_SCORE_RATIO = 0.04
MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_ALLOW_PATTERNS = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "modules.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
]
VECTOR_SIZE = 384
MAX_LENGTH = 512
METADATA_COLLECTION = "youtube_video_metadata"
TRANSCRIPT_COLLECTION = "youtube_transcript_chunks"
MANIFEST_NAME = "index_manifest.json"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("youtube-kb")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def stable_point_id(kind: str, *parts: str) -> str:
    """Return a reproducible Qdrant UUID for a source record."""
    key = ":".join((kind, *parts))
    return str(uuid5(NAMESPACE_URL, f"yt-rag:{key}"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


def read_metadata(directory: Path) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        with path.open("r", encoding="utf-8") as source:
            record = json.load(source)
        if not isinstance(record, dict):
            raise ValueError(f"{path}: expected a JSON object")
        video_id = str(record.get("id") or path.stem).strip()
        if not video_id:
            raise ValueError(f"{path}: missing video ID")
        metadata[video_id] = record
    return metadata


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def prepare_metadata(video_id: str, record: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    snippet = record.get("snippet") or {}
    details = record.get("contentDetails") or {}
    statistics = record.get("statistics") or {}
    title = _clean_text(snippet.get("title"))
    description = _clean_text(snippet.get("description"))
    tags = [_clean_text(tag) for tag in snippet.get("tags") or []]
    tags = [tag for tag in tags if tag]
    channel = _clean_text(snippet.get("channelTitle"))
    if not any((title, description, tags)):
        raise ValueError(f"Metadata for {video_id} has no searchable text")

    embedding_text = "\n".join(
        value
        for value in (
            f"Title: {title}" if title else "",
            f"Channel: {channel}" if channel else "",
            f"Description: {description}" if description else "",
            f"Tags: {', '.join(tags)}" if tags else "",
        )
        if value
    )
    payload: dict[str, Any] = {
        "video_id": video_id,
        "title": title,
        "description": description,
        "tags": tags,
        "channel": channel,
        "published_at": snippet.get("publishedAt"),
        "category_id": snippet.get("categoryId"),
        "duration": details.get("duration"),
        "view_count": _optional_int(statistics.get("viewCount")),
        "like_count": _optional_int(statistics.get("likeCount")),
        "comment_count": _optional_int(statistics.get("commentCount")),
        "youtube_url": f"https://www.youtube.com/watch?v={video_id}",
        "embedding_model": MODEL_NAME,
        "search_text": embedding_text,
    }
    return embedding_text, payload


def prepare_chunk(
    chunk: dict[str, Any], metadata: dict[str, dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    video_id = _clean_text(chunk.get("video_id"))
    chunk_id = _clean_text(chunk.get("id"))
    text = _clean_text(chunk.get("text"))
    if not video_id or not chunk_id or not text:
        raise ValueError("Transcript chunk requires non-empty id, video_id, and text")

    video = metadata.get(video_id) or {}
    snippet = video.get("snippet") or {}
    title = _clean_text(snippet.get("title"))
    chapter = _clean_text(chunk.get("chapter"))
    language = _clean_text(chunk.get("language")) or "unknown"
    start = chunk.get("start")
    try:
        start_seconds = max(0.0, float(start))
    except (TypeError, ValueError):
        start_seconds = 0.0
    end = chunk.get("end")
    try:
        end_seconds = float(end)
    except (TypeError, ValueError):
        end_seconds = 0.0
    if end_seconds <= start_seconds:
        end_seconds = None

    url = _clean_text(chunk.get("url"))
    if not url:
        url = f"https://www.youtube.com/watch?v={video_id}&t={int(start_seconds)}s"
    elif "t=" not in url:
        url = f"{url}&t={int(start_seconds)}s"

    embedding_text = "\n".join(
        value
        for value in (
            f"Video title: {title}" if title else "",
            f"Chapter: {chapter}" if chapter else "",
            f"Language: {language}",
            f"Transcript: {text}",
        )
        if value
    )
    payload: dict[str, Any] = {
        "video_id": video_id,
        "chunk_id": chunk_id,
        "video_title": title,
        "language": language,
        "chapter": chapter or None,
        "text": text,
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "timestamp": _clean_text(chunk.get("timestamp")),
        "youtube_url": url,
        "embedding_model": MODEL_NAME,
        "search_text": embedding_text,
    }
    return embedding_text, payload


class E5Encoder:
    def __init__(self, tokenizer: Any, model: Any, device: str) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.device = device

    def encode(
        self,
        texts: list[str],
        input_type: str,
        batch_size: int,
    ) -> list[list[float]]:
        import torch
        import torch.nn.functional as F

        if input_type not in {"query", "passage"}:
            raise ValueError(f"Unsupported E5 input type: {input_type}")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = [
                f"{input_type}: {text}"
                for text in texts[start : start + batch_size]
            ]
            features = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            features = {
                name: tensor.to(self.device) for name, tensor in features.items()
            }
            with torch.inference_mode():
                hidden = self.model(**features).last_hidden_state.float()
                mask = features["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                embeddings = F.normalize(pooled, p=2, dim=1)
            vectors.extend(embeddings.cpu().tolist())
        return vectors


def create_encoder(device: str, batch_size: int) -> E5Encoder:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")
    LOGGER.info("Loading %s on %s (batch size %d)", MODEL_NAME, device, batch_size)
    model_path = snapshot_download(
        repo_id=MODEL_NAME,
        allow_patterns=MODEL_ALLOW_PATTERNS,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(
        model_path,
        use_safetensors=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    model.to(device)
    model.eval()
    return E5Encoder(tokenizer, model, device)


def encode_batch(
    encoder: E5Encoder,
    texts: list[str],
    input_type: str,
    batch_size: int,
) -> list[list[float]]:
    vectors = encoder.encode(texts, input_type=input_type, batch_size=batch_size)
    if len(vectors) != len(texts):
        raise RuntimeError("E5 returned a different number of vectors than input texts")
    if any(len(vector) != VECTOR_SIZE for vector in vectors):
        raise RuntimeError(f"E5 vectors must have {VECTOR_SIZE} dimensions")
    return vectors


def _point_vector(dense: Any) -> dict[str, Any]:
    dense_values = [float(value) for value in dense]
    if len(dense_values) != VECTOR_SIZE:
        raise ValueError(
            f"Expected {VECTOR_SIZE} dense dimensions from {MODEL_NAME}; "
            f"received {len(dense_values)}"
        )
    return {"dense": dense_values}


def _collection_config() -> dict[str, Any]:
    return {
        "vectors_config": {
            "dense": models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            )
        },
    }


def ensure_collection(client: QdrantClient, name: str, reset: bool) -> None:
    if client.collection_exists(name):
        if reset:
            client.delete_collection(name)
        else:
            return
    client.create_collection(name, **_collection_config())


def ensure_metadata_search_indexes(client: QdrantClient) -> None:
    for field_name in ("title", "description"):
        client.create_payload_index(
            collection_name=METADATA_COLLECTION,
            field_name=field_name,
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                scoring=True,
            ),
            wait=True,
        )


def ensure_payload_indexes(client: QdrantClient) -> None:
    for collection in (METADATA_COLLECTION, TRANSCRIPT_COLLECTION):
        client.create_payload_index(
            collection_name=collection,
            field_name="search_text",
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                scoring=True,
            ),
            wait=True,
        )
    ensure_metadata_search_indexes(client)


def _batched(items: list[Any], size: int) -> Iterator[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _upsert_records(
    client: QdrantClient,
    encoder: E5Encoder,
    collection: str,
    records: list[tuple[str, str, dict[str, Any]]],
    batch_size: int,
) -> None:
    batches = list(_batched(records, batch_size))
    for batch in tqdm(batches, desc=f"Embedding {collection}", unit="batch"):
        texts = [record[1] for record in batch]
        embeddings = encode_batch(
            encoder,
            texts,
            input_type="passage",
            batch_size=batch_size,
        )
        points = [
            models.PointStruct(
                id=point_id,
                vector=_point_vector(dense),
                payload=payload,
            )
            for (point_id, _, payload), dense in zip(batch, embeddings)
        ]
        client.upsert(collection_name=collection, points=points, wait=True)


def _write_manifest(storage_path: Path, model_name: str) -> None:
    storage_path.mkdir(parents=True, exist_ok=True)
    manifest_path = storage_path / MANIFEST_NAME
    manifest = {
        "model": model_name,
        "dense_dimensions": VECTOR_SIZE,
        "dense_metric": "cosine",
        "lexical_search": "Qdrant BM25 on search_text",
        "collections": [METADATA_COLLECTION, TRANSCRIPT_COLLECTION],
    }
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=storage_path,
        delete=False,
    ) as temporary:
        json.dump(manifest, temporary, ensure_ascii=False, indent=2)
        temporary.write("\n")
        temp_path = Path(temporary.name)
    os.replace(temp_path, manifest_path)


def build_index(
    chunks_path: Path,
    metadata_dir: Path,
    storage_path: Path,
    encoder: E5Encoder,
    batch_size: int,
    limit: int | None,
    reset: bool,
) -> tuple[int, int]:
    chunks = read_jsonl(chunks_path)
    metadata_records = read_metadata(metadata_dir)
    if limit is not None:
        chunks = chunks[:limit]
        chunk_video_ids = {str(chunk.get("video_id", "")) for chunk in chunks}
        metadata_records = {
            video_id: record
            for video_id, record in metadata_records.items()
            if video_id in chunk_video_ids
        }

    metadata_points: list[tuple[str, str, dict[str, Any]]] = []
    for video_id, record in metadata_records.items():
        text, payload = prepare_metadata(video_id, record)
        metadata_points.append(
            (stable_point_id("video", video_id), text, payload)
        )

    transcript_points: list[tuple[str, str, dict[str, Any]]] = []
    for chunk in chunks:
        video_id = _clean_text(chunk.get("video_id"))
        chunk_id = _clean_text(chunk.get("id"))
        text, payload = prepare_chunk(chunk, metadata_records)
        transcript_points.append(
            (stable_point_id("chunk", video_id, chunk_id), text, payload)
        )

    storage_path.mkdir(parents=True, exist_ok=True)
    manifest_path = storage_path / MANIFEST_NAME
    if manifest_path.exists() and not reset:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("model") != MODEL_NAME
            or existing.get("dense_dimensions") != VECTOR_SIZE
        ):
            raise RuntimeError(
                f"Stored vectors use {existing.get('model')!r} "
                f"({existing.get('dense_dimensions')} dimensions), not "
                f"{MODEL_NAME!r} ({VECTOR_SIZE} dimensions). "
                "Use --reset to rebuild instead of mixing embedding spaces."
            )
    client = QdrantClient(path=str(storage_path))
    try:
        ensure_collection(client, METADATA_COLLECTION, reset)
        ensure_collection(client, TRANSCRIPT_COLLECTION, reset)
        ensure_payload_indexes(client)
        _upsert_records(
            client, encoder, METADATA_COLLECTION, metadata_points, batch_size
        )
        _upsert_records(
            client, encoder, TRANSCRIPT_COLLECTION, transcript_points, batch_size
        )
    finally:
        client.close()
    _write_manifest(storage_path, MODEL_NAME)
    return len(metadata_points), len(transcript_points)


def _query_vector(encoder: E5Encoder, query: str) -> list[float]:
    return encode_batch(
        encoder,
        [query],
        input_type="query",
        batch_size=1,
    )[0]


def search_collection(
    client: QdrantClient,
    encoder: E5Encoder,
    collection: str,
    query: str,
    limit: int | None,
    language: str | None = None,
    text_field: str = "search_text",
    dense_query: bool = True,
    apply_relevance_threshold: bool = True,
) -> list[dict[str, Any]]:
    fetch_all = limit is None
    if limit is None:
        limit = client.count(collection_name=collection, exact=True).count
        if limit == 0:
            return []
    query_filter = None
    if language and collection == TRANSCRIPT_COLLECTION:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="language",
                    match=models.MatchValue(value=language),
                )
            ]
        )
    prefetch_limit = limit if fetch_all else max(limit * 3, 10)
    prefetch = []
    if dense_query:
        prefetch.append(
            models.Prefetch(
                query=_query_vector(encoder, query),
                using="dense",
                limit=prefetch_limit,
                filter=query_filter,
            )
        )
    prefetch.append(
        models.Prefetch(
            query=models.TextQuery(text=query),
            using=text_field,
            limit=prefetch_limit,
            filter=query_filter,
        )
    )
    response = client.query_points(
        collection_name=collection,
        prefetch=prefetch,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )
    results = [
        {"score": point.score, **(point.payload or {})}
        for point in response.points
    ]
    if not fetch_all or not results or not apply_relevance_threshold:
        return results

    relevance_threshold = results[0]["score"] * RELEVANCE_SCORE_RATIO
    return [
        result
        for result in results
        if result["score"] >= relevance_threshold
    ]


def _open_client(storage_path: Path) -> QdrantClient:
    if not storage_path.exists():
        raise FileNotFoundError(
            f"No Qdrant index found at {storage_path}. Run the build command first."
        )
    return QdrantClient(path=str(storage_path))


def _add_build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument("--storage", type=Path, default=DEFAULT_STORAGE)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--limit",
        type=int,
        help="Index at most this many metadata records and transcript chunks (for smoke tests).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the two Qdrant collections before indexing.",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser(
        "build",
        help="Embed source data and upsert it into Qdrant.",
    )
    _add_build_arguments(build_parser)

    for command in ("search-basic", "search-advanced"):
        search_mode = command.removeprefix("search-")
        search_parser = subparsers.add_parser(
            command,
            help=f"Search using {search_mode} mode.",
        )
        search_parser.add_argument("query")
        search_parser.add_argument("--storage", type=Path, default=DEFAULT_STORAGE)
        search_parser.add_argument("--limit", type=int, default=5)
        search_parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
        search_parser.add_argument(
            "--language",
            help="Optional transcript language code (advanced mode only).",
        )

    args = parser.parse_args(argv)
    if args.command == "build":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        encoder = create_encoder(args.device, args.batch_size)
        metadata_count, chunk_count = build_index(
            chunks_path=args.chunks,
            metadata_dir=args.metadata_dir,
            storage_path=args.storage,
            encoder=encoder,
            batch_size=args.batch_size,
            limit=args.limit,
            reset=args.reset,
        )
        LOGGER.info(
            "Indexed %d video metadata records and %d transcript chunks at %s",
            metadata_count,
            chunk_count,
            args.storage,
        )
        return 0

    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.command == "search-basic" and args.language:
        parser.error("--language is only supported by search-advanced")
    encoder = create_encoder(args.device, batch_size=1)
    client = _open_client(args.storage)
    try:
        if args.command == "search-basic":
            result = {
                "mode": "basic",
                "metadata": search_collection(
                    client,
                    encoder,
                    METADATA_COLLECTION,
                    args.query,
                    args.limit,
                ),
            }
        else:
            result = {
                "mode": "advanced",
                "transcript_chunks": search_collection(
                    client,
                    encoder,
                    TRANSCRIPT_COLLECTION,
                    args.query,
                    args.limit,
                    language=args.language,
                ),
                "metadata": search_collection(
                    client,
                    encoder,
                    METADATA_COLLECTION,
                    args.query,
                    min(args.limit, 3),
                ),
            }
    finally:
        client.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
