import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID
from unittest.mock import patch

import torch
from build_knowledge_base import (
    E5Encoder,
    METADATA_COLLECTION,
    RELEVANCE_SCORE_RATIO,
    TRANSCRIPT_COLLECTION,
    VECTOR_SIZE,
    _point_vector,
    ensure_collection,
    ensure_payload_indexes,
    prepare_chunk,
    prepare_metadata,
    read_jsonl,
    search_collection,
    stable_point_id,
)
from qdrant_client import QdrantClient, models


class KnowledgeBasePreparationTests(unittest.TestCase):
    def test_metadata_embedding_includes_searchable_fields_and_payload(self):
        text, payload = prepare_metadata(
            "video-1",
            {
                "id": "video-1",
                "snippet": {
                    "title": "Fund overview",
                    "description": "Long-term investments",
                    "tags": ["fund", "investment"],
                    "channelTitle": "Finance channel",
                    "publishedAt": "2024-01-02T03:04:05Z",
                },
                "statistics": {"viewCount": "120"},
            },
        )

        self.assertIn("Fund overview", text)
        self.assertIn("investment", text)
        self.assertEqual(payload["video_id"], "video-1")
        self.assertEqual(payload["view_count"], 120)
        self.assertEqual(
            payload["youtube_url"],
            "https://www.youtube.com/watch?v=video-1",
        )

    def test_chunk_embedding_retains_language_chapter_and_citable_timestamp(self):
        text, payload = prepare_chunk(
            {
                "id": "video-1_0002",
                "video_id": "video-1",
                "language": "hi",
                "text": "  Transcript   words ",
                "start": 55,
                "end": 0,
                "timestamp": "0:55",
                "chapter": "Market overview",
                "url": "https://www.youtube.com/watch?v=video-1&t=55s",
            },
            {
                "video-1": {
                    "snippet": {"title": "Video title"},
                }
            },
        )

        self.assertIn("Video title", text)
        self.assertIn("Language: hi", text)
        self.assertEqual(payload["text"], "Transcript words")
        self.assertEqual(payload["start_seconds"], 55)
        self.assertIsNone(payload["end_seconds"])
        self.assertEqual(payload["youtube_url"].split("t=")[-1], "55s")

    def test_stable_ids_are_valid_and_deterministic(self):
        first = stable_point_id("chunk", "video-1", "video-1_0001")
        second = stable_point_id("chunk", "video-1", "video-1_0001")

        self.assertEqual(first, second)
        UUID(first)

    def test_point_vector_enforces_e5_dimensions(self):
        vector = _point_vector([0.0] * VECTOR_SIZE)

        self.assertEqual(len(vector["dense"]), VECTOR_SIZE)
        with self.assertRaises(ValueError):
            _point_vector([0.0] * 3)

    def test_e5_encoder_adds_task_prefix_and_normalizes_output(self):
        class FakeTokenizer:
            texts = []

            def __call__(
                self,
                texts,
                padding,
                truncation,
                max_length,
                return_tensors,
            ):
                if not padding or not truncation or return_tensors != "pt":
                    raise AssertionError("E5 inputs must be padded, truncated, and tensorized")
                if max_length != 512:
                    raise AssertionError("E5 input length must be capped at 512 tokens")
                self.texts = texts
                return {
                    "input_ids": torch.ones((len(texts), 2), dtype=torch.long),
                    "attention_mask": torch.ones((len(texts), 2), dtype=torch.long),
                }

        class FakeModel:
            def __call__(self, **features):
                batch_size, sequence_length = features["input_ids"].shape
                hidden = torch.ones(
                    (batch_size, sequence_length, VECTOR_SIZE),
                    dtype=torch.float32,
                )
                return SimpleNamespace(last_hidden_state=hidden)

        tokenizer = FakeTokenizer()
        encoder = E5Encoder(tokenizer, FakeModel(), "cpu")

        vectors = encoder.encode(["search phrase"], input_type="query", batch_size=1)

        self.assertEqual(tokenizer.texts, ["query: search phrase"])
        self.assertEqual(len(vectors[0]), VECTOR_SIZE)
        self.assertAlmostEqual(sum(value * value for value in vectors[0]), 1.0, places=6)

        encoder.encode(["indexed passage"], input_type="passage", batch_size=1)
        self.assertEqual(tokenizer.texts, ["passage: indexed passage"])

    def test_jsonl_errors_include_line_number(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunks.jsonl"
            path.write_text('{"ok": true}\ninvalid\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, r"chunks\.jsonl:2"):
                read_jsonl(path)

    def test_hybrid_search_applies_transcript_language_filter(self):
        class FakeEncoder:
            def encode(self, texts, input_type, batch_size):
                if input_type != "query" or batch_size != 1:
                    raise AssertionError("Search must encode one query with the query prefix")
                return [[1.0] + [0.0] * (VECTOR_SIZE - 1) for _ in texts]

        hindi_text = (
            "\u092c\u0948\u0902\u0915 \u0926\u0930\u0947\u0902 "
            "\u0928\u093f\u0935\u0947\u0936"
        )
        hindi_query = (
            "\u092c\u0948\u0902\u0915 \u0926\u0930\u0947\u0902"
        )

        with tempfile.TemporaryDirectory() as directory:
            client = QdrantClient(path=directory)
            try:
                ensure_collection(client, METADATA_COLLECTION, reset=False)
                ensure_collection(client, TRANSCRIPT_COLLECTION, reset=False)
                ensure_payload_indexes(client)
                points = [
                    models.PointStruct(
                        id=stable_point_id("chunk", "video-en", "chunk-en"),
                        vector=_point_vector([1.0] + [0.0] * (VECTOR_SIZE - 1)),
                        payload={
                            "language": "en",
                            "chunk_id": "chunk-en",
                            "search_text": "bank interest rates",
                        },
                    ),
                    models.PointStruct(
                        id=stable_point_id("chunk", "video-hi", "chunk-hi"),
                        vector=_point_vector([1.0] + [0.0] * (VECTOR_SIZE - 1)),
                        payload={
                            "language": "hi",
                            "chunk_id": "chunk-hi",
                            "search_text": hindi_text,
                        },
                    ),
                ]
                client.upsert(TRANSCRIPT_COLLECTION, points=points, wait=True)

                results = search_collection(
                    client,
                    FakeEncoder(),
                    TRANSCRIPT_COLLECTION,
                    hindi_query,
                    limit=2,
                    language="hi",
                )
            finally:
                client.close()

        self.assertEqual([result["chunk_id"] for result in results], ["chunk-hi"])

    def test_title_only_search_ignores_matching_descriptions(self):
        class NoEncoder:
            def encode(self, texts, input_type, batch_size):
                raise AssertionError("Title-only search must not use description vectors")

        with tempfile.TemporaryDirectory() as directory:
            client = QdrantClient(path=directory)
            try:
                ensure_collection(client, METADATA_COLLECTION, reset=False)
                ensure_collection(client, TRANSCRIPT_COLLECTION, reset=False)
                client.upsert(
                    METADATA_COLLECTION,
                    points=[
                        models.PointStruct(
                            id=1,
                            vector=_point_vector([1.0] + [0.0] * (VECTOR_SIZE - 1)),
                            payload={
                                "video_id": "matching-title-1",
                                "title": "Flexi Cap Funds Explained",
                                "search_text": "Title: Flexi Cap Funds Explained",
                            },
                        ),
                        models.PointStruct(
                            id=2,
                            vector=_point_vector([1.0] + [0.0] * (VECTOR_SIZE - 1)),
                            payload={
                                "video_id": "description-only",
                                "title": "Retirement Saving Strategies",
                                "search_text": (
                                    "Title: Retirement Saving Strategies "
                                    "Description: Flexi cap funds explained"
                                ),
                            },
                        ),
                        models.PointStruct(
                            id=3,
                            vector=_point_vector([1.0] + [0.0] * (VECTOR_SIZE - 1)),
                            payload={
                                "video_id": "matching-title-2",
                                "title": "Flexi Cap Funds for Beginners",
                                "search_text": "Title: Flexi Cap Funds for Beginners",
                            },
                        ),
                    ],
                    wait=True,
                )
                ensure_payload_indexes(client)

                results = search_collection(
                    client,
                    NoEncoder(),
                    METADATA_COLLECTION,
                    "flexi cap funds",
                    limit=None,
                    text_field="title",
                    dense_query=False,
                )
            finally:
                client.close()

        self.assertEqual(
            {result["video_id"] for result in results},
            {"matching-title-1", "matching-title-2"},
        )

    def test_search_without_limit_returns_every_point(self):
        class FakeEncoder:
            def encode(self, texts, input_type, batch_size):
                return [[1.0] + [0.0] * (VECTOR_SIZE - 1) for _ in texts]

        with tempfile.TemporaryDirectory() as directory:
            client = QdrantClient(path=directory)
            try:
                ensure_collection(client, METADATA_COLLECTION, reset=False)
                ensure_collection(client, TRANSCRIPT_COLLECTION, reset=False)
                ensure_payload_indexes(client)
                client.upsert(
                    METADATA_COLLECTION,
                    points=[
                        models.PointStruct(
                            id=index + 1,
                            vector=_point_vector([1.0] + [0.0] * (VECTOR_SIZE - 1)),
                            payload={
                                "video_id": f"video-{index}",
                                "search_text": "flexi cap fund",
                            },
                        )
                        for index in range(8)
                    ],
                    wait=True,
                )

                results = search_collection(
                    client,
                    FakeEncoder(),
                    METADATA_COLLECTION,
                    "flexi cap funds",
                    limit=None,
                )
            finally:
                client.close()

        self.assertEqual(len(results), 8)

    def test_search_without_limit_filters_low_relevance_tail(self):
        class FakeEncoder:
            def encode(self, texts, input_type, batch_size):
                return [[1.0] + [0.0] * (VECTOR_SIZE - 1) for _ in texts]

        with tempfile.TemporaryDirectory() as directory:
            client = QdrantClient(path=directory)
            try:
                ensure_collection(client, METADATA_COLLECTION, reset=False)
                ensure_collection(client, TRANSCRIPT_COLLECTION, reset=False)
                ensure_payload_indexes(client)
                points = []
                for index in range(100):
                    cosine = 1.0 - index / 200
                    dense = [
                        cosine,
                        math.sqrt(1.0 - cosine * cosine),
                        *([0.0] * (VECTOR_SIZE - 2)),
                    ]
                    points.append(
                        models.PointStruct(
                            id=index + 1,
                            vector=_point_vector(dense),
                            payload={"search_text": "flexi cap funds"},
                        )
                    )
                client.upsert(METADATA_COLLECTION, points=points, wait=True)

                with patch("build_knowledge_base.RELEVANCE_SCORE_RATIO", 0.05):
                    previous_results = search_collection(
                        client,
                        FakeEncoder(),
                        METADATA_COLLECTION,
                        "flexi cap funds",
                        limit=None,
                    )
                results = search_collection(
                    client,
                    FakeEncoder(),
                    METADATA_COLLECTION,
                    "flexi cap funds",
                    limit=None,
                )
            finally:
                client.close()

        self.assertGreater(len(results), 0)
        self.assertLess(len(results), 100)
        self.assertGreater(len(results), len(previous_results))
        self.assertTrue(
            all(
                result["score"] >= results[0]["score"] * RELEVANCE_SCORE_RATIO
                for result in results
            )
        )


if __name__ == "__main__":
    unittest.main()
