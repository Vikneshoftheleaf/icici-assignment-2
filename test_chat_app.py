import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import chat_app
from build_knowledge_base import (
    METADATA_COLLECTION,
    TRANSCRIPT_COLLECTION,
    VECTOR_SIZE,
    _point_vector,
    ensure_collection,
    ensure_payload_indexes,
)
from qdrant_client import QdrantClient, models


class ChatAppTests(unittest.TestCase):
    def setUp(self):
        chat_app.app.config.update(TESTING=True)
        self.client = chat_app.app.test_client()

    def test_chat_page_renders_without_a_sidebar(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Choose search mode", response.data)
        self.assertIn(b"Advanced", response.data)
        self.assertIn(b"YT Assistant", response.data)
        self.assertNotIn(b"RDO", response.data)
        self.assertNotIn(b"SUGGESTED SEARCHES", response.data)
        self.assertIn(b'id="source-drawer"', response.data)
        self.assertIn(b'id="voice-button"', response.data)
        self.assertIn(b'id="composer-hint" role="status" aria-live="polite"', response.data)
        self.assertIn(b'type="search"', response.data)
        question_position = response.data.index(b'id="question"')
        hint_position = response.data.index(b'Your first search may take a little longer.')
        results_position = response.data.index(b'id="messages"')
        self.assertLess(
            response.data.index(b'data-mode="advanced"'),
            question_position,
        )
        self.assertLess(question_position, hint_position)
        self.assertLess(hint_position, results_position)

    def test_chat_frontend_assets_are_served_from_public(self):
        stylesheet = self.client.get("/chat.css")
        script = self.client.get("/chat.js")

        self.assertEqual(stylesheet.status_code, 200)
        self.assertIn(b".app", stylesheet.data)
        self.assertEqual(script.status_code, 200)
        self.assertIn(b"chat-form", script.data)
        self.assertIn(b'voiceButton.addEventListener("click", startLiveVoice)', script.data)
        self.assertIn(b"setVoiceStatus(\"Listening...\")", script.data)
        self.assertIn(b'hasOwnProperty.call(message, "setupComplete")', script.data)
        self.assertIn(b"event.data instanceof Blob", script.data)
        self.assertIn(b"appendLiveText(content.outputTranscription.text)", script.data)
        self.assertIn(b"showLiveResearchStatus()", script.data)
        self.assertIn(b'scheduling: "INTERRUPT"', script.data)
        self.assertIn(b"updateLiveUserTranscript(content.interimInputTranscription.text, true)", script.data)
        self.assertIn(b"updateLiveUserTranscript(content.inputTranscription.text)", script.data)
        self.assertIn(b"sendLiveConversationHistory()", script.data)
        self.assertIn(b'turnComplete: false', script.data)
        self.assertIn(b"if (content.interrupted)", script.data)
        self.assertIn(b"finalizeLiveResponse();", script.data)
        self.assertNotIn(b"cursor-blink", stylesheet.data)
        self.assertIn(b"if (liveActive || liveStarting)", script.data)
        self.assertIn(b"stopLiveVoice()", script.data)
        stylesheet.close()
        script.close()

    def test_vercel_qdrant_snapshot_is_copied_to_temporary_storage(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as destination:
            source_path = Path(source)
            (source_path / "meta.json").write_text("{}", encoding="utf-8")
            (source_path / ".lock").write_text("lock", encoding="utf-8")
            collection = source_path / "collection"
            collection.mkdir()
            (collection / "storage.sqlite").write_bytes(b"snapshot")

            with patch.dict(os.environ, {"VERCEL": "1"}), patch.object(
                chat_app,
                "DEFAULT_STORAGE",
                source_path,
            ), patch("chat_app.tempfile.gettempdir", return_value=destination):
                runtime_path = chat_app._runtime_storage_path()

            self.assertEqual(runtime_path, Path(destination) / "youtube-rag-qdrant")
            self.assertTrue((runtime_path / "collection" / "storage.sqlite").is_file())
            self.assertFalse((runtime_path / ".lock").exists())

    def test_invalid_mode_is_rejected(self):
        response = self.client.post(
            "/api/chat",
            json={"message": "Test question", "mode": "everything"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("basic or advanced", response.get_json()["error"])

    def test_chat_renders_all_sources_without_calling_gemini(self):
        sources = [
            {
                "ref": f"S{index}",
                "kind": "Video metadata",
                "title": f"Source {index}",
                "url": f"https://www.youtube.com/watch?v=video-{index}",
                "language": "",
                "timestamp": "",
                "excerpt": f"Excerpt {index}",
                "content": f"Content {index}",
                "context": f"[S{index}] Source {index}",
                "score": index / 10,
            }
            for index in range(1, 9)
        ]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}), patch.object(
            chat_app,
            "get_gemini_client",
            side_effect=AssertionError("Text chat must not call Gemini"),
        ), patch.object(
            chat_app,
            "generate_answer",
            side_effect=AssertionError("Text chat must not generate an LLM answer"),
        ), patch.object(
            chat_app,
            "retrieve_sources",
            return_value=sources,
        ):
            response = self.client.post(
                "/api/chat",
                json={
                    "message": "Show all videos",
                    "mode": "basic",
                    "history": [],
                },
            )

        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["answer"], "")
        self.assertEqual(payload["answer_html"], "")
        self.assertEqual(
            [source["ref"] for source in payload["sources"]],
            [f"S{index}" for index in range(1, 9)],
        )
        self.assertEqual(payload["sources"][-1]["title"], "Source 8")
        self.assertEqual(payload["sources"][0]["score"], 0.1)
        self.assertNotIn("context", payload["sources"][0])

    def test_suggestion_selects_one_source_from_the_top_ten(self):
        sources = [
            {
                "ref": f"S{index}",
                "kind": "Video metadata",
                "title": f"Source {index}",
                "url": f"https://www.youtube.com/watch?v=video-{index}",
                "language": "",
                "timestamp": "",
                "excerpt": f"Excerpt {index}",
                "content": f"Content {index}",
                "context": f"[S{index}] Source {index}: Content {index}",
                "score": 1 - index / 100,
            }
            for index in range(1, 13)
        ]
        query = "What do these videos say about index funds?"
        with patch.object(
            chat_app,
            "retrieve_sources",
            return_value=sources,
        ) as retrieval, patch.object(
            chat_app,
            "generate_answer",
            return_value="[S3] This source is the strongest place to start for the query.",
        ) as generate:
            response = self.client.post(
                "/api/suggest",
                json={"query": query, "mode": "basic"},
            )

        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["reviewed_count"], 10)
        self.assertEqual(payload["source"]["ref"], "S3")
        self.assertEqual(payload["source"]["title"], "Source 3")
        self.assertEqual(
            payload["reason"],
            "This source is the strongest place to start for the query.",
        )
        retrieval.assert_called_once_with(query, "basic")
        self.assertEqual(generate.call_args.args[1], [])
        self.assertEqual(generate.call_args.args[2], sources[:10])
        self.assertEqual(generate.call_args.args[0], query)
        self.assertEqual(
            generate.call_args.kwargs["system_instruction"],
            chat_app.AI_SUGGESTION_SYSTEM_INSTRUCTION,
        )

    def test_suggestion_rejects_a_source_outside_the_top_ten(self):
        source = {
            "ref": "S1",
            "kind": "Video metadata",
            "title": "Source 1",
            "url": "https://www.youtube.com/watch?v=video-1",
            "language": "",
            "timestamp": "",
            "excerpt": "Excerpt 1",
            "content": "Content 1",
            "context": "[S1] Source 1: Content 1",
            "score": 1,
        }
        with patch.object(
            chat_app,
            "retrieve_sources",
            return_value=[source],
        ), patch.object(
            chat_app,
            "generate_answer",
            return_value="[S2] This is not a retrieved source.",
        ):
            response = self.client.post(
                "/api/suggest",
                json={"query": "Find a good starting video", "mode": "basic"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("did not select exactly one retrieved source", response.get_json()["error"])

    def test_suggestion_reports_when_no_sources_are_available(self):
        with patch.object(
            chat_app,
            "retrieve_sources",
            return_value=[],
        ), patch.object(
            chat_app,
            "generate_answer",
            side_effect=AssertionError("A suggestion requires retrieved sources"),
        ):
            response = self.client.post(
                "/api/suggest",
                json={"query": "No matching videos", "mode": "basic"},
            )

        self.assertEqual(response.status_code, 404)
        self.assertIn("No matching sources", response.get_json()["error"])

    def test_grouped_citations_are_rendered_as_links(self):
        answer = (
            "The topic is covered in [S1, S2, S9], while [S3] is also relevant "
            "and [S4](http://127.0.0.1:5000/#source-S4) is a model-provided link."
        )

        rendered = chat_app.render_markdown_answer(
            answer,
            [{"ref": "S1"}, {"ref": "S2"}, {"ref": "S3"}, {"ref": "S4"}],
        )

        self.assertIn('<a href="#source-S1">S1</a>', rendered)
        self.assertIn('<a href="#source-S2">S2</a>', rendered)
        self.assertIn('<a href="#source-S3">S3</a>', rendered)
        self.assertIn('<a href="#source-S4">S4</a>', rendered)
        self.assertNotIn('href="#source-S9"', rendered)
        self.assertNotIn("127.0.0.1", rendered)

    def test_answer_generation_sends_retrieved_citations_to_gemini(self):
        source = {
            "ref": "S1",
            "context": "[S1] Transcript — Source video\nRelevant evidence",
        }
        client = Mock()
        client.models.generate_content.return_value.text = "Supported answer [S1]"

        with patch.object(chat_app, "get_gemini_client", return_value=client):
            answer = chat_app.generate_answer("Question", [], [source])

        self.assertEqual(answer, "Supported answer [S1]")
        call = client.models.generate_content.call_args
        self.assertEqual(call.kwargs["model"], chat_app.GEMINI_MODEL)
        self.assertIn("[S1] Transcript", call.kwargs["contents"])
        self.assertIn("YT Assistant", call.kwargs["config"].system_instruction)
        self.assertIn("simple, everyday English", call.kwargs["config"].system_instruction)
        self.assertIn("medium-length answer", call.kwargs["config"].system_instruction)
        self.assertIn("list every matching source", call.kwargs["config"].system_instruction)
        self.assertIsNone(call.kwargs["config"].max_output_tokens)

    def test_live_upstream_url_uses_the_private_api_key(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "private-test-key", "GOOGLE_API_KEY": ""},
        ):
            url = chat_app._live_upstream_url()

        self.assertIn("BidiGenerateContent", url)
        self.assertIn("key=private-test-key", url)
        self.assertNotIn("access_token", url)

    def test_live_proxy_sends_upstream_bytes_as_utf8_text(self):
        message = chat_app._live_proxy_message(b'{"setupComplete":{}}')

        self.assertEqual(message, '{"setupComplete":{}}')

    def test_live_tool_allows_the_model_to_speak_during_research(self):
        self.assertEqual(
            chat_app.LIVE_TOOL_DECLARATION["behavior"],
            "NON_BLOCKING",
        )
        self.assertIn(
            "I'm working on the research part.",
            chat_app.LIVE_SYSTEM_INSTRUCTION,
        )

    def test_live_tool_returns_cited_knowledge_evidence(self):
        sources = [
            {
                "ref": "S1",
                "kind": "Transcript",
                "title": "Nifty 50 guide",
                "url": "https://www.youtube.com/watch?v=nifty",
                "language": "en",
                "timestamp": "01:20",
                "excerpt": "Nifty 50 explanation",
                "content": "Nifty 50 explanation",
                "score": 0.091234,
            }
        ]
        with patch.object(chat_app, "retrieve_sources", return_value=sources):
            response = self.client.post(
                "/api/live/tool",
                json={
                    "name": "search_knowledge_base",
                    "arguments": {"query": "Nifty 50", "mode": "advanced"},
                },
            )

        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(payload["result"]["found"])
        self.assertEqual(payload["result"]["evidence"][0]["ref"], "S1")
        self.assertEqual(payload["sources"][0]["title"], "Nifty 50 guide")
        self.assertEqual(payload["sources"][0]["score"], 0.091234)

    def test_live_tool_rejects_unknown_functions(self):
        response = self.client.post(
            "/api/live/tool",
            json={"name": "delete_everything", "arguments": {}},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("not available", response.get_json()["error"])

    def test_markdown_is_rendered_and_untrusted_html_is_removed(self):
        answer = (
            "## Findings\n\n"
            "Supported by [S1]. **Important.**\n\n"
            "[unsafe](javascript:alert(1))\n\n"
            "<script>alert(1)</script>"
        )

        rendered = chat_app.render_markdown_answer(answer, [{"ref": "S1"}])

        self.assertIn("<h2>Findings</h2>", rendered)
        self.assertIn('<a href="#source-S1">S1</a>', rendered)
        self.assertIn("<strong>Important.</strong>", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("javascript:", rendered)

    def test_source_links_only_allow_youtube_hosts(self):
        record = {
            "title": "Metadata title",
            "search_text": "Metadata content",
            "youtube_url": "javascript:alert(1)",
        }

        source = chat_app._make_source(record, 1, "Video metadata")

        self.assertEqual(source["url"], "")

    def test_metadata_hybrid_ranker_includes_title_and_description(self):
        class FakeEncoder:
            def __init__(self):
                self.calls = []

            def encode(self, texts, input_type, batch_size):
                if batch_size < 1:
                    raise ValueError("batch_size must be positive")
                self.calls.append((input_type, len(texts)))
                return [[1.0] + [0.0] * (VECTOR_SIZE - 1) for _ in texts]

        records = [
            {
                "video_id": "exact-title",
                "title": "Flexi Cap Funds Explained",
                "description": "",
                "search_text": "Title: Flexi Cap Funds Explained",
            },
            {
                "video_id": "synonym-title",
                "title": "Flexible Fund Investing",
                "description": "",
                "search_text": "Title: Flexible Fund Investing",
            },
            {
                "video_id": "description-match",
                "title": "Market Outlook",
                "description": "Flexi cap funds explained",
                "search_text": "Title: Market Outlook Description: Flexi cap funds explained",
            },
            {
                "video_id": "unrelated-title",
                "title": "Retirement Planning",
                "description": "Retirement savings guidance",
                "search_text": "Title: Retirement Planning Description: Retirement savings guidance",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            client = QdrantClient(path=directory)
            try:
                ensure_collection(client, METADATA_COLLECTION, reset=False)
                ensure_collection(client, TRANSCRIPT_COLLECTION, reset=False)
                client.upsert(
                    METADATA_COLLECTION,
                    points=[
                        models.PointStruct(
                            id=index + 1,
                            vector=_point_vector([1.0] + [0.0] * (VECTOR_SIZE - 1)),
                            payload=record,
                        )
                        for index, record in enumerate(records)
                    ],
                    wait=True,
                )
                ensure_payload_indexes(client)
                encoder = FakeEncoder()
                results = chat_app._search_metadata(
                    client,
                    encoder,
                    "Can you give me vids of flexi cap funds?",
                )
                title_only_results = chat_app._search_metadata(
                    client,
                    encoder,
                    "Can you give me vids of flexi cap funds?",
                    include_descriptions=False,
                )
            finally:
                client.close()

        self.assertEqual(
            {result["video_id"] for result in results},
            {
                "exact-title",
                "synonym-title",
                "description-match",
                "unrelated-title",
            },
        )
        self.assertEqual(encoder.calls, [("query", 1)])
        self.assertIn("exact-title", {result["video_id"] for result in title_only_results})
        self.assertNotIn(
            "description-match",
            {result["video_id"] for result in title_only_results},
        )
        description_result = next(
            result for result in results if result["video_id"] == "description-match"
        )
        unrelated_result = next(
            result for result in results if result["video_id"] == "unrelated-title"
        )
        self.assertGreater(description_result["score"], unrelated_result["score"])
        self.assertEqual(
            [result["score"] for result in results],
            sorted((result["score"] for result in results), reverse=True),
        )

    def test_basic_retrieval_queries_metadata_only(self):
        metadata_record = {
            "score": 0.1,
            "title": "Metadata title",
            "search_text": "Metadata title and description",
            "youtube_url": "https://www.youtube.com/watch?v=video-1",
        }
        with patch.object(
            chat_app,
            "get_rag_resources",
            return_value=(object(), object()),
        ), patch.object(
            chat_app,
            "_search_metadata",
            return_value=[metadata_record],
        ) as search:
            sources = chat_app.retrieve_sources("question", "basic")

        search.assert_called_once()
        self.assertEqual(search.call_args.args[2], "question")
        self.assertFalse(search.call_args.kwargs["include_descriptions"])
        self.assertEqual(sources[0]["kind"], "Video metadata")
        self.assertEqual(sources[0]["content"], "Metadata title")

    def test_advanced_retrieval_queries_transcripts_and_metadata(self):
        transcript_record = {
            "score": 0.09,
            "video_title": "Transcript title",
            "text": "Transcript detail",
            "search_text": "Transcript detail",
            "language": "hi",
            "youtube_url": "https://www.youtube.com/watch?v=video-1&t=10s",
        }
        metadata_record = {
            "score": 0.1,
            "title": "Metadata title",
            "search_text": "Metadata detail",
            "youtube_url": "https://www.youtube.com/watch?v=video-1",
        }
        with patch.object(
            chat_app,
            "get_rag_resources",
            return_value=(object(), object()),
        ), patch.object(
            chat_app,
            "search_collection",
            return_value=[transcript_record],
        ) as search, patch.object(
            chat_app,
            "_search_metadata",
            return_value=[metadata_record],
        ) as title_search:
            sources = chat_app.retrieve_sources("question", "advanced", "hi")

        search.assert_called_once()
        self.assertEqual(search.call_args.args[2], TRANSCRIPT_COLLECTION)
        self.assertIsNone(search.call_args.args[4])
        self.assertEqual(search.call_args.kwargs["language"], "hi")
        self.assertFalse(search.call_args.kwargs["apply_relevance_threshold"])
        title_search.assert_called_once()
        self.assertEqual(title_search.call_args.args[2], "question")
        self.assertEqual(
            [source["kind"] for source in sources],
            ["Video metadata", "Transcript"],
        )

    def test_retrieval_keeps_all_results_beyond_context_budget(self):
        records = [
            {
                "score": 0.1,
                "title": f"Source {index}",
                "search_text": "Evidence " * 300,
            }
            for index in range(6)
        ]
        with patch.object(
            chat_app,
            "get_rag_resources",
            return_value=(object(), object()),
        ), patch.object(
            chat_app,
            "_search_metadata",
            return_value=records,
        ), patch.object(
            chat_app,
            "search_collection",
            return_value=[],
        ):
            sources = chat_app.retrieve_sources("question", "advanced")

        self.assertEqual(len(sources), 6)
        self.assertGreater(sum(len(source["context"]) for source in sources), 12_000)
        self.assertTrue(all(source["context"].endswith(source["content"]) for source in sources))
        self.assertEqual(
            [source["content"] for source in sources],
            [record["search_text"].strip() for record in records],
        )

    def test_retrieval_includes_only_scores_strictly_above_minimum(self):
        records = [
            {"score": 0.088, "title": "At the threshold", "search_text": "Content"},
            {"score": 0.088001, "title": "Above the threshold", "search_text": "Content"},
            {"score": 0.08, "title": "Below the threshold", "search_text": "Content"},
        ]
        with patch.object(
            chat_app,
            "get_rag_resources",
            return_value=(object(), object()),
        ), patch.object(
            chat_app,
            "_search_metadata",
            return_value=records,
        ):
            sources = chat_app.retrieve_sources("question", "basic")

        self.assertEqual([source["title"] for source in sources], ["Above the threshold"])
        self.assertEqual(sources[0]["score"], 0.088001)


if __name__ == "__main__":
    unittest.main()
