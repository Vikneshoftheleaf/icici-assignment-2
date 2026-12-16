import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import chat_app
from build_knowledge_base import METADATA_COLLECTION, TRANSCRIPT_COLLECTION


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
        self.assertIn(b"gemini-3.5-flash-lite", response.data)
        self.assertIn(b'id="source-drawer"', response.data)
        self.assertIn(b'id="voice-button"', response.data)
        self.assertIn(b'id="composer-hint" role="status" aria-live="polite"', response.data)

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

    def test_missing_gemini_key_is_reported_without_loading_the_index(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}), patch.object(
            chat_app,
            "get_rag_resources",
            side_effect=AssertionError("RAG resources should not load without an API key"),
        ):
            response = self.client.post(
                "/api/chat",
                json={"message": "Test question", "mode": "basic"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("GEMINI_API_KEY", response.get_json()["error"])

    def test_invalid_mode_is_rejected(self):
        response = self.client.post(
            "/api/chat",
            json={"message": "Test question", "mode": "everything"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("basic or advanced", response.get_json()["error"])

    def test_chat_returns_answer_and_public_source_citations(self):
        sources = [
            {
                "ref": "S1",
                "kind": "Transcript",
                "title": "Unused source",
                "url": "https://www.youtube.com/watch?v=unused",
                "language": "en",
                "timestamp": "00:10",
                "excerpt": "Not cited",
                "content": "Not cited",
                "context": "[S1] Transcript — Unused source\nNot cited",
            },
            {
                "ref": "S2",
                "kind": "Transcript",
                "title": "Cited source",
                "url": "https://www.youtube.com/watch?v=cited",
                "language": "en",
                "timestamp": "00:20",
                "excerpt": "Relevant transcript excerpt",
                "content": "Relevant transcript excerpt",
                "context": "[S2] Transcript — Cited source\nRelevant transcript excerpt",
            },
        ]
        with patch.object(chat_app, "get_gemini_client"), patch.object(
            chat_app,
            "retrieve_sources",
            return_value=sources,
        ), patch.object(
            chat_app,
            "generate_answer",
            return_value="The answer is supported by these clips [S1, S2], not [S99].",
        ):
            response = self.client.post(
                "/api/chat",
                json={
                    "message": "What is mentioned?",
                    "mode": "advanced",
                    "history": [],
                },
            )

        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            payload["answer"],
            "The answer is supported by these clips [S1, S2], not [S99].",
        )
        self.assertEqual([source["ref"] for source in payload["sources"]], ["S1", "S2"])
        self.assertEqual(payload["sources"][1]["title"], "Cited source")
        self.assertNotIn("context", payload["sources"][0])
        self.assertIn('href="#source-S2"', payload["answer_html"])
        self.assertIn('href="#source-S1"', payload["answer_html"])
        self.assertNotIn('href="#source-S99"', payload["answer_html"])

    def test_only_cited_retrieved_sources_are_selected(self):
        sources = [{"ref": "S1"}, {"ref": "S2"}, {"ref": "S3"}]

        cited_sources = chat_app._cited_sources(
            "First [S3, S1], then [S3] again and unknown [S9].",
            sources,
        )

        self.assertEqual(cited_sources, [{"ref": "S3"}, {"ref": "S1"}])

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
        self.assertEqual(
            call.kwargs["config"].max_output_tokens,
            chat_app.MAX_OUTPUT_TOKENS,
        )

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

    def test_basic_retrieval_queries_metadata_only(self):
        metadata_record = {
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
            "search_collection",
            return_value=[metadata_record],
        ) as search:
            sources = chat_app.retrieve_sources("question", "basic")

        search.assert_called_once()
        self.assertEqual(search.call_args.args[2], METADATA_COLLECTION)
        self.assertEqual(sources[0]["kind"], "Video metadata")

    def test_advanced_retrieval_queries_transcripts_and_metadata(self):
        transcript_record = {
            "video_title": "Transcript title",
            "text": "Transcript detail",
            "search_text": "Transcript detail",
            "language": "hi",
            "youtube_url": "https://www.youtube.com/watch?v=video-1&t=10s",
        }
        metadata_record = {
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
            side_effect=[[transcript_record], [metadata_record]],
        ) as search:
            sources = chat_app.retrieve_sources("question", "advanced", "hi")

        self.assertEqual(search.call_count, 2)
        self.assertEqual(search.call_args_list[0].args[2], TRANSCRIPT_COLLECTION)
        self.assertEqual(search.call_args_list[0].kwargs["language"], "hi")
        self.assertEqual(search.call_args_list[1].args[2], METADATA_COLLECTION)
        self.assertEqual([source["kind"] for source in sources], ["Transcript", "Video metadata"])

    def test_retrieval_context_budget_keeps_citations_attached_to_evidence(self):
        record = {
            "title": "Short title",
            "search_text": "Evidence " * 100,
        }
        with patch.object(
            chat_app,
            "get_rag_resources",
            return_value=(object(), object()),
        ), patch.object(
            chat_app,
            "search_collection",
            return_value=[record],
        ), patch.object(chat_app, "MAX_CONTEXT_LENGTH", 100):
            sources = chat_app.retrieve_sources("question", "basic")

        self.assertEqual(len(sources), 1)
        self.assertLessEqual(len(sources[0]["context"]), 100)
        self.assertTrue(sources[0]["context"].endswith(sources[0]["content"]))
        self.assertEqual(sources[0]["excerpt"], sources[0]["content"][:480])


if __name__ == "__main__":
    unittest.main()
