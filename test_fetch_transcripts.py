import tempfile
import unittest
from pathlib import Path

from yt_dlp.utils import DownloadError

from fetch_transcripts import fetch_one, is_rate_limit_error, parse_vtt


class FetchTranscriptsTests(unittest.TestCase):
    def test_parse_vtt_preserves_timestamps_and_cleans_markup(self):
        contents = (
            "WEBVTT\n\n"
            "cue-1\n"
            "00:00:01.000 --> 00:00:02.500 align:start\n"
            "Hello <c.green>world</c> &amp; everyone\n\n"
            "00:03.250 --> 00:04.000\n"
            "Next line"
        )

        self.assertEqual(
            parse_vtt(contents),
            [
                {"text": "Hello world & everyone", "start": 1.0, "duration": 1.5},
                {"text": "Next line", "start": 3.25, "duration": 0.75},
            ],
        )

    def test_fetch_one_keeps_existing_transcript_json_shape(self):
        class FakeYDL:
            def extract_info(self, url, download):
                return {
                    "requested_subtitles": {
                        "en": {"filepath": str(subtitle_path)},
                    },
                    "subtitles": {"en": []},
                }

        with tempfile.TemporaryDirectory() as temp_dir:
            subtitle_path = Path(temp_dir) / "video.en.vtt"
            subtitle_path.write_text(
                "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello",
                encoding="utf-8",
            )

            result = fetch_one(FakeYDL(), "video", temp_dir)

        self.assertEqual(result["video_id"], "video")
        self.assertEqual(result["language"], "en")
        self.assertFalse(result["is_generated"])
        self.assertEqual(result["segments"][0]["text"], "Hello")

    def test_rate_limit_errors_are_distinguished_from_normal_failures(self):
        self.assertTrue(
            is_rate_limit_error(
                DownloadError("ERROR: HTTP Error 429: Too Many Requests")
            )
        )
        self.assertTrue(
            is_rate_limit_error(
                DownloadError("ERROR: HTTP Error 403: Forbidden")
            )
        )
        self.assertFalse(
            is_rate_limit_error(DownloadError("ERROR: Video unavailable"))
        )


if __name__ == "__main__":
    unittest.main()
