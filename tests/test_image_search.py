"""Tests for cast likeness Google image search helpers."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from storyboard import image_search as ims  # noqa: E402


class ImageSearchSessionTests(unittest.TestCase):
    def tearDown(self) -> None:
        ims._SESSIONS.clear()

    def test_resolve_requires_live_session(self) -> None:
        with self.assertRaises(KeyError):
            ims.resolve_search_result_url("missing", "x")

    def test_session_roundtrip(self) -> None:
        fake = {
            "items": [
                {
                    "title": "Actor face",
                    "link": "https://example.com/a.jpg",
                    "image": {
                        "thumbnailLink": "https://example.com/t.jpg",
                        "width": 400,
                        "height": 400,
                        "contextLink": "https://example.com/",
                    },
                }
            ]
        }

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                import json

                return json.dumps(fake).encode("utf-8")

        with patch.dict(
            "os.environ",
            {"GOOGLE_CSE_API_KEY": "k", "GOOGLE_CSE_CX": "cx"},
            clear=False,
        ), patch("urllib.request.urlopen", return_value=_Resp()):
            out = ims.search_google_images("Demo Actor")
        self.assertTrue(out["session_id"])
        self.assertEqual(out["count"], 1)
        rid = out["results"][0]["id"]
        url = ims.resolve_search_result_url(out["session_id"], rid)
        self.assertEqual(url, "https://example.com/a.jpg")

    def test_blocks_localhost_download(self) -> None:
        with self.assertRaises(ValueError):
            ims.download_public_image("http://127.0.0.1/secret.png")


if __name__ == "__main__":
    unittest.main()
