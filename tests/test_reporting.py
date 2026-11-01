"""Local comparative reports contain metrics, never executable untrusted data."""

import json
from pathlib import Path
import tempfile
import unittest

from ai_scientist.reporting import write_html_report


class ReportingTests(unittest.TestCase):
    def test_self_contained_report_preserves_unscored_jobs_and_escapes_embedded_data(self):
        rows = [{"paper_id": "invented", "course": "</script><img src=x onerror=alert(1)>",
                 "model_key": "invented-model", "grading_status": "ungraded", "score_percent": "",
                 "max_points": 10, "input_mode": "markdown", "fallbacks": '["images_rejected_text_fallback"]',
                 "effective_settings": '{"max_tokens":4096}'}]
        with tempfile.TemporaryDirectory() as temporary:
            path = write_html_report(Path(temporary), [], rows)
            text = path.read_text()
            self.assertIn("Leaderboard", text)
            self.assertIn("Score vs request latency", text)
            self.assertIn("Effective settings", text)
            self.assertNotIn(rows[0]["course"], text)
            embedded = text.split('<script id="report-data" type="application/json">', 1)[1].split('</script>', 1)[0]
            self.assertEqual(json.loads(embedded)["rows"], rows)
            self.assertNotIn('<script src=', text)
            self.assertNotIn('<link rel="stylesheet"', text)

    def test_external_reference_is_labelled_separately_without_exposing_the_full_api_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            reference = {"status": "available", "account_tier": "free", "models": {}, "raw": {"unused": "DO_NOT_EMBED_FULL_CATALOGUE"}}
            text = write_html_report(Path(temporary), [], [], reference).read_text()
            self.assertIn("Artificial Analysis reference", text)
            self.assertIn("Hosting speed and pricing are not Swiss AI measurements", text)
            self.assertNotIn("DO_NOT_EMBED_FULL_CATALOGUE", text)


if __name__ == "__main__":
    unittest.main()
