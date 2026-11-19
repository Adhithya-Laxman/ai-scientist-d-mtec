"""Request logs keep page images once, by hash ID; readers still get the full payload."""

import json
from pathlib import Path
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.storage import IMAGE_REFERENCE, IMAGE_STORE, compact_images, read_json, write_json

IMAGE_A = "data:image/png;base64," + "A" * 5000
IMAGE_B = "data:image/png;base64," + "B" * 5000


def payload(*images):
    return {"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "solve"}] + [
        {"type": "image_url", "image_url": {"url": image}} for image in images]}]}


class RequestImageStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.results = Path(self.temporary.name).resolve() / "results"
        self.store = self.results / IMAGE_STORE
        self.log = self.results / "run-1" / "attempts" / "job" / "1.metadata.json"

    def tearDown(self):
        self.temporary.cleanup()

    def test_round_trip_restores_the_exact_payload_and_stores_each_image_once(self):
        attempt = {"number": 1, "request_payload": payload(IMAGE_A, IMAGE_B), "next_request_payload": payload(IMAGE_A, IMAGE_B)}
        write_json(self.log, compact_images(self.store, attempt))
        second = self.log.with_name("2.metadata.json")
        write_json(second, compact_images(self.store, attempt))
        self.assertEqual(read_json(self.log), attempt)
        self.assertEqual(read_json(second), attempt)
        self.assertEqual(len(list(self.store.glob("*.txt"))), 2)
        self.assertLess(self.log.stat().st_size, 2000)
        self.assertNotIn("base64", self.log.read_text())
        self.assertIn(IMAGE_REFERENCE, self.log.read_text())

    def test_old_logs_with_embedded_images_and_logs_without_images_read_unchanged(self):
        old = {"request_payload": payload(IMAGE_A)}
        write_json(self.log, old)
        self.assertEqual(read_json(self.log), old)
        plain = {"request_payload": payload(), "note": "data:image/short"}
        self.assertEqual(compact_images(self.store, plain), plain)
        self.assertFalse(self.store.exists())

    def test_missing_or_changed_image_is_an_error_not_a_silent_gap(self):
        write_json(self.log, compact_images(self.store, {"request_payload": payload(IMAGE_A)}))
        image = next(self.store.glob("*.txt"))
        image.write_text(IMAGE_B)
        with self.assertRaises(PipelineError):
            read_json(self.log)
        image.unlink()
        with self.assertRaises(PipelineError):
            read_json(self.log)

    def test_reference_text_is_valid_json_and_small(self):
        compact = compact_images(self.store, {"request_payload": payload(IMAGE_A)})
        reference = compact["request_payload"]["messages"][0]["content"][1]["image_url"]["url"]
        self.assertTrue(reference.startswith(IMAGE_REFERENCE))
        self.assertEqual(len(reference), len(IMAGE_REFERENCE) + 64)
        json.dumps(compact)


if __name__ == "__main__":
    unittest.main()
