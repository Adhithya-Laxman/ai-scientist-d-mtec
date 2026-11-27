"""Synthetic request images only; no provider calls or project documents."""
import json
from pathlib import Path
import subprocess
import tempfile
import tracemalloc
import unittest

from ai_scientist import PipelineError
from ai_scientist.results import RunStore
from ai_scientist.storage import read_json, write_json


class ImageStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('results/\ndata/\n')

    def test_attempts_share_one_image_and_load_the_exact_original_request(self):
        image = 'data:image/png;base64,c3ludGhldGlj'
        payload = {'model': 'synthetic', 'messages': [{'content': [
            {'type': 'image_url', 'image_url': {'url': image}},
            {'type': 'image_url', 'image_url': {'url': image}}]}]}
        attempt = {'request_payload': payload, 'next_request_payload': payload}
        with_store = RunStore(self.repo, 'synthetic-images', {})
        self.addCleanup(with_store.close)
        for number in (1, 2):
            with_store.save_attempt('a'*64, number, attempt)
        paths = sorted(with_store.directory.glob('attempts/*/*.metadata.json'))
        for path in paths:
            self.assertNotIn(image, path.read_text())
            self.assertEqual(read_json(path), attempt)
        self.assertEqual(len(list((self.repo/'results/request-images').glob('*/*.gz'))), 1)
        self.assertEqual(attempt['request_payload'], payload)

    def test_nested_serialized_request_is_compacted_and_restored(self):
        image = 'data:image/jpeg;base64,ZmFrZQ=='
        original = {'body': json.dumps({'images': [image, image]})}
        path = self.repo/'results/synthetic-preflight/token.json'
        write_json(path, original)
        self.assertNotIn(image, path.read_text())
        self.assertEqual(read_json(path), original)

    def test_list_and_string_roots_share_images_and_restore_their_exact_types(self):
        image = 'data:image/png;base64,c3ludGhldGlj'
        values = [[{'image':image}, image], 'Before '+image+' after', [], 'No image']
        for index, value in enumerate(values):
            path = self.repo/'results/root-types'/f'{index}.json'
            write_json(path, value)
            stored = json.loads(path.read_text())
            self.assertNotIn(image, path.read_text())
            self.assertEqual(read_json(path), value)
            if index < 2:
                self.assertEqual(stored['_local_image_store'], 2)
        self.assertEqual(len(list((self.repo/'results/request-images').glob('*/*.gz'))), 1)

    def test_escaped_slash_uris_restore_exact_serialized_json_and_literal_escaping(self):
        image = 'data:image/png;base64,/w=='
        escaped = image.replace('/', '\\/')
        value = [{'body':json.dumps({'url':image}).replace('/', '\\/')}, escaped, escaped]
        path = self.repo/'results/escaped.json'
        write_json(path, value)
        self.assertNotIn('data:image', path.read_text())
        self.assertEqual(read_json(path), value)
        self.assertEqual(len(list((self.repo/'results/request-images').glob('*/*.gz'))), 1)

    def test_large_image_compaction_does_not_allocate_regex_state_per_base64_character(self):
        image = 'data:image/png;base64,'+'A'*1_000_000
        path = self.repo/'results/large-image.json'
        tracemalloc.start()
        try:
            write_json(path, [image])
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 32*1024**2)
        self.assertEqual(read_json(path), [image])

    def test_missing_or_corrupt_image_refuses_replay(self):
        path = self.repo/'results/synthetic-preflight/token.json'
        write_json(path, {'image': 'data:image/png;base64,ZmFrZQ=='})
        blob = next((self.repo/'results/request-images').glob('*/*.gz'))
        blob.write_bytes(b'corrupt')
        with self.assertRaises(PipelineError):
            read_json(path)
        blob.unlink()
        with self.assertRaises(PipelineError):
            read_json(path)

    def test_invalid_reference_and_unresolved_checkpoint_are_rejected(self):
        path = self.repo/'results/synthetic-preflight/token.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'_local_image_store': 1, 'image': 'local-image:sha256:bad'}))
        with self.assertRaises(PipelineError):
            read_json(path)
        with self.assertRaises(PipelineError):
            write_json(path, {'_local_image_store': 1})

    def test_image_store_cannot_follow_a_symlink(self):
        (self.repo/'results').mkdir()
        (self.repo/'results/request-images').symlink_to(self.repo/'elsewhere')
        with self.assertRaises(PipelineError):
            write_json(self.repo/'results/test.json', {'image': 'data:image/png;base64,ZmFrZQ=='})

    def test_legacy_partial_wire_is_not_replaced_by_compressed_evidence(self):
        store=RunStore(self.repo,'legacy-wire',{})
        self.addCleanup(store.close)
        wire=store.directory/'attempts'/('a'*64)/'1.stream.sse'
        wire.parent.mkdir(parents=True);wire.write_bytes(b'original incomplete synthetic stream')
        with self.assertRaises(FileExistsError):
            store.save_attempt('a'*64,1,dict(wire_response_body=b'different synthetic stream'))
        self.assertEqual(wire.read_bytes(),b'original incomplete synthetic stream')
        self.assertFalse(wire.with_suffix('.sse.gz').exists())


if __name__ == '__main__':
    unittest.main()
