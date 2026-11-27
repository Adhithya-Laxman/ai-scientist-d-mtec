"""Figure descriptions use invented pages and mocked preparation calls only."""
import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist_harness import stage


class FigureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        self.calls = []
        self.response = {'figures': [{'page': 1, 'description': 'Invented x-axis: time; y-axis: blue tokens.'},
                                     {'page': 2, 'description': 'Invented red line.'}]}
        self.execution = SimpleNamespace()
        async def call(source, paper, author, name, prompt, validate):
            self.calls.append((paper, author, prompt))
            self.assertEqual(paper.mode, 'images')
            self.assertNotIn('REFERENCE_SECRET', prompt + paper.markdown)
            await asyncio.sleep(0)
            return validate(self.response)
        self.pipeline = SimpleNamespace(repo=self.repo, execution=self.execution, author='qwen3.8-27b',
            limits={}, call=call)
        self.paper = PreparedPaper('invented', 'dual', 'Invented question pages.',
            (Path('one.png'), Path('two.png')), 'invented', (b'page-one', b'page-two'))
        self.source = self.repo/'data/question.md'; self.source.parent.mkdir(); self.source.write_text(self.paper.markdown)

    async def test_cache_shared_across_variants_and_invalidated_by_images_or_prompt(self):
        from unittest.mock import patch
        packets = await asyncio.gather(*(stage._figure_descriptions(self.pipeline, self.source, self.paper, 2) for _ in range(3)))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(packets[0]['status'], 'available')
        self.assertTrue(all(p == packets[0] for p in packets))
        await stage._figure_descriptions(self.pipeline, self.source, replace(self.paper,
            image_data=(b'new-page', b'page-two')), 2)
        self.assertEqual(len(self.calls), 2)
        with patch.object(stage.harness_prompts, 'FIGURE_DESCRIPTIONS', 'Changed invented prompt'):
            await stage._figure_descriptions(self.pipeline, self.source, self.paper, 2)
        self.assertEqual(len(self.calls), 3)

    async def test_unavailable_is_cached_and_text_only_paper_spends_no_call(self):
        async def failure(*args):
            self.calls.append('failed')
            raise PipelineError('Invented preparation failure')
        self.pipeline.call = failure
        for _ in range(2):
            packet = await stage._figure_descriptions(self.pipeline, self.source, self.paper, 2)
            self.assertEqual(packet['status'], 'unavailable')
        self.assertEqual(len(self.calls), 1)
        packet = await stage._figure_descriptions(self.pipeline, self.source,
            replace(self.paper, images=(), image_data=(), mode='markdown'), 2)
        self.assertEqual(packet['status'], 'no_images')
        self.assertEqual(len(self.calls), 1)

    async def test_descriptions_only_reach_text_models_and_selected_pages(self):
        packet = await stage._figure_descriptions(self.pipeline, self.source, self.paper, 2)
        text = stage._figure_paper(self.paper, packet, 'qwen3-8b', [1])
        self.assertIn('blue tokens', text.markdown)
        self.assertNotIn('red line', text.markdown)
        self.assertIn('may contain errors', text.markdown)
        self.assertNotEqual(text.fingerprint, self.paper.fingerprint)
        self.assertEqual(self.paper.markdown, 'Invented question pages.')
        self.assertIs(stage._figure_paper(self.paper, packet, 'qwen3.8-27b', [1]), self.paper)
        self.assertIs(stage._figure_paper(self.paper, {'status':'unavailable','figures':[]}, 'qwen3-8b', [1]), self.paper)

    async def test_corrupt_cache_is_rejected_without_another_model_call(self):
        import json
        packet = await stage._figure_descriptions(self.pipeline, self.source, self.paper, 2)
        path = self.repo/packet['cache']['path']
        cached = json.loads(path.read_text()); cached['figures'][0]['description'] = 'Changed content'
        path.write_text(json.dumps(cached))
        with self.assertRaisesRegex(PipelineError, 'checkpoint changed'):
            await stage._figure_descriptions(self.pipeline, self.source, self.paper, 2)
        self.assertEqual(len(self.calls), 1)

    async def test_nonvision_author_and_missing_image_data_do_not_generate(self):
        self.pipeline.author = 'qwen3-8b'
        packet = await stage._figure_descriptions(self.pipeline, self.source, self.paper, 2)
        self.assertEqual(packet['status'], 'author_has_no_vision')
        self.assertFalse(self.calls)
        self.pipeline.author = 'qwen3.8-27b'
        with self.assertRaisesRegex(PipelineError, 'every original question-page image'):
            await stage._figure_descriptions(self.pipeline, self.source,
                replace(self.paper, image_data=(b'one-page',)), 2)

    def test_invalid_pages_and_empty_descriptions_are_rejected(self):
        for figure in [{'page': True, 'description':'Invented'}, {'page':3,'description':'Invented'},
                       {'page':1,'description':' '}, {'page':1,'description':42}]:
            with self.subTest(figure=figure), self.assertRaises(PipelineError):
                stage._check_figures({'figures':[figure]}, 2)
