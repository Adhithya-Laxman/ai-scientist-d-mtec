"""A missing GPU must not silently start expensive CPU embedding work."""

import importlib.util
import unittest

from ai_scientist import PipelineError
from ai_scientist_harness.local_vision import LocalVisualEncoder


class LocalVisionTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch environment")
    def test_encoder_requires_cuda_instead_of_falling_back_to_cpu(self):
        import torch
        if torch.cuda.is_available():
            self.skipTest("This check needs a CPU-only environment")
        with self.assertRaisesRegex(PipelineError, "CUDA"):
            LocalVisualEncoder(revision="invented-revision")
