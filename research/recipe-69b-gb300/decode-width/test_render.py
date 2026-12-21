import os
from pathlib import Path
import tempfile
import unittest

import render


class Render(unittest.TestCase):
    @unittest.skipUnless(os.getenv("VLLM_SRC"), "set VLLM_SRC to the pinned checkout")
    def test_overlay_is_separate_and_complete(self):
        src = Path(os.environ["VLLM_SRC"])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "overlay"
            render.build(src, out)
            runner = (out / render.RUNNER).read_text()
            self.assertEqual(runner.count("jm_width.install(self)"), 1)
            self.assertEqual(runner.count("jm_width.sample_logits("), 1)
            self.assertEqual(render.sha((out / render.MHC).read_bytes()), render.TAPPED)
            self.assertEqual((out / render.HELPER).read_bytes(),
                             Path(render.__file__).with_name("width_ops.py").read_bytes())
            with self.assertRaises(FileExistsError):
                render.build(src, out)
            with self.assertRaises(ValueError):
                render.build(out, Path(td) / "patched_twice")
            self.assertFalse((Path(td) / "patched_twice").exists())
