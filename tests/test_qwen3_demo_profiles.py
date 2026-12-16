import json
import tempfile
import unittest
from pathlib import Path

from qwen3_civilcomments.demo_profiles import demo_paths


class DemoProfileTests(unittest.TestCase):
    def test_auto_keeps_downloaded_standard_demo_until_matryoshka_bundle_is_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(demo_paths(root)["profile"], "standard")
            mat = demo_paths(root, "matryoshka")
            files = [mat["sae"] / "sae_weights.safetensors", mat["manifest"],
                     mat["examples"], mat["demo_comments"]]
            for file in files[:-1]:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("test")
            self.assertEqual(demo_paths(root)["profile"], "standard")
            files[-1].write_text("test")
            selected = demo_paths(root)
            self.assertEqual(selected["profile"], "matryoshka")
            self.assertEqual(selected["manifest"], mat["manifest"])
            self.assertNotEqual(selected["index"], demo_paths(root, "standard")["index"])
            self.assertEqual(demo_paths(root, "standard")["profile"], "standard")

    def test_explicit_sae_selects_matching_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sae = root / "custom"
            sae.mkdir()
            (sae / "cfg.json").write_text(json.dumps({
                "architecture": "jumprelu", "metadata": {
                    "training_architecture": "matryoshka_batchtopk"}}))
            selected = demo_paths(root, sae_path=sae)
            self.assertEqual(selected["profile"], "matryoshka")
            self.assertEqual(selected["sae"], sae)
