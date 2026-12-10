import json
import tempfile
import unittest
from pathlib import Path

from qwen3_civilcomments.merge_flips import merge


class MergeVerifiedFlipsTests(unittest.TestCase):
    def test_keeps_one_verified_setup_per_comment(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / "first.json", Path(directory) / "second.json"]
            common = {"model": "Qwen/Qwen3-1.7B", "hook": "model.layers.13",
                      "prompt_version": "v2", "feature_map": "features.json",
                      "label_threshold": 0.5}
            for path, alpha, seed in zip(paths, (1.0, 0.5), (42, 43)):
                path.write_text(json.dumps({**common, "split": "public", "seed": seed,
                    "sample_requested": 10,
                    "stats": {"examined": 10, "screened_pairs": 20,
                              "generated_pairs": 1},
                    "examples": [{"split": "public", "id": "7", "seq": 7,
                                  "alpha": alpha}]}))
            result = merge(paths)
            self.assertEqual(result["stats"]["examined"], 20)
            self.assertEqual(len(result["examples"]), 1)
            self.assertEqual(result["examples"][0]["alpha"], 0.5)


if __name__ == "__main__":
    unittest.main()
