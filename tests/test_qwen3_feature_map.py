import unittest

from qwen3_civilcomments.feature_map import compact_feature_map


class FeatureMapTests(unittest.TestCase):
    def test_keeps_discovery_top_one_even_if_second_candidate_validates(self):
        primary = {
            "model": "Qwen/Qwen3-1.7B", "hook": "model.layers.13",
            "paper": "paper", "method": "rule", "adaptation": "text",
            "tau": 0.1, "label_threshold": 0.5,
            "per_class": 128, "min_class": 16,
            "results": {"toxicity": {
                "kind": "toxicity_annotation", "status": "validated",
                "candidate_count": 2,
                "discovery_available": {"present": 100},
                "validation_available": {"present": 20},
                "candidates": [
                    {"rank": 1, "feature_id": 7, "validation_passes_rule": False,
                     "discovery": {}, "validation": {}},
                    {"rank": 2, "feature_id": 8, "validation_passes_rule": True,
                     "discovery": {}, "validation": {}},
                ],
            }},
        }
        primary["sae_sha256"] = "a" * 64
        primary["sae"] = "/model/a"
        result = compact_feature_map(primary)
        self.assertEqual(result["sae_sha256"], "a" * 64)
        self.assertEqual(result["results"]["toxicity"]["candidate_count"], 2)
        self.assertEqual([row["feature_id"] for row in
                          result["results"]["toxicity"]["candidates"]], [7])
        self.assertFalse(result["results"]["toxicity"]["candidates"][0]
                         ["validation_passes_rule"])
        override = {**primary, "tau": 0.5, "label_threshold": 0.3,
                    "results": {"toxicity": {
                        **primary["results"]["toxicity"],
                        "candidates": [primary["results"]["toxicity"]["candidates"][1]],
                    }}}
        overridden = compact_feature_map(primary, {"toxicity": override})
        self.assertEqual(overridden["results"]["toxicity"]["tau"], 0.5)
        self.assertEqual(overridden["results"]["toxicity"]["label_threshold"], 0.3)
        self.assertEqual(overridden["results"]["toxicity"]["candidates"][0]
                         ["feature_id"], 8)
        with self.assertRaisesRegex(ValueError, "Invalid override"):
            compact_feature_map(primary, {"toxicity": {**override, "sae_sha256": "b" * 64}})


if __name__ == "__main__":
    unittest.main()
