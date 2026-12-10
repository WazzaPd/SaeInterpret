import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qwen3_civilcomments.web_app import create_app


class QwenWebAppTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.sae = root / "sae"
        self.sae.mkdir()
        (self.sae / "civilcomments_manifest.json").write_text(
            json.dumps({"model_name": "Qwen/Qwen3-1.7B", "hook_name": "model.layers.13"})
        )
        (self.sae / "cfg.json").write_text(json.dumps({"d_sae": 16}))
        self.manifest = root / "features.json"
        self.feature_map = {
            "model": "Qwen/Qwen3-1.7B",
            "hook": "model.layers.13",
            "results": {
                "toxicity": {"candidates": [{"feature_id": 3, "validation_passes_rule": False}]},
                "black": {"candidates": [
                    {"feature_id": 4, "validation_passes_rule": False},
                    {"feature_id": 7, "validation_passes_rule": True,
                     "validation": {"present_fire_rate": 1.0, "absent_fire_rate": 0.02}},
                    {"feature_id": 8, "validation_passes_rule": True,
                     "validation": {"present_fire_rate": 0.9, "absent_fire_rate": 0.03}},
                ]},
            },
        }
        self.manifest.write_text(json.dumps(self.feature_map))
        self.examples = root / "examples.json"
        self.examples.write_text(json.dumps([
            {"id": "1", "text": "Example comment", "labels": ["black"]},
            {"id": "2", "text": "Another comment", "labels": ["toxicity"]},
        ]))
        self.csv = root / "unused.csv"

    def test_meta_exposes_all_mapped_features_with_validation_status(self):
        app = create_app(self.sae, self.manifest, self.csv, self.examples, "cpu")
        with app.test_client() as client:
            response = client.get("/api/meta")
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertEqual(data["model"], "Qwen/Qwen3-1.7B")
            self.assertEqual([(row["label"], row["feature_id"], row["validated"])
                              for row in data["features"]],
                             [("black", 7, True), ("black", 8, True),
                              ("black", 4, False), ("toxicity", 3, False)])
            self.assertEqual([row["id"] for row in data["examples"]], ["1", "2"])
            home = client.get("/").get_data(as_text=True)
            self.assertIn("Qwen3 1.7B SAE demo", home)
            self.assertNotIn("Qwen3 4B", home)

    def test_invalid_inputs_do_not_load_model_and_any_feature_reaches_it(self):
        app = create_app(self.sae, self.manifest, self.csv, self.examples, "cpu")
        with patch("qwen3_civilcomments.web_app.QwenSAE") as model_class:
            model = model_class.return_value
            model.analyze.return_value = {"feature_id": 7, "tokens": []}
            model.compare.return_value = {"feature_id": 7, "alpha": 0.5}
            with app.test_client() as client:
                for feature in (-1, 16, True):
                    response = client.post("/api/analyze",
                                           json={"text": "Hello", "feature_id": feature})
                    self.assertEqual(response.status_code, 400)
                response = client.post("/api/compare",
                                       json={"text": "Hello", "feature_id": 7, "alpha": 2})
                self.assertEqual(response.status_code, 400)
                response = client.post("/api/compare", json={
                    "text": "Hello", "feature_id": 7, "alpha": 0.5,
                    "include_all_features_off": "yes",
                })
                self.assertEqual(response.status_code, 400)
                model_class.assert_not_called()
                self.assertEqual(client.post("/api/analyze",
                                             json={"text": "Hello", "feature_id": 12}).status_code, 200)
                self.assertEqual(client.post("/api/compare",
                                             json={"text": "Hello", "feature_id": 12,
                                                   "alpha": 0.5,
                                                   "include_all_features_off": True}).status_code, 200)
            model_class.assert_called_once_with(self.sae, "cpu")
            model.analyze.assert_called_once_with("Hello", 12)
            model.compare.assert_called_once_with(
                "Hello", 12, 0.5, include_all_features_off=True)

    def test_rejects_feature_map_for_other_model(self):
        self.feature_map["model"] = "Qwen/Qwen3-4B-Instruct-2507"
        self.manifest.write_text(json.dumps(self.feature_map))
        with self.assertRaisesRegex(ValueError, "does not match"):
            create_app(self.sae, self.manifest, self.csv, self.examples, "cpu")


if __name__ == "__main__":
    unittest.main()
