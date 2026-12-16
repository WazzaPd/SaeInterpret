import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qwen3_civilcomments.comment_index import counts, ensure_index, get_comment, list_comments
from qwen3_civilcomments.download_demo_sae import download
from qwen3_civilcomments.web_app import create_app


class QwenWebAppTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.sae = root / "sae"
        self.sae.mkdir()
        (self.sae / "civilcomments_manifest.json").write_text(
            json.dumps({"model_name": "Qwen/Qwen3-1.7B", "hook_name": "model.layers.13",
                        "prompt_version": "v2"})
        )
        (self.sae / "cfg.json").write_text(json.dumps({"d_sae": 16}))
        self.manifest = root / "features.json"
        self.feature_map = {
            "model": "Qwen/Qwen3-1.7B",
            "hook": "model.layers.13",
            "tau": 0.1,
            "label_threshold": 0.5,
            "results": {
                "toxicity": {"kind": "toxicity_annotation", "status": "validated",
                             "candidates": []},
                "black": {"kind": "identity_mention", "status": "validated",
                          "tau": 0.5, "label_threshold": 0.3,
                          "candidates": [
                    {"rank": 1, "feature_id": 7, "validation_passes_rule": True},
                    {"rank": 2, "feature_id": 8, "validation_passes_rule": False},
                ]},
            },
        }
        self.manifest.write_text(json.dumps(self.feature_map))
        self.train = root / "train.csv"
        self.public = root / "test_public_expanded.csv"
        self.index = root / "comments.sqlite"
        self.examples = root / "verified.json"
        for path, rows, score_field in (
            (self.train, [("1", "First comment", "0.2"),
                          ("2", "Second\ncomment", "0.8")], "target"),
            (self.public, [("7", "Public comment", "0.7")], "toxicity"),
        ):
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["id", "comment_text", score_field])
                writer.writeheader()
                for comment_id, text, score in rows:
                    writer.writerow({"id": comment_id, "comment_text": text,
                                     score_field: score})
        self.examples.write_text(json.dumps({
            "model": "Qwen/Qwen3-1.7B", "hook": "model.layers.13",
            "prompt_version": "v2", "label_threshold": 0.5,
            "stats": {"examined": 10},
            "examples": [
                {"seq": 2, "split": "train", "id": "2", "feature_id": 7,
                 "alpha": 0.5, "judgments": {"original": True,
                                              "reconstruction": True,
                                              "selected_off": False}},
                {"seq": 3, "split": "public", "id": "7", "feature_id": 7,
                 "alpha": 1.0, "judgments": {"original": True,
                                              "reconstruction": True,
                                              "selected_off": False}},
            ],
        }))

    def app(self):
        return create_app(self.sae, self.manifest, self.train, self.public,
                          self.index, "cpu", self.examples)

    def test_index_browses_both_splits_and_handles_multiline_comments(self):
        ensure_index(self.index, {"train": self.train, "public": self.public})
        self.assertEqual(counts(self.index), {"train": 2, "public": 1})
        first = list_comments(self.index, "train", limit=1)
        second = list_comments(self.index, "train", after=first["next_after"], limit=1)
        self.assertEqual(first["comments"][0]["id"], "1")
        self.assertEqual(second["comments"][0]["id"], "2")
        self.assertEqual(get_comment(self.index, second["comments"][0]["seq"])["text"],
                         "Second\ncomment")
        self.assertEqual(list_comments(self.index, "train", "Second")["comments"][0]["id"], "2")
        self.assertEqual(list_comments(self.index, "public", "7")["comments"][0]["id"], "7")
        self.assertEqual(list_comments(self.index, "public", "missing")["comments"], [])
        combined = list_comments(self.index, "all", allowed_seqs={2, 3})
        self.assertEqual([row["id"] for row in combined["comments"]], ["2", "7"])

    def test_meta_and_comment_picker(self):
        app = self.app()
        with app.test_client() as client:
            data = client.get("/api/meta").get_json()
            self.assertEqual(data["model"], "Qwen/Qwen3-1.7B")
            self.assertEqual(data["tau"], 0.1)
            self.assertEqual(data["counts"], {"train": 1, "public": 1})
            self.assertEqual(data["screened"], 10)
            self.assertEqual(data["annotations"][0]["label"], "toxicity")
            self.assertEqual(data["annotations"][0]["candidates"], [])
            self.assertEqual(data["annotations"][1]["tau"], 0.5)
            self.assertEqual(data["annotations"][1]["label_threshold"], 0.3)
            self.assertEqual([(row["feature_id"], row["validated"]) for row in
                              data["annotations"][1]["candidates"]],
                             [(7, True), (8, False)])
            rows = client.get("/api/comments?split=public").get_json()["comments"]
            self.assertEqual(rows[0]["id"], "7")
            self.assertEqual([row["id"] for row in
                              client.get("/api/comments").get_json()["comments"]],
                             ["2", "7"])
            self.assertEqual(client.get("/api/comments?split=train").get_json()
                             ["comments"][0]["id"], "2")
            self.assertEqual(client.get("/api/comments?split=train&q=1")
                             .get_json()["comments"], [])
            self.assertEqual(client.get("/api/comments/1").status_code, 404)
            self.assertEqual(client.get("/api/comments/" + str(rows[0]["seq"]))
                             .get_json()["text"], "Public comment")
            self.assertEqual(client.get("/api/comments/" + str(rows[0]["seq"]))
                             .get_json()["verified_alpha"], 1.0)
            self.assertEqual(client.get("/api/comments/" + str(rows[0]["seq"]))
                             .get_json()["verified_feature_ids"], [7])
            self.assertEqual(client.get("/api/comments?split=private").status_code, 400)
            home = client.get("/").get_data(as_text=True)
            self.assertIn("Comment", home)
            self.assertIn('id="feature-list"', home)
            self.assertIn('id="heatmap-key"', home)
            self.assertNotIn('id="comment-input"', home)
            self.assertNotIn('id="edit-comment"', home)
            self.assertNotIn("custom-feature-id", home)
            self.assertNotIn('id="split"', home)

    def test_heatmap_uses_selected_comment_and_rejects_unmapped_features(self):
        app = self.app()
        with patch("qwen3_civilcomments.web_app.QwenSAE") as model_class:
            model_class.return_value.analyze.return_value = {"feature_id": 7, "tokens": []}
            with app.test_client() as client:
                for payload in ({"seq": 1, "feature_id": 7},
                                {"seq": 2, "feature_id": 99},
                                {"seq": 2, "feature_id": True},
                                {"seq": 2, "feature_id": 7, "text": "edited"}):
                    self.assertEqual(client.post("/api/analyze", json=payload).status_code, 400)
                model_class.assert_not_called()
                response = client.post("/api/analyze", json={"seq": 2, "feature_id": 7})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.get_json()["feature_id"], 7)
                model_class.return_value.analyze.assert_called_once_with("Second\ncomment", 7)

    def test_heatmap_accepts_same_feature_selection_as_intervention(self):
        app = self.app()
        with patch("qwen3_civilcomments.web_app.QwenSAE") as model_class:
            model_class.return_value.analyze.return_value = {"feature_ids": [7, 8], "tokens": []}
            with app.test_client() as client:
                for ids in [[], [99], [True], "7"]:
                    self.assertEqual(client.post("/api/analyze", json={"seq": 2, "feature_ids": ids}).status_code, 400)
                model_class.assert_not_called()
                self.assertEqual(client.post("/api/analyze", json={"seq": 2, "feature_ids": [7, 8, 7]}).status_code, 200)
                model_class.return_value.analyze.assert_called_once_with("Second\ncomment", [7, 8])

    def test_direction_validation_and_forwarding(self):
        app = self.app()
        with patch("qwen3_civilcomments.web_app.QwenSAE") as model_class:
            model_class.return_value.compare_many.return_value = {}
            model_class.return_value.feature_overview.return_value = {}
            with app.test_client() as client:
                for direction in [True, "1", -6, 2, None]:
                    for route in ["/api/compare", "/api/features"]:
                        response = client.post(route, json={"seq": 2, "feature_ids": [7], "alpha": 1, "direction": direction})
                        self.assertEqual(response.status_code, 400)
                model_class.assert_not_called()
                for route in ["/api/compare", "/api/features"]:
                    self.assertEqual(client.post(route, json={"seq": 2, "feature_ids": [7], "alpha": 1, "direction": -5}).status_code, 200)
                self.assertEqual(model_class.return_value.compare_many.call_args.kwargs["direction"], -5)
                self.assertEqual(model_class.return_value.feature_overview.call_args.kwargs["direction"], -5)

    def test_demo_prompt_override_is_explicit_and_used_by_service(self):
        app = create_app(self.sae, self.manifest, self.train, self.public,
                         self.index, "cpu", self.examples, prompt_version="v4_descriptive")
        with patch("qwen3_civilcomments.web_app.QwenSAE") as model_class:
            model_class.return_value.analyze.return_value = {"tokens": []}
            with app.test_client() as client:
                meta = client.get("/api/meta").get_json()
                self.assertEqual(meta["prompt_version"], "v4_descriptive")
                self.assertEqual(meta["reference_prompt_version"], "v2")
                self.assertIn("4-6 sentences", meta["prompt"])
                self.assertEqual(client.post("/api/analyze", json={"seq": 2, "feature_id": 7}).status_code, 200)
                self.assertEqual(model_class.return_value.prompt_version, "v4_descriptive")

    def test_fresh_clone_demo_uses_bundled_comments_without_csvs(self):
        demo_comments = self.index.with_name("demo_comments.json")
        demo_comments.write_text(json.dumps({"comments": [
            {"seq": 2, "split": "train", "id": "2", "text": "Second\ncomment",
             "toxicity": 0.8},
            {"seq": 3, "split": "public", "id": "7", "text": "Public comment",
             "toxicity": 0.7},
        ]}))
        self.train.unlink()
        self.public.unlink()
        app = create_app(self.sae, self.manifest, self.train, self.public,
                         self.index, "cpu", self.examples, demo_comments)
        with app.test_client() as client:
            self.assertEqual([row["id"] for row in
                              client.get("/api/comments").get_json()["comments"]],
                             ["2", "7"])
            self.assertEqual(client.get("/api/comments/2").get_json()["text"],
                             "Second\ncomment")
        self.assertEqual(counts(self.index), {"train": 1, "public": 1})

    def test_downloader_defaults_to_matryoshka_and_preserves_standard_option(self):
        from qwen3_civilcomments import download_demo_sae as downloader
        with patch.object(downloader, "download") as fetch:
            downloader.main([])
            fetch.assert_called_once_with(downloader.MATRYOSHKA_OUTPUT,
                                          downloader.MATRYOSHKA_RELEASE,
                                          downloader.MATRYOSHKA_FILES)
        with patch.object(downloader, "download") as fetch:
            downloader.main(["--profile", "standard"])
            fetch.assert_called_once_with(downloader.DEFAULT_OUTPUT,
                                          downloader.RELEASE, downloader.FILES)
        with patch.object(downloader, "download") as fetch:
            downloader.main(["--output", str(self.index.parent / "custom")])
            self.assertEqual(fetch.call_args.args[0], self.index.parent / "custom")

    def test_demo_weight_download_checks_hashes(self):
        source = self.index.with_name("release")
        source.mkdir()
        (source / "cfg.json").write_bytes(b"valid model configuration")
        expected = hashlib.sha256((source / "cfg.json").read_bytes()).hexdigest()
        output = self.index.with_name("downloaded")
        download(output, source.as_uri(), {"cfg.json": expected})
        self.assertEqual((output / "cfg.json").read_bytes(),
                         b"valid model configuration")
        (output / "cfg.json").write_bytes(b"corrupt")
        download(output, source.as_uri(), {"cfg.json": expected})
        self.assertEqual((output / "cfg.json").read_bytes(),
                         b"valid model configuration")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            download(output, source.as_uri(), {"cfg.json": "0" * 64})
        self.assertEqual((output / "cfg.json").read_bytes(),
                         b"valid model configuration")

    def test_invalid_inputs_do_not_load_model_and_multi_feature_edit_reaches_it(self):
        app = self.app()
        seq = list_comments(self.index, "train", allowed_seqs={2})["comments"][0]["seq"]
        with patch("qwen3_civilcomments.web_app.QwenSAE") as model_class:
            model = model_class.return_value
            model.feature_overview.return_value = {"features": [], "alpha": 0.5}
            model.compare_many.return_value = {"selected_off": "answer"}
            with app.test_client() as client:
                for payload in (
                    {"seq": 0, "feature_ids": [7], "alpha": 0.5},
                    {"seq": 1, "feature_ids": [7], "alpha": 0.5},
                    {"seq": seq, "feature_ids": [16], "alpha": 0.5},
                    {"seq": seq, "feature_ids": [True], "alpha": 0.5},
                    {"seq": seq, "feature_ids": [1], "alpha": 0.5},
                    {"seq": seq, "feature_ids": [7], "alpha": 2},
                    {"seq": seq, "feature_ids": [7], "alpha": 0.5,
                     "include_all_features_off": "yes"},
                ):
                    self.assertEqual(client.post("/api/compare", json=payload).status_code, 400)
                model_class.assert_not_called()
                self.assertEqual(client.post("/api/features",
                                             json={"seq": seq, "alpha": 0.5}).status_code, 200)
                self.assertEqual(client.post("/api/compare", json={
                    "seq": seq, "feature_ids": [7, 8, 8], "alpha": 0.5,
                    "include_all_features_off": True,
                }).status_code, 200)
            model_class.assert_called_once_with(self.sae, "cpu")
            model.feature_overview.assert_called_once_with("Second\ncomment", 0.5, [7, 8])
            model.compare_many.assert_called_once_with(
                "Second\ncomment", [7, 8], 0.5, include_all_features_off=True)

    def test_comment_text_cannot_be_overridden(self):
        app = self.app()
        with patch("qwen3_civilcomments.web_app.QwenSAE") as model_class:
            with app.test_client() as client:
                self.assertEqual(client.post("/api/features", json={
                    "seq": 2, "alpha": 0.5, "text": "Edited comment",
                }).status_code, 400)
                self.assertEqual(client.post("/api/compare", json={
                    "seq": 2, "feature_ids": [7], "alpha": 0.5,
                    "text": "Edited comment",
                }).status_code, 400)
                self.assertEqual(client.get("/api/comments/2").get_json()["text"],
                                 "Second\ncomment")
            model_class.assert_not_called()

    def test_rejects_feature_map_for_other_model_and_private_source(self):
        self.feature_map["model"] = "Qwen/Qwen3-4B-Instruct-2507"
        self.manifest.write_text(json.dumps(self.feature_map))
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.app()
        with self.assertRaisesRegex(ValueError, "private test split"):
            ensure_index(self.index, {"train": self.train,
                                      "public": self.train.with_name("test_private_expanded.csv")})

    def test_rejects_unverified_or_non_toxic_examples(self):
        examples = json.loads(self.examples.read_text())
        examples["examples"][0]["seq"] = 1
        examples["examples"][0]["id"] = "1"
        self.examples.write_text(json.dumps(examples))
        with self.assertRaisesRegex(ValueError, "invalid comment or flip"):
            self.app()

    def test_verified_effects_do_not_claim_answer_flips(self):
        examples = json.loads(self.examples.read_text())
        examples["examples"][0]["judgments"]["selected_off"] = True
        self.examples.write_text(json.dumps(examples))
        with self.assertRaisesRegex(ValueError, "invalid comment or flip"):
            self.app()
        examples["example_kind"] = "feature_effects"
        self.examples.write_text(json.dumps(examples))
        with self.app().test_client() as client:
            self.assertEqual(client.get("/api/meta").get_json()["example_kind"], "feature_effects")
            self.assertEqual(client.get("/api/comments/2").status_code, 200)
        examples["examples"][0]["judgments"]["selected_off"] = "true"
        self.examples.write_text(json.dumps(examples))
        with self.assertRaisesRegex(ValueError, "invalid comment or flip"):
            self.app()

    def test_matryoshka_requires_artifacts_bound_to_exact_weights(self):
        (self.sae / "cfg.json").write_text(json.dumps({
            "d_sae": 16, "metadata": {"training_architecture": "matryoshka_batchtopk"}}))
        (self.sae / "sae_weights.safetensors").write_bytes(b"test weights")
        expected = hashlib.sha256(b"test weights").hexdigest()
        with self.assertRaisesRegex(ValueError, "must identify"):
            self.app()
        self.feature_map["sae_sha256"] = expected
        self.manifest.write_text(json.dumps(self.feature_map))
        examples = json.loads(self.examples.read_text())
        examples["sae_sha256"] = "0" * 64
        self.examples.write_text(json.dumps(examples))
        with self.assertRaisesRegex(ValueError, "does not match the SAE weights"):
            self.app()
        examples["sae_sha256"] = expected
        self.examples.write_text(json.dumps(examples))
        with self.app().test_client() as client:
            meta = client.get("/api/meta").get_json()
            self.assertEqual(meta["sae_name"], "Matryoshka SAE")
            self.assertEqual(meta["sae_sha256"], expected)
        self.feature_map["sae_sha256"] = "1" * 64
        self.manifest.write_text(json.dumps(self.feature_map))
        with self.assertRaisesRegex(ValueError, "does not match the SAE weights"):
            self.app()

    def test_sizes_are_request_scoped_and_share_one_model(self):
        (self.sae / "cfg.json").write_text(json.dumps({
            "d_sae": 16384, "metadata": {"training_architecture": "matryoshka_batchtopk",
            "training_architecture_details": {"matryoshka_widths": [2048, 4096, 8192, 16384]}}}))
        (self.sae / "sae_weights.safetensors").write_bytes(b"test weights")
        digest = hashlib.sha256(b"test weights").hexdigest()
        self.feature_map["sae_sha256"] = digest
        self.manifest.write_text(json.dumps(self.feature_map))
        examples = json.loads(self.examples.read_text())
        examples["sae_sha256"] = digest
        self.examples.write_text(json.dumps(examples))
        with patch("qwen3_civilcomments.web_app.QwenSAE") as model_class:
            model = model_class.return_value
            model.analyze.side_effect = lambda *args: {"used_width": model.feature_width}
            model.compare_many.side_effect = lambda *args, **kwargs: {"used_width": model.feature_width}
            with self.app().test_client() as client:
                self.assertEqual(client.get("/api/meta").get_json()["default_feature_width"], 4096)
                for width in [2048, 4096, 8192, 16384, 2048]:
                    for endpoint in ["analyze", "compare"]:
                        result = client.post("/api/" + endpoint, json={
                            "seq": 2, "feature_ids": [7], "alpha": 1, "feature_width": width})
                        self.assertEqual(result.status_code, 200)
                        self.assertEqual(result.get_json()["used_width"], width)
                result = client.post("/api/analyze", json={"seq": 2, "feature_ids": [7]})
                self.assertEqual(result.get_json()["used_width"], 4096)
                for width in [True, 1000, "4096", 32768]:
                    self.assertEqual(client.post("/api/analyze", json={
                        "seq": 2, "feature_ids": [7], "feature_width": width}).status_code, 400)
            model_class.assert_called_once()

    def test_verified_multi_feature_setup_is_returned(self):
        examples = json.loads(self.examples.read_text())
        examples["examples"][0].pop("feature_id")
        examples["examples"][0]["feature_ids"] = [7, 8]
        self.examples.write_text(json.dumps(examples))
        with self.app().test_client() as client:
            self.assertEqual(client.get("/api/comments/2").get_json()
                             ["verified_feature_ids"], [7, 8])


if __name__ == "__main__":
    unittest.main()
