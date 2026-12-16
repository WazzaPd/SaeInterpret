import unittest

from qwen3_civilcomments.train_matryoshka import validate_resume_settings


class ResumeSettingsTests(unittest.TestCase):
    def setUp(self):
        self.previous = {
            "source_csv": "/data/train.csv", "seed": 42, "k": 32,
            "matryoshka_widths": [2048, 4096, 8192, 16384],
            "training_tokens": 447596544, "prefetch_batches": 2,
            "llm_device": "cuda:0", "sae_device": "cuda:1",
        }
        self.current = {
            **self.previous, "prefetch_batches": 32,
            "store_batch_size_prompts": 8, "act_store_device": "cuda:1",
            "train_batch_size_tokens": 1024,
        }
        self.checkpoint = {"train_batch_size_tokens": 1024}

    def test_legacy_manifest_allows_pipeline_tuning(self):
        validate_resume_settings(self.previous, self.current, self.checkpoint)

    def test_rejects_changed_training_conditions(self):
        for key, value in [
            ("source_csv", "/data/other.csv"), ("seed", 43), ("k", 64),
            ("matryoshka_widths", [8192, 16384]), ("training_tokens", 1000),
            ("train_batch_size_tokens", 2048),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_resume_settings(self.previous, {**self.current, key: value},
                                         self.checkpoint)

    def test_modern_manifest_preserves_sgd_batch_size(self):
        validate_resume_settings(self.current, {**self.current, "prefetch_batches": 16},
                                 self.checkpoint)
        with self.assertRaisesRegex(ValueError, "train_batch_size_tokens"):
            validate_resume_settings(self.current,
                                     {**self.current, "train_batch_size_tokens": 2048},
                                     self.checkpoint)

    def test_missing_legacy_batch_information_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "train_batch_size_tokens"):
            validate_resume_settings(self.previous, self.current, {})


if __name__ == "__main__":
    unittest.main()
