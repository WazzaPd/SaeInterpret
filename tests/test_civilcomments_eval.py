import csv
import tempfile
import unittest
from pathlib import Path

import torch

from sae_interpret.civilcomments_eval import (
    auc_by_feature,
    blend_activation,
    parse_alphas,
    sample_labeled_comments,
)


class CivilCommentsEvaluationTests(unittest.TestCase):
    def test_alpha_endpoints_and_auc_ties(self):
        original = torch.tensor([[[1.0, 3.0]]])
        reconstruction = torch.tensor([[[3.0, 7.0]]])
        self.assertTrue(torch.equal(blend_activation(original, reconstruction, 0), original))
        self.assertTrue(torch.equal(blend_activation(original, reconstruction, 1), reconstruction))
        self.assertTrue(torch.equal(
            blend_activation(original, reconstruction, 0.5),
            torch.tensor([[[2.0, 5.0]]]),
        ))
        self.assertEqual(parse_alphas("1,0.5"), (0.0, 0.5, 1.0))
        with self.assertRaises(ValueError):
            parse_alphas("1.2")
        scores = torch.tensor([[0., 2., 0.], [0., 1., 0.],
                               [1., 0., 0.], [1., 1., 0.]])
        labels = torch.tensor([False, False, True, True])
        self.assertTrue(torch.allclose(
            auc_by_feature(scores, labels, feature_batch=2),
            torch.tensor([1.0, 0.125, 0.5]),
        ))

    def test_balanced_sampling_keeps_unseen_labels_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test_public_expanded.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["id", "comment_text", "toxicity"])
                writer.writeheader()
                for index in range(20):
                    writer.writerow({"id": str(index), "comment_text": f"comment {index}",
                                     "toxicity": "0.9" if index % 2 else "0.1"})
                writer.writerow({"id": "blank", "comment_text": "  ", "toxicity": "0.9"})
            first = sample_labeled_comments(path, per_class=4, seed=42, threshold=0.5)
            second = sample_labeled_comments(path, per_class=4, seed=42, threshold=0.5)
            self.assertEqual(first, second)
            self.assertEqual(len(first), 8)
            self.assertEqual(sum(row.toxic for row in first), 4)
            self.assertEqual(len({row.id for row in first}), 8)


if __name__ == "__main__":
    unittest.main()
