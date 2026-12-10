import csv
import tempfile
import unittest
from pathlib import Path

import torch

from sae_interpret.civilcomments_debiaslens import (
    parse_groups,
    sample_identity_comments,
    select_social_features,
)


class DeBiasLensTests(unittest.TestCase):
    def test_exact_effectiveness_set_difference_and_top_mean(self):
        groups = ("male", "female")
        labels = ["male"] * 4 + ["female"] * 4
        values = torch.tensor([
            [1., 0., 1., 2.],
            [1., 0., 1., 2.],
            [1., 0., 1., 2.],
            [1., 0., 1., 0.],
            [0., 3., 1., 0.],
            [0., 3., 1., 0.],
            [0., 3., 1., 0.],
            [0., 3., 1., 0.],
        ])
        selected = select_social_features(values, labels, groups, tau=0.9)
        # floor(.9 * 4) = 3; feature 2 is shared, and feature 3
        # fires in 3/4 male samples and outranks feature 0 by mean.
        self.assertEqual(selected["rankings"]["male"], [3, 0])
        self.assertEqual(selected["rankings"]["female"], [1])
        self.assertTrue(bool(selected["effective"]["male"][2]))
        self.assertTrue(bool(selected["effective"]["female"][2]))

    def test_identity_sampling_excludes_unannotated_and_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "comments.csv"
            fields = ["id", "comment_text", "identity_annotator_count",
                      "male", "female", "toxicity"]
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for index in range(10):
                    writer.writerow({
                        "id": str(index), "comment_text": f"comment {index}",
                        "identity_annotator_count": "4",
                        "male": "0.75" if index % 2 else "0",
                        "female": "0" if index % 2 else "0.75",
                        "toxicity": "0.1",
                    })
                writer.writerow({
                    "id": "overlap", "comment_text": "both", "identity_annotator_count": "4",
                    "male": "0.8", "female": "0.8", "toxicity": "0.1",
                })
                writer.writerow({
                    "id": "missing", "comment_text": "unknown", "identity_annotator_count": "0",
                    "male": "", "female": "", "toxicity": "0.1",
                })
            groups = parse_groups("male,female")
            first = sample_identity_comments(path, groups, 3, seed=42)
            second = sample_identity_comments(path, groups, 3, seed=42)
            self.assertEqual(first, second)
            self.assertEqual([row.group for row in first].count("male"), 3)
            self.assertEqual([row.group for row in first].count("female"), 3)
            self.assertNotIn("overlap", {row.id for row in first})
            self.assertNotIn("missing", {row.id for row in first})


if __name__ == "__main__":
    unittest.main()
