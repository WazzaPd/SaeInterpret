import csv
import tempfile
import unittest
from pathlib import Path

import torch

from sae_interpret.civilcomments_all_labels import (
    LABEL_COLUMNS,
    analyze_label,
    sample_all_labels,
    unique_comments,
)


class AllLabelProbeTests(unittest.TestCase):
    def test_samples_each_label_and_never_treats_missing_identity_as_absent(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train.csv"
            fields = ["id", "comment_text", "target", "identity_annotator_count",
                      "toxicity_annotator_count", *LABEL_COLUMNS[1:]]
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for index in range(20):
                    row = {"id": str(index), "comment_text": f"comment {index}",
                           "target": "0.8" if index % 2 else "0.1",
                           "identity_annotator_count": "3" if index < 10 else "0",
                           "toxicity_annotator_count": "4",
                           "female": "0.8" if index % 2 else "0.1"}
                    writer.writerow(row)
            samples = sample_all_labels(path, per_class=3, seed=42, threshold=0.5)
            self.assertEqual(samples["toxicity"]["seen"],
                             {"present": 10, "absent": 10})
            self.assertEqual(samples["female"]["seen"],
                             {"present": 5, "absent": 5})
            self.assertEqual(samples["male"]["seen"],
                             {"present": 0, "absent": 0})
            self.assertEqual(len(samples["toxicity"]["present"]), 3)
            self.assertEqual(samples, sample_all_labels(path, 3, 42, 0.5))
            rows, index = unique_comments(samples, ["toxicity", "female"])
            self.assertEqual(len(rows), len(index))

    def test_retains_all_matching_features_and_marks_validation(self):
        sample = {
            "present": [type("Row", (), {"id": str(i), "text": "x", "score": 1.0})()
                        for i in range(4)],
            "absent": [type("Row", (), {"id": str(i), "text": "x", "score": 0.0})()
                       for i in range(4, 8)],
        }
        values = torch.tensor([
            [3., 1., 1.], [3., 1., 1.], [3., 1., 1.], [3., 1., 1.],
            [0., 0., 1.], [0., 0., 1.], [0., 0., 1.], [0., 0., 1.],
        ])
        result = analyze_label(
            sample, values, torch.zeros_like(values, dtype=torch.int),
            {str(i): i for i in range(8)}, tokenizer=None,
            tau=0.9, context_features=0,
            validation_sample=sample, validation_values=values,
            validation_index={str(i): i for i in range(8)},
        )
        self.assertEqual(result["candidate_count"], 2)
        self.assertEqual([row["feature_id"] for row in result["candidates"]], [0, 1])
        self.assertEqual(result["validation_passing_count"], 2)
        self.assertTrue(all(row["validation_passes_rule"] for row in result["candidates"]))


if __name__ == "__main__":
    unittest.main()
