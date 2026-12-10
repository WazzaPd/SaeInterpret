import csv
import tempfile
import unittest
from pathlib import Path

from sae_interpret.train_civilcomments import (
    _hf_rows,
    build_parser,
    inspect_data,
    iter_comments,
    shuffled_comments,
)


class TrainingDataTests(unittest.TestCase):
    def test_default_uses_all_training_rows(self):
        args = build_parser().parse_args(["--csv", "train.csv", "--output", "out"])
        self.assertEqual(args.training_tokens, "all")
        self.assertEqual(args.validation_fraction, 0.0)

    def test_csv_partition_is_stable_disjoint_and_skips_empty_text(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["id", "comment_text", "target"])
                writer.writeheader()
                for index in range(100):
                    writer.writerow({
                        "id": str(index),
                        "comment_text": f"comment {index}\nsecond line",
                        "target": "0.5",
                    })
                writer.writerow({"id": "empty", "comment_text": " ", "target": "0"})

            train = list(iter_comments(path, "train", 0.2, 42))
            validation = list(iter_comments(path, "validation", 0.2, 42))
            self.assertEqual(len(train) + len(validation), 100)
            self.assertFalse(set(train) & set(validation))
            self.assertEqual(
                validation, list(iter_comments(path, "validation", 0.2, 42))
            )
            self.assertEqual(inspect_data(path, 0.2, 42, None)["empty_text"], 1)
            self.assertEqual(inspect_data(path, 0.0, 42, None)["train"], 100)
            self.assertEqual(inspect_data(path, 0.0, 42, None)["validation"], 0)
            full_rows = list(_hf_rows(str(path), 0.0, 42, None, 4, 128))
            self.assertEqual(len(full_rows), 101)  # one final context flush row
            self.assertEqual(
                {row["text"] for row in full_rows[:-1]},
                {f"comment {index}\nsecond line" for index in range(100)},
            )
            self.assertEqual(
                len(list(iter_comments(path, "train", 0.2, 42, max_rows=10)))
                + len(list(iter_comments(path, "validation", 0.2, 42, max_rows=10))),
                10,
            )

    def test_bounded_shuffle_keeps_every_comment(self):
        comments = [f"row {index}" for index in range(30)]
        shuffled = list(shuffled_comments(iter(comments), seed=7, buffer_size=4))
        self.assertEqual(set(shuffled), set(comments))
        self.assertEqual(len(shuffled), len(comments))
        self.assertNotEqual(shuffled, comments)


if __name__ == "__main__":
    unittest.main()
