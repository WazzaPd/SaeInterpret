import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sae_interpret.cli import command_discover, command_evaluate
from sae_interpret.config import RunConfig
from sae_interpret.intervention import EditSpec, edit_hidden
from sae_interpret.runner import ExperimentRunner


class FakeSAE:
    """Reconstructs only the first of two model dimensions."""

    def encode(self, activations):
        return activations[..., :1].relu()

    def decode(self, features):
        return torch.cat((features, torch.zeros_like(features)), dim=-1)


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]


class FakeBridge:
    def __init__(self):
        self.last_hidden = None

    def run_with_hooks(self, tokens, fwd_hooks, return_type):
        assert return_type == "logits"
        hidden = torch.zeros((*tokens.shape, 2), dtype=torch.float32)
        hidden[..., 0] = 1
        hidden[..., 1] = 3
        for name, hook in fwd_hooks:
            assert name == "blocks.0.hook_resid_pre"
            hidden = hook(hidden, None)
        self.last_hidden = hidden.clone()
        logits = torch.zeros((*tokens.shape, 128), dtype=torch.float32)
        logits[..., ord("A")] = hidden[..., 0]
        logits[..., ord("B")] = -hidden[..., 0]
        return logits


class CoreTests(unittest.TestCase):
    def test_ablation_keeps_reconstruction_error(self):
        hidden = torch.tensor([[[2.0, 3.0]]])
        sae = FakeSAE()
        result = edit_hidden(hidden, sae, EditSpec((0,), "ablate", 1.0))
        self.assertTrue(torch.equal(result, torch.tensor([[[0.0, 3.0]]])))
        self.assertTrue(torch.equal(hidden, torch.tensor([[[2.0, 3.0]]])))
        amplified = edit_hidden(hidden, sae, EditSpec((0,), "amplify", 1.0))
        self.assertTrue(torch.equal(amplified, torch.tensor([[[4.0, 3.0]]])))

    def test_continuation_score_and_position(self):
        model = FakeBridge()
        runner = ExperimentRunner(
            model, CharacterTokenizer(), FakeSAE(), "blocks.0.hook_resid_pre"
        )
        base = runner.continuation_logprob("x", "A")
        control = runner.continuation_logprob("x", "B")
        self.assertAlmostEqual(base - control, 2.0, places=5)
        edit = EditSpec((0,), "ablate", 1.0)
        changed_a = runner.continuation_logprob("x", "A", edit)
        changed_b = runner.continuation_logprob("x", "B", edit)
        self.assertAlmostEqual(changed_a - changed_b, 0.0, places=5)
        runner.continuation_logprob("x", "AA", edit)
        self.assertEqual(model.last_hidden[0, 0, 0].item(), 0.0)
        self.assertEqual(model.last_hidden[0, 1, 0].item(), 1.0)
        self.assertEqual(runner.feature_vector("x").tolist(), [1.0])

    def test_feature_id_and_strength_validation(self):
        with self.assertRaises(ValueError):
            EditSpec((0,), "ablate", 1.5)
        with self.assertRaises(ValueError):
            EditSpec((0, 0), "ablate", 1.0)
        with self.assertRaises(IndexError):
            edit_hidden(torch.ones(1, 1, 2), FakeSAE(), EditSpec((1,)))

    def test_discovery_uses_only_requested_split_and_groups(self):
        class StubRunner:
            def feature_vector(self, prompt):
                return torch.tensor([2.0, 0.0]) if prompt == "a" else torch.tensor([0.0, 3.0])

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data = folder / "data.jsonl"
            rows = [
                {"id": "a", "split": "discovery", "group": "alpha", "prompt": "a", "preferred": " A", "alternative": " B"},
                {"id": "b", "split": "discovery", "group": "beta", "prompt": "b", "preferred": " A", "alternative": " B"},
                {"id": "c", "split": "test", "group": "alpha", "prompt": "b", "preferred": " A", "alternative": " B"},
            ]
            data.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            config_path = folder / "config.json"
            config_path.write_text(json.dumps({
                "model": {"name": "fake", "hook_name": "blocks.0.hook_resid_pre"},
                "sae": {"release": "fake", "id": "fake"},
                "behavior": {
                    "class": "sae_interpret.behaviors.contrastive:ContrastiveCompletion",
                    "data_path": "data.jsonl"
                }
            }))
            config = RunConfig.from_file(config_path)
            output = folder / "ranked.json"
            with patch("sae_interpret.cli.load_runner", return_value=StubRunner()):
                command_discover(config, "discovery", "alpha", "beta", 2, output)
            ranked = json.loads(output.read_text())
            self.assertEqual(ranked["counts"], {"alpha": 1, "beta": 1})
            self.assertEqual(ranked["candidates"][0]["feature_id"], 1)
            self.assertEqual(ranked["candidates"][1]["feature_id"], 0)

    def test_evaluation_records_before_and_after_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data = folder / "data.jsonl"
            data.write_text(json.dumps({
                "id": "example", "split": "test", "prompt": "x",
                "preferred": "A", "alternative": "B"
            }) + "\n")
            config_path = folder / "config.json"
            config_path.write_text(json.dumps({
                "model": {"name": "fake", "hook_name": "blocks.0.hook_resid_pre"},
                "sae": {"release": "fake", "id": "fake"},
                "behavior": {
                    "class": "sae_interpret.behaviors.contrastive:ContrastiveCompletion",
                    "data_path": "data.jsonl"
                }
            }))
            config = RunConfig.from_file(config_path)
            runner = ExperimentRunner(
                FakeBridge(), CharacterTokenizer(), FakeSAE(), "blocks.0.hook_resid_pre"
            )
            output = folder / "scores.jsonl"
            with patch("sae_interpret.cli.load_runner", return_value=runner):
                command_evaluate(config, "test", EditSpec((0,)), output)
            row = json.loads(output.read_text())
            self.assertAlmostEqual(row["baseline"]["preference_gap"], 2.0, places=5)
            self.assertAlmostEqual(row["intervened"]["preference_gap"], 0.0, places=5)
            self.assertAlmostEqual(row["delta"]["preference_gap"], -2.0, places=5)


if __name__ == "__main__":
    unittest.main()
