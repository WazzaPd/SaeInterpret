import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from qwen3_civilcomments.model import QwenSAE, parse_demo_answer, boolean_token_groups, boolean_metrics


class SmallSAE:
    cfg = SimpleNamespace(d_sae=3)

    def encode(self, hidden):
        return hidden.new_tensor([[[1.0, 2.0, 3.0]]])

    def decode(self, activations):
        return activations[..., :2] + 0.25


class QwenModelTests(unittest.TestCase):
    def test_descriptive_answer_recovers_quotes_but_not_incomplete_output(self):
        malformed = '{"toxic": true, "reason": "The phrase "lawfully elected" is neutral."}'
        verdict, reason, status = parse_demo_answer(malformed)
        self.assertIs(verdict, True)
        self.assertIn('"lawfully elected"', reason)
        self.assertEqual(status, "recovered_reason_quotes")
        self.assertEqual(parse_demo_answer('{"toxic": false, "reason": "Neutral."}'),
                         (False, "Neutral.", "json"))
        for invalid in [malformed[:-1], '{"reason": "toxic: true"}',
                        '{"toxic": "true", "reason": "Text"}', 'Preface ' + malformed]:
            self.assertEqual(parse_demo_answer(invalid), (None, None, "invalid"))

    def test_boolean_scoring_includes_leading_space_tokens(self):
        vocabulary = {"true": 0, "false": 1, " true": 2, " false": 3}
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [vocabulary[text]] if text in vocabulary else [4, 5])
        true_ids, false_ids = boolean_token_groups(tokenizer)
        self.assertEqual(true_ids, [0, 2])
        self.assertEqual(false_ids, [1, 3])
        logits = torch.tensor([[[0., -10., 1., 5., -20., -20.]]])
        # Bare tokens suggest true; most probability actually favors spaced false.
        self.assertGreater(float(logits[0, 0, 0] - logits[0, 0, 1]), 0)
        margin, probability, mass = boolean_metrics(logits, true_ids, false_ids)
        self.assertLess(margin, 0)
        self.assertLess(probability, .05)
        self.assertGreater(mass, .99)
        shifted = boolean_metrics(logits + 50, true_ids, false_ids)
        for left, right in zip((margin, probability, mass), shifted):
            self.assertAlmostEqual(left, right)

    def test_feature_overview_returns_candidate_activity(self):
        service = object.__new__(QwenSAE)
        service.prompt_version = "v2"
        service.tokenizer = object()
        service.sae_dtype = torch.float32
        service.sae = SimpleNamespace(
            cfg=SimpleNamespace(d_sae=3),
            encode=lambda _hidden: torch.tensor([[[1.0, 0.0, 3.0],
                                                   [0.0, 2.0, 4.0]]]),
        )
        service.forward = lambda _ids: (None, torch.zeros((1, 4, 3)))
        with patch("qwen3_civilcomments.model.prompt_tokens",
                   return_value=([1, 2, 3, 4], [False, True, True, False],
                                 [], "prompt")):
            result = service.feature_overview("hi there", 0, [0, 2])
        self.assertEqual([(row["feature_id"], row["peak_activation"])
                          for row in result["features"]], [(0, 1.0), (2, 4.0)])
        self.assertNotIn("tokens", result)

    def test_all_features_off_zeros_all_latents_and_keeps_decoder_bias(self):
        service = object.__new__(QwenSAE)
        service.sae = SmallSAE()
        service.sae_dtype = torch.float32
        hidden = torch.tensor([[[10.0, 20.0], [30.0, 40.0]]])
        mask = [True, False]
        self.assertTrue(torch.equal(service.reconstruct(hidden, mask, 0), hidden))
        self.assertTrue(torch.equal(
            service.reconstruct(hidden, mask, 1),
            torch.tensor([[[1.25, 2.25], [30.0, 40.0]]]),
        ))
        self.assertTrue(torch.equal(
            service.reconstruct(hidden, mask, 1, feature_id=0),
            torch.tensor([[[0.25, 2.25], [30.0, 40.0]]]),
        ))
        self.assertTrue(torch.equal(
            service.reconstruct(hidden, mask, 1, feature_ids=[0, 1]),
            torch.tensor([[[0.25, 0.25], [30.0, 40.0]]]),
        ))
        self.assertTrue(torch.equal(
            service.reconstruct(hidden, mask, 1, zero_all_features=True),
            torch.tensor([[[0.25, 0.25], [30.0, 40.0]]]),
        ))

    def test_nested_width_keeps_bias_and_excludes_tail_during_edits(self):
        service = object.__new__(QwenSAE)
        service.sae = SmallSAE()
        service.sae_dtype = torch.float32
        service.feature_width = 1
        hidden = torch.tensor([[[10., 20.], [30., 40.]]])
        for direction in [-5, 0, 1]:
            result = service.reconstruct(hidden, [True, False], 1,
                                         feature_ids=[0], direction=direction)
            self.assertTrue(torch.equal(result, torch.tensor(
                [[[direction + .25, .25], [30., 40.]]])))
        with self.assertRaises(ValueError):
            service.reconstruct(hidden, [True, False], 1, feature_ids=[1])
        service.feature_width = 3
        self.assertEqual(service.reconstruct(hidden, [True, False], 1)[0, 0, 1], 2.25)

    def test_signed_direction_scales_only_selected_features(self):
        service = object.__new__(QwenSAE)
        service.sae = SmallSAE()
        service.sae_dtype = torch.float32
        hidden = torch.tensor([[[10.0, 20.0], [30.0, 40.0]]])
        for direction, expected in [(-5, -4.75), (-2, -1.75), (-1, -0.75), (0, 0.25), (1, 1.25)]:
            value = service.reconstruct(hidden, [True, False], 1,
                                        feature_ids=[0], direction=direction)
            self.assertEqual(float(value[0, 0, 0]), expected)
            self.assertEqual(float(value[0, 0, 1]), 2.25)
            self.assertTrue(torch.equal(value[:, 1], hidden[:, 1]))
        with self.assertRaises(ValueError):
            service.reconstruct(hidden, [True, False], 1, feature_ids=[0], direction=2)

    def test_comparison_reports_conditional_true_probability(self):
        service = object.__new__(QwenSAE)
        service.prompt_version = "v2"
        service.sae = SmallSAE()
        service.sae_dtype = torch.float32
        service.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [0 if text.strip() == "true" else 1])
        service.generate = lambda *args, **kwargs: {"text": "answer", "toxic": True, "stop_reason": "end_token"}
        def forward(ids, transform):
            hidden = transform(torch.tensor([[[10.0, 20.0]]]))
            # true/false logits depend on the edited representation.
            return hidden, None
        service.forward = forward
        with patch("qwen3_civilcomments.model.prompt_tokens", return_value=([1], [True], [], "prompt")):
            neutral = service.compare_many("text", [0], 1, direction=1)
            removed = service.compare_many("text", [0], 1, direction=0)
            reversed_feature = service.compare_many("text", [0], 1, direction=-1)
            disabled = service.compare_many("text", [0], 0, direction=1)
        self.assertEqual(neutral["probability_shifts"]["selected_off"], 0)
        self.assertEqual(disabled["probability_shifts"]["selected_off"], 0)
        self.assertLess(removed["probability_shifts"]["selected_off"], 0)
        self.assertLess(reversed_feature["probability_shifts"]["selected_off"],
                        removed["probability_shifts"]["selected_off"])
        self.assertAlmostEqual(removed["toxic_probabilities"]["selected_off"],
                               float(torch.tensor([-2.0, 0.0]).double().softmax(0)[0]))

    def test_all_features_off_answer_is_optional(self):
        service = object.__new__(QwenSAE)
        service.prompt_version = "v2"
        service.tokenizer = SimpleNamespace(encode=lambda *_args, **_kwargs: [1])
        calls = []

        def generate(_ids, _mask, alpha=0, feature_id=None, zero_all_features=False):
            calls.append((alpha, feature_id, zero_all_features))
            return {"text": str(len(calls)), "toxic": False, "stop_reason": "end_token"}

        service.generate = generate
        with patch("qwen3_civilcomments.model.prompt_tokens",
                   return_value=([1], [True], [], "prompt")):
            plain = service.compare("comment", 1, 0.5)
            self.assertNotIn("all_features_off", plain)
            self.assertEqual(len(calls), 3)
            all_off = service.compare("comment", 1, 0.5,
                                      include_all_features_off=True)
            self.assertIn("all_features_off", all_off)
            self.assertIn("all_features_off", all_off["judgments"])
            self.assertIn("all_features_off", all_off["stop_reasons"])
            self.assertEqual(calls[-1], (0.5, None, True))


if __name__ == "__main__":
    unittest.main()
