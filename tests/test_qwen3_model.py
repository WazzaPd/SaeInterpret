import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from qwen3_civilcomments.model import QwenSAE


class SmallSAE:
    cfg = SimpleNamespace(d_sae=3)

    def encode(self, hidden):
        return hidden.new_tensor([[[1.0, 2.0, 3.0]]])

    def decode(self, activations):
        return activations[..., :2] + 0.25


class QwenModelTests(unittest.TestCase):
    def test_feature_overview_returns_comment_aligned_heatmap(self):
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
        rendered = "prefix<comment>\nhi there\n</comment>suffix"
        start = rendered.index("<comment>\n") + len("<comment>\n")
        end = rendered.index("\n</comment>", start)
        offsets = [(0, 1), (start - 1, start + 2),
                   (start + 2, end), (end, end + 1)]
        with patch("qwen3_civilcomments.model.prompt_tokens",
                   return_value=([1, 2, 3, 4], [False, True, True, False],
                                 offsets, rendered)):
            result = service.feature_overview("hi there", 0, [0, 2])
        self.assertEqual(result["feature_ids"], [0, 2])
        self.assertEqual(result["tokens"], [
            {"start": 0, "end": 2, "activations": [1.0, 3.0]},
            {"start": 2, "end": 8, "activations": [0.0, 4.0]},
        ])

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
