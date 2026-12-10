import unittest
from pathlib import Path

import torch

from sae_interpret.web_app import (
    MAX_GENERATION_TOKENS, ModelService, reconstructed_hidden,
    reply_boundary, toxicity_prompt, validate_alpha, validate_feature,
)


class TinySAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def encode(self, hidden):
        return hidden.relu()

    def decode(self, activations):
        return activations


class WebAppTests(unittest.TestCase):
    def test_generation_stops_at_eos_and_reports_safety_limit(self):
        class Tokenizer:
            bos_token_id = 0
            eos_token_id = 9

            def decode(self, ids):
                return "".join(str(value) for value in ids)

        class Model:
            tokenizer = Tokenizer()

            def __init__(self, suffix):
                self.suffix = suffix

            def generate_stream(self, prompt, **options):
                assert options["stop_at_eos"]
                assert options["max_new_tokens"] == MAX_GENERATION_TOKENS
                assert options["top_k"] == 5
                for index, value in enumerate(self.suffix):
                    token = prompt.new_tensor([[value]])
                    yield torch.cat((prompt, token), dim=1) if index == 0 else token

        service = ModelService(Path("unused"))
        service.device = "cpu"
        service.model = Model([1, 2, 9])
        self.assertEqual(service._generate([3]), ("12", [1, 2], "end_token"))
        service.model = Model([1, 2])
        self.assertEqual(service._generate([3]), ("12", [1, 2], "safety_limit"))

    def test_reply_boundary(self):
        self.assertEqual(reply_boundary("A short answer.\n\nComment: next"), 15)
        self.assertIsNone(reply_boundary("\n\nA short answer."))
        reply = "I understand your point. Could you explain what you mean? More text"
        self.assertEqual(reply_boundary(reply), reply.index("?") + 1)
        repeated = "I think you are right. I think you are right."
        self.assertEqual(reply_boundary(repeated), repeated.index(".") + 1)

    def test_feature_off_interpolates_and_alpha_zero_is_original(self):
        hidden = torch.tensor([[[1.0, 2.0]]])
        sae = TinySAE()
        self.assertTrue(torch.equal(reconstructed_hidden(hidden, sae, 0, 0), hidden))
        self.assertTrue(torch.equal(reconstructed_hidden(hidden, sae, 0.5, None), hidden))
        self.assertTrue(torch.equal(
            reconstructed_hidden(hidden, sae, 0.5, 0),
            torch.tensor([[[0.5, 2.0]]]),
        ))
        self.assertTrue(torch.equal(
            reconstructed_hidden(hidden, sae, 1, 0),
            torch.tensor([[[0.0, 2.0]]]),
        ))

    def test_toxicity_prompt_and_comment_only_edit(self):
        prompt, span = toxicity_prompt("This is a sample comment.")
        self.assertEqual(prompt[span[0]:span[1]], "This is a sample comment.")
        self.assertIn("Is this comment toxic? If so, why?", prompt)
        self.assertTrue(prompt.endswith("\nAnswer:"))
        hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        mask = [False, True, False]
        edited = reconstructed_hidden(hidden, TinySAE(), 1, 0, mask)
        self.assertTrue(torch.equal(
            edited, torch.tensor([[[1.0, 2.0], [0.0, 4.0], [5.0, 6.0]]])
        ))
        self.assertTrue(torch.equal(
            reconstructed_hidden(hidden[:, :1], TinySAE(), 1, 0, mask),
            hidden[:, :1],
        ))

    def test_input_bounds(self):
        self.assertEqual(validate_feature(5, 10), 5)
        with self.assertRaises(ValueError):
            validate_feature(10, 10)
        with self.assertRaises(ValueError):
            validate_alpha(float("nan"))


if __name__ == "__main__":
    unittest.main()
