import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd


@unittest.skipUnless(find_spec("torch"), "PyTorch is required for FT control training")
class FTTransformerTest(unittest.TestCase):
    def test_parameter_budgets_and_unknown_category(self):
        import torch
        from src.models import control_ft, neural_inference

        frame = pd.DataFrame({"x": [1., np.nan, 3., 4.], "shop": ["A", "B", "A", "B"],
                              "tok_0": [1, 1, 0, 1]})
        schema = neural_inference.fit_schema(frame)
        for target in (97141, 250053, 465429, 1265925, 1885669):
            spec = control_ft.choose_spec(schema, target)
            model = control_ft.build_model(schema, spec)
            count = sum(p.numel() for p in model.parameters())
            self.assertLess(abs(count / target - 1), .03)

        model = control_ft.build_model(schema, {"width": 8, "heads": 2, "depth": 2, "ffn_hidden": 16})
        frame.loc[0, "shop"] = "unseen"
        values = [torch.from_numpy(x) for x in neural_inference.encode_inputs(frame, schema)]
        logits = model(*values)
        self.assertEqual(logits.shape, (4, 5))
        torch.testing.assert_close(logits, model(values))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 4])).backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    def test_final_cls_matches_full_attention(self):
        import torch
        from src.models.control_ft import FieldAttentionBlock

        block = FieldAttentionBlock(12, 3, 24, final=True)
        tokens = torch.randn(3, 7, 12)
        normalized = block.attention_norm(tokens)
        query = block.query(normalized)
        key, value = block.key_value(normalized).chunk(2, dim=-1)
        attention = torch.nn.functional.scaled_dot_product_attention(
            *[block._split_heads(x) for x in (query, key, value)]
        ).transpose(1, 2).reshape(tokens.shape)
        full = tokens + block.projection(attention)
        activation, gate = block.expand(block.ffn_norm(full)).chunk(2, dim=-1)
        full = full + block.contract(activation.relu() * gate)
        torch.testing.assert_close(block(tokens), full[:, :1], atol=1e-6, rtol=1e-5)
