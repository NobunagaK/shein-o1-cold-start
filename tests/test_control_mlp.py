import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "MLP training requires PyTorch")
class ControlMLPTest(unittest.TestCase):
    def test_real_schema_dimensions_match_all_five_budgets(self):
        from src.models.control_mlp import build_model, choose_spec

        # Dimensions only. The reference vocabulary has 1,402 codes including field-local unknowns.
        schema = {"numeric": list(range(27)), "tokens": list(range(140)), "categorical": list(range(11)),
                  "levels": [list(range(1391))] + [[] for _ in range(10)]}
        actual_counts = []
        for target in (97141, 250053, 465429, 1265925, 1885669):
            spec = choose_spec(schema, target)
            net = build_model(schema, spec)
            count = sum(p.numel() for p in net.parameters())
            actual_counts.append(count)
            self.assertLess(abs(count - target) / target, 0.03)
            self.assertEqual(spec, choose_spec(schema, target))
        self.assertEqual(sorted(set(actual_counts)), actual_counts)

    def test_forward_and_gradient_for_all_inputs(self):
        import numpy as np
        import pandas as pd
        import torch
        from src.models.control_mlp import build_model, choose_spec
        from src.models.neural_inference import encode_inputs, fit_schema

        df = pd.DataFrame({"price": [3., 4., np.nan, 1.], "category": ["x", "y", "z", "w"],
                           "tok_0": [1, 0, 0, 1]})
        schema = fit_schema(df)
        spec = choose_spec(schema, 1000)
        model = build_model(schema, spec)
        df.loc[0, "category"] = "unseen"
        inputs = [torch.from_numpy(array) for array in encode_inputs(df, schema)]
        model.eval()
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (4, 5))
        torch.testing.assert_close(logits, model(*inputs))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 4])).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
