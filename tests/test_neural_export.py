"""Ensure joint fine-tuning changes the encoder and remains portable to NumPy."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd


@unittest.skipUnless(importlib.util.find_spec("torch"), "training-only test requires PyTorch")
class FineTuneExportTest(unittest.TestCase):
    def test_fine_tuned_weights_and_cpu_probabilities(self):
        import torch
        from src.models import neural_inference, tjepa
        from src.models.tabular_resnet import TabularResNet

        items = pd.DataFrame({"price": np.arange(20.), "category": ["a", "b"] * 10,
                              "tok_0": [1, 0] * 10, "tok_1": [0, 1] * 10})
        labels = np.arange(len(items)) % 5
        config = {"pretrain_epochs": 1, "resnet_epochs": 1, "embedding_dim": 4,
                  "encoder_blocks": 1, "attention_heads": 1, "resnet_width": 8,
                  "resnet_hidden": 6, "resnet_blocks": 1, "device": "cpu"}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tjepa_resnet.npz"
            tjepa.fit(items, labels, config, tmp)
            with np.load(path, allow_pickle=False) as saved:
                previous = saved["encoder.num_w"]
            measured = {}
            tjepa.fit(items, labels, dict(config, finetune_epochs=2), tmp, metrics=measured)
            self.assertEqual(measured["device"], "cpu")
            self.assertGreater(measured["training_wall_seconds"], 0)
            self.assertNotIn("peak_allocated_vram_bytes", measured)
            with np.load(path, allow_pickle=False) as saved:
                self.assertFalse(np.array_equal(saved["encoder.num_w"], previous))
                schema = json.loads(saved["metadata"].item())["schema"]
                inputs = [torch.from_numpy(v) for v in neural_inference.encode_inputs(items, schema)]
                center = torch.from_numpy(saved["representation_mean"])
                spread = torch.from_numpy(saved["representation_scale"])
                encoder = tjepa.FeatureEncoder(schema, config)
                head = TabularResNet(center.numel(), width=8, hidden=6, blocks=1, dropout=0.1)
                expected_count = sum(p.numel() for m in (encoder, head) for p in m.parameters())
                self.assertEqual(measured["inference_parameters"], expected_count)
                for prefix, module in (("encoder.", encoder), ("head.", head)):
                    module.load_state_dict({k[len(prefix):]: torch.from_numpy(saved[k])
                                            for k in saved.files if k.startswith(prefix)})
                    module.eval()
            with torch.no_grad():
                fields = encoder(inputs)[:, 1:, :].flatten(1)
                expected = head(((fields - center) / spread).clamp(-6, 6)).softmax(-1).numpy()
            np.testing.assert_allclose(neural_inference.predict_proba(items, tmp), expected, atol=1e-5)
