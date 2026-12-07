"""Verificações de invariantes: executar com python -m unittest -v."""
import io
import unittest

import numpy as np
import torch

from projeto import calculate_metrics, make_model, parameter_count, seed_all


class ExperimentTests(unittest.TestCase):
    def test_perfect_metrics_and_absent_class_predictions(self):
        y = np.arange(10)
        perfect = calculate_metrics(y, y)
        for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
            self.assertEqual(perfect[key], 1.0)
        collapsed = calculate_metrics(y, np.zeros(10, dtype=int))
        self.assertAlmostEqual(collapsed["accuracy"], .1)
        self.assertAlmostEqual(collapsed["precision_macro"], .01)
        self.assertAlmostEqual(collapsed["recall_macro"], .1)
        self.assertAlmostEqual(collapsed["f1_macro"], 2/110)

    def test_invalid_predictions_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_metrics(np.arange(10), np.full(10, 10))

    def test_architectures_and_checkpoint_round_trip(self):
        for name, expected in [("mlp_a",101770), ("mlp_b",203530),
                               ("mlp_c",109386), ("cnn",61706)]:
            with self.subTest(model=name):
                seed_all(17)
                model = make_model(name).eval()
                self.assertEqual(parameter_count(model), expected)
                x = torch.randn(4,1,28,28)
                with torch.inference_mode():
                    prediction = model(x)
                self.assertEqual(tuple(prediction.shape), (4,10))
                buffer = io.BytesIO()
                torch.save(model.state_dict(), buffer)
                buffer.seek(0)
                restored = make_model(name).eval()
                restored.load_state_dict(torch.load(buffer, weights_only=True))
                with torch.inference_mode():
                    torch.testing.assert_close(prediction, restored(x), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
