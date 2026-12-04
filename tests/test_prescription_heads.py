"""Check locality and probability correction in the optional prescription-head experiments."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train_nn import ClassifierRegressorClassicMoE, NoExperts, OwnDrugClassifier, frozen_modules


class PrescriptionHeadTests(unittest.TestCase):
    def test_residual_baseline_has_two_tasks_and_no_experts(self):
        model = ClassifierRegressorClassicMoE(input_dim=4, hidden_dims=(8,), num_classes=3,
                                             backbone="resnet", residual_width=16, residual_depth=2,
                                             use_logits=True, linear_dose=True)
        self.assertIsInstance(model.moe, NoExperts)
        self.assertEqual(sum(p.numel() for p in model.moe.parameters()), 0)
        y = torch.tensor([[1., 0., 1.], [0., 1., 0.], [1., 1., 0.], [0., 0., 1.]])
        output = model(torch.randn(4, 4), y, torch.randn(4, 3))
        self.assertEqual(output["probs"].shape, (4, 3))
        self.assertEqual(output["doses_raw"].shape, (4, 3))
        output["loss"].backward()
        self.assertIsNotNone(model.feature_extractor.input.weight.grad)
        self.assertTrue(torch.isfinite(output["loss"]).item())

    def test_freezing_classifier_also_freezes_the_local_correction(self):
        model = ClassifierRegressorClassicMoE(input_dim=2, hidden_dims=(4,), num_classes=2,
                                             class_local_idx=[[0, -1], [1, -1]])
        modules = frozen_modules(model, ["classifier"])
        self.assertIn(model.class_local, modules)

    def test_local_branch_uses_only_the_drugs_own_inputs(self):
        head = OwnDrugClassifier([[0, -1], [1, -1]], latent=2, width=3, dropout=0.0)
        with torch.no_grad():
            head.w1.fill_(1)
            head.w2.fill_(1)
            head.context.weight.zero_()
        x = torch.tensor([[1., 2., 3.]])
        z = torch.zeros(1, 2)
        expected = head(x, z)
        unrelated = x.clone()
        unrelated[:, 2] = 1000
        torch.testing.assert_close(head(unrelated, z), expected)
        own = x.clone()
        own[:, 0] += 1
        self.assertGreater(head(own, z)[0, 0].item(), expected[0, 0].item())
        torch.testing.assert_close(head(own, z)[:, 1], expected[:, 1])

    def test_new_local_branch_starts_with_zero_logit_correction(self):
        head = OwnDrugClassifier([[0, 1]], latent=2, width=3, dropout=0.2)
        torch.testing.assert_close(head(torch.randn(4, 2), torch.randn(4, 2)), torch.zeros(4, 1))

    def test_weighted_training_probability_is_prior_corrected(self):
        model = ClassifierRegressorClassicMoE(input_dim=2, hidden_dims=(4,), num_classes=2,
                                             num_experts=2, use_logits=True, linear_dose=True,
                                             class_balance_power=0.5)
        y = torch.zeros(100, 2)
        y[:50, 0] = 1
        y[:5, 1] = 1
        model.init_class_balance(y)
        p = y.mean(0)
        self.assertGreater(model.class_pos_weight[1].item(), model.class_pos_weight[0].item())
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.classifier.bias.copy_(torch.logit(p) + model.class_pos_weight.log())
        model.eval()
        output = model(torch.zeros(100, 2), y, torch.zeros_like(y))
        torch.testing.assert_close(output["probs"], p.expand(100, -1))
        self.assertTrue(torch.isfinite(output["loss_class"]).item())


if __name__ == "__main__":
    unittest.main()
