"""Regression tests for implicit event times with time-dependent risk scores."""

import unittest

import torch

from torchsurv.metrics.auc import Auc


class TestAucColumns(unittest.TestCase):
    def check_columns(self, auc_type):
        # Each column of risk corresponds to one original follow-up time.
        time = torch.tensor([1.0, 2.0, 3.0, 4.0])
        event = torch.tensor([False, True, True, True])
        risk = torch.tensor(
            [
                [0.01, 0.02, 0.03, 0.04],
                [0.10, 0.50, 0.70, 0.90],
                [0.20, 0.25, 0.65, 0.85],
                [0.30, 0.35, 0.40, 0.45],
            ]
        )
        horizons = torch.tensor([2.0, 3.0])
        explicit = Auc()(risk[:, 1:3], event, time, auc_type=auc_type, new_time=horizons)
        inferred = Auc()(risk, event, time, auc_type=auc_type)

        # Moving the censored subject must not affect the AUC.
        p = torch.tensor([1, 2, 0, 3])
        reordered = Auc()(risk[p][:, p], event[p], time[p], auc_type=auc_type)
        torch.testing.assert_close(explicit, torch.ones_like(horizons))
        torch.testing.assert_close(reordered, explicit)
        torch.testing.assert_close(inferred, explicit)

    def test_cumulative(self):
        self.check_columns("cumulative")

    def test_incident(self):
        self.check_columns("incident")


if __name__ == "__main__":
    unittest.main()
