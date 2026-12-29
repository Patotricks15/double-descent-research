import unittest

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from common import binary_metrics, ece_binary
from study import min_norm_fit


class ResearchPrimitiveTests(unittest.TestCase):
    def test_minimum_norm_interpolates(self):
            x = np.array([[1., 0., 1.], [0., 1., 1.]])
            y = np.array([1., -1.])
            coefficients = min_norm_fit(x, y)
            np.testing.assert_allclose(x @ coefficients, y, atol=1e-10)
            np.testing.assert_allclose(coefficients, [1., -1., 0.], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
