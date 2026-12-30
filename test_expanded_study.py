import unittest

import numpy as np

from expanded_study import balanced_indices, svd_predictions


class ExpandedDoubleDescentTests(unittest.TestCase):
    def test_svd_matches_least_squares_and_ridge_predictions(self):
        rng = np.random.default_rng(42)
        for n, width in ((12, 6), (6, 12)):
            x = rng.normal(size=(n, width))
            xt = rng.normal(size=(5, width))
            y = rng.normal(size=(n, 2))
            output, spectrum = svd_predictions(x, xt, y, (0., .1))
            expected = np.linalg.lstsq(x, y, rcond=1e-10)[0]
            np.testing.assert_allclose(output[0.][1], xt @ expected, atol=1e-10)
            ridge = np.linalg.solve(x.T @ x + .1 * np.eye(width), x.T @ y)
            np.testing.assert_allclose(output[.1][1], xt @ ridge, atol=1e-10)
            self.assertEqual(spectrum["rank"], min(n, width))

    def test_balanced_sampling_and_invalid_count(self):
        y = np.array([-1.] * 10 + [1.] * 10)
        selected = balanced_indices(y, 8, np.random.default_rng(7))
        self.assertEqual(len(set(selected)), 8)
        self.assertEqual(sum(y[selected] == 1), 4)
        with self.assertRaises(ValueError):
            balanced_indices(y, 7, np.random.default_rng(7))


if __name__ == "__main__":
    unittest.main()
