"""Numerical checks of damped nonlinear least squares without benchmark data."""
import unittest

import numpy as np

from experiment import draw, unpack
from rw_lm import _decode, _encode, _linearize, fit
from rw_metrics import ACTIVATIONS, HOMOGENEOUS, predict


class LevenbergMarquardtTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(21654)
        self.x = r.uniform(-1, 1, (64, 2))
        self.w = draw(r)
        self.y = r.normal(size=64)

    def test_polar_coordinates(self):
        w = self.w.copy()
        units = unpack(w)
        scales = np.array([3., 1e-4, 2.])
        units[:, :3] *= scales[:, None]
        units[:, 3] /= scales
        for act in HOMOGENEOUS:
            p = _encode(w, act)
            self.assertEqual(len(p), 10)
            v = _decode(p, act)
            np.testing.assert_allclose(v, self.w, atol=1e-14)
            np.testing.assert_allclose(predict(v, self.x, act), predict(w, self.x, act),
                                       atol=1e-14)

    def test_linearization(self):
        for act in ACTIVATIONS:
            p = _encode(self.w, act)
            residual, jac = _linearize(p, self.x, self.y, act)
            def value(t):
                return predict(_decode(t, act), self.x, act) - self.y
            np.testing.assert_allclose(residual, value(p))
            for j, step in enumerate(np.eye(len(p))*1e-6):
                derivative = (value(p + step) - value(p - step)) / 2e-6
                np.testing.assert_allclose(jac[:, j], derivative, atol=1e-8)

    def test_selection_and_repeatability(self):
        for act in ACTIVATIONS:
            y = predict(self.w, self.x, act).round(6)
            def trial(starts=3, steps=20):
                return fit(self.x, y, np.random.default_rng(91), 3, act,
                           starts=starts, steps=steps)
            def loss(v):
                return np.mean((predict(v, self.x, act) - y)**2)
            v = trial()
            np.testing.assert_array_equal(v, trial())
            self.assertLess(loss(v), loss(draw(np.random.default_rng(91))))
            self.assertLessEqual(loss(v), loss(trial(steps=5)))
            # The same sequence of starts, now independently chosen by test code.
            r = np.random.default_rng(91)
            independent = [fit(self.x, y, r, 3, act, starts=1, steps=20) for _ in range(3)]
            np.testing.assert_array_equal(v, min(independent, key=loss))

    def test_singular_observations(self):
        x = np.zeros((8, 2))
        y = np.ones(8)
        for act in ACTIVATIONS:
            for width in (6, 12):
                v = fit(x, y, np.random.default_rng(31), width, act, starts=1, steps=15)
                self.assertEqual(len(v), width*4+1)
                self.assertTrue(np.isfinite(v).all())
                np.testing.assert_allclose(predict(v, x, act), y, atol=1e-8)

    def test_bad_arguments(self):
        for options in (dict(starts=0), dict(steps=0)):
            with self.assertRaises(ValueError):
                fit(self.x, self.y, np.random.default_rng(1), 3, 'tanh', **options)
        for y in ([], self.y[:-1], [np.nan] * len(self.y), 4.):
            with self.assertRaises(ValueError):
                fit(self.x, y, np.random.default_rng(1), 3, 'relu')


if __name__ == '__main__':
    unittest.main()
