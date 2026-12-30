"""Numerical and independent regression checks for rw_metrics."""
import csv
from itertools import permutations
import json
import math
from pathlib import Path
import unittest

import numpy as np

from experiment import draw, observations, tests, unpack
import rw_metrics as rw
import score


class RecoveryMetricsTests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(763)
        self.w = draw(self.r)
        self.x = self.r.uniform(-1, 1, (64, 2))
        self.iid, self.ood = tests(91, 1, 256)

    def evaluate(self, w, v, name):
        y = rw.predict(w, self.x, name).round(6)
        row = rw.evaluate(w, v, self.x, y, self.iid, self.ood, name)
        json.dumps(row, allow_nan=False)
        return row

    def test_scalar_activations(self):
        formula = {
            "relu": lambda t: max(0., t),
            "leaky": lambda t: max(.1*t, t),
            "tanh": math.tanh,
            "sigmoid": lambda t: 1 / (1 + math.exp(-t)),
            "silu": lambda t: t / (1 + math.exp(-t)),
            "gelu": lambda t: t*(1 + math.erf(t / math.sqrt(2))) / 2,
        }
        for name, f in formula.items():
            direct = [sum(c*f(a*x+b*y+h) for a,b,h,c in unpack(self.w)) + self.w[-1]
                      for x,y in self.x]
            np.testing.assert_allclose(rw.predict(self.w, self.x, name), direct, atol=1e-14)
            with np.errstate(over='raise', invalid='raise'):
                far = rw.predict([1e6, 1e6, 0, 1e6, 0], self.ood, name)
            self.assertTrue(np.all(np.isfinite(far)))
        with self.assertRaises(ValueError):
            rw.predict(self.w, self.x, "unknown")

    def test_assignment(self):
        # Exhaustive reference with ties for small widths.
        for n in range(1, 7):
            for cost in (self.r.random((n, n)), self.r.integers(0, 3, size=(n, n))):
                exact = min(sum(cost[i, j] for i,j in enumerate(p))
                            for p in permutations(range(n)))
                self.assertAlmostEqual(rw._assignment_cost(cost), exact)

    def test_width_twelve_symmetries(self):
        w = draw(self.r, 12)
        for name in rw.ACTIVATIONS:
            v = w.copy()
            u = unpack(v)
            u[:] = self.r.permutation(u)
            if name in ("relu", "leaky"):
                k = self.r.uniform(.01, 20, 12)
                u[:, :3] *= k[:, None]
                u[:, 3] /= k
            elif name in ("sigmoid", "tanh"):
                if name == "sigmoid":
                    v[-1] += u[::2, 3].sum()
                u[::2] *= -1
            row = self.evaluate(w, v, name)
            self.assertTrue(row["passed"] and row["close"], name)
            self.assertLess(row["rel_error"], 1e-12)
            self.assertLess(row["iid_rmse"], 1e-12)
            if name in ("relu", "leaky"):
                self.assertEqual(row["gate"], 1.)
                self.assertEqual(row["dof"], 37)
            else:
                self.assertIsNone(row["gate"])
                self.assertEqual(row["dof"], 49)

    def test_illegal_symmetries(self):
        for name in rw.ACTIVATIONS:
            v = self.w.copy()
            if name == "tanh":
                v[:3] *= -1  # missing the output sign
            else:
                v[:4] *= -1  # also invalid for sigmoid without the bias change
            row = self.evaluate(self.w, v, name)
            self.assertFalse(row["close"], name)
            self.assertGreater(row["iid_rmse"], .01)
            if name not in ("relu", "leaky"):
                v = self.w.copy()
                v[:3] *= 2
                v[3] /= 2
                self.assertFalse(self.evaluate(self.w, v, name)["close"])

    def test_missing_and_degenerate(self):
        for v in (None, [], self.w[:-1], [True]*13, [1e7]*13, [np.nan]*13):
            row = self.evaluate(self.w, v, "relu")
            self.assertFalse(row["passed"] or row["close"])
            self.assertIsNone(row["iid_r2"])
            self.assertEqual(row["rank"], 10)
        v = self.w.copy()
        v[:2] = 0.
        row = self.evaluate(self.w, v, "relu")
        self.assertIsNone(row["rel_error"])
        self.assertIsNotNone(row["iid_rmse"])
        for name in rw.ACTIVATIONS:
            row = self.evaluate(np.zeros(13), np.zeros(13), name)
            self.assertLess(row["rank"], row["dof"])
            self.assertIsNone(row["condition"])
            self.assertIsNone(row["iid_r2"])
            self.assertFalse(row["passed"])

    def test_jacobians(self):
        for name in rw.ACTIVATIONS:
            j = rw.jacobian(self.w, self.x, name)
            w = self.w.copy()
            if name in ("relu", "leaky"):
                # The design has no output signs. Pick the equivalent magnitudes
                # with positive signs for this derivative check.
                u = unpack(w)
                u[:, :3] *= abs(u[:, 3, None])
                u[:, 3] = 1.
            indices = [k for k in range(len(w)) if name not in ("relu", "leaky") or k%4 != 3]
            for k, unit in enumerate(np.eye(len(w))[indices]):
                plus = rw.predict(w + 1e-6*unit, self.x, name)
                minus = rw.predict(w - 1e-6*unit, self.x, name)
                np.testing.assert_allclose(j[:, k], (plus - minus)/2e-6, atol=1e-8)

    def test_gradients(self):
        y = self.r.normal(size=len(self.x))
        ws = np.stack([self.w, draw(self.r)])
        for name in rw.ACTIVATIONS:
            loss, g = rw.loss_grad(ws, self.x, y, name)
            for k, w in enumerate(ws):
                def f(v):
                    return np.mean((rw.predict(v, self.x, name) - y)**2)
                self.assertAlmostEqual(loss[k], f(w))
                for i, e in enumerate(np.eye(len(w))*1e-6):
                    self.assertAlmostEqual(g[k, i], (f(w+e) - f(w-e))/2e-6, places=7)

    def test_adam(self):
        for name in rw.ACTIVATIONS:
            y = rw.predict(self.w, self.x, name).round(6)
            def fit(n):
                return rw.adam(self.x, y, np.random.default_rng(29), 3, name, steps=n)
            first, final = fit(1), fit(100)
            self.assertLess(np.linalg.norm(rw.predict(final, self.x, name)-y),
                            np.linalg.norm(rw.predict(first, self.x, name)-y))
            if name == "relu":
                original = score.adam(self.x, y, np.random.default_rng(29), steps=100)
                np.testing.assert_array_equal(original, final)

    def test_archived_scores_and_ranks(self):
        for run in ("P1", "P2"):
            folder = Path(__file__).parent / run
            seed = int((folder/"seed.txt").read_text())
            weights = json.loads((folder/"weights.json").read_text())
            with (folder/"scores.csv").open() as f:
                scores = {r["case"]: r for r in csv.DictReader(f) if r["method"] == "model"}
            with (folder/"audit.csv").open() as f:
                audit = {r["case"]: r for r in csv.DictReader(f)}
            for case, record in weights.items():
                w = record["target"]
                v = json.loads((folder/"answers"/f"{case}.json").read_text())
                i = int(case[1:])
                x,y = observations(seed, i, case[0], len(w)//4)
                row = rw.evaluate(w, v, x, y, *tests(seed, i), "relu")
                json.dumps(row, allow_nan=False)
                for key in ("gate", "rel_error", "obs_rmse", "iid_rmse",
                            "reduction", "iid_r2", "ood_r2"):
                    self.assertAlmostEqual(row[key], float(scores[case][key]), places=12)
                for key in ("passed", "close"):
                    self.assertEqual(str(row[key]), scores[case][key])
                self.assertEqual(row["rank"], int(audit[case]["local_rank"]))
                if row["rank"] == row["dof"]:
                    self.assertAlmostEqual(row["condition"], float(audit[case]["condition"]), places=9)
                else:
                    self.assertIsNone(row["condition"])


if __name__ == "__main__":
    unittest.main()
