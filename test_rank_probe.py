"""Tests of the paired rank experiment. Development seeds only."""
from itertools import permutations
import re
import unittest

import numpy as np

from experiment import rng
from rank_probe import _nearby_pair, _prompt, _queries, make


def scalar(w, x):
    return np.array([w[-1] + sum(c * max(0., a * xx + b * yy + h)
                                 for a, b, h, c in w[:-1].reshape(-1, 4))
                     for xx, yy in x])


def rank_and_spectrum(w, x):
    units = w[:-1].reshape(-1, 4)
    aug = np.column_stack((x, np.ones(len(x))))
    active = aug @ units[:, :3].T > 0
    design = np.column_stack([np.ones(len(x))] +
                             [aug * col[:, None] for col in active.T])
    return np.linalg.matrix_rank(design), np.linalg.cond(design), active


class RankProbeTests(unittest.TestCase):
    def test_paired_legal_teachers_and_rank(self):
        for i in range(24):
            row = make(257030, i)
            w, alt, x, a, b = [row[k] for k in ('w', 'alt', 'x', 'a', 'b')]
            self.assertEqual(w.shape, (13,))
            self.assertEqual(x.shape, (64, 2))
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(b.shape, (2,))
            axis = np.linspace(-1, 1, 8).round(5)
            np.testing.assert_array_equal(np.searchsorted(axis, a, 'right'),
                                          np.searchsorted(axis, b, 'right'))
            self.assertTrue(.03 <= np.linalg.norm(a-b) <= .22)
            points = np.vstack((x, a, b))
            self.assertEqual(len(np.unique(points, axis=0)), 66)
            self.assertTrue((abs(points) <= 1).all())
            np.testing.assert_array_equal(points, points.round(5))
            for teacher in (w, alt):
                units = teacher[:-1].reshape(3, 4)
                np.testing.assert_allclose(np.linalg.norm(units[:, :2], axis=1), 1)
                self.assertTrue((abs(units[:, 2]) <= .45).all())
                self.assertTrue((abs(units[:, 3]) >= .5).all())
                self.assertTrue((abs(units[:, 3]) <= 1.6).all())
                self.assertLessEqual(abs(teacher[-1]), .5)
                rank, _, gates = rank_and_spectrum(teacher, x)
                self.assertEqual(rank, 9)
                self.assertTrue(gates.any(0).all() and (~gates).any(0).all())
                self.assertEqual(np.count_nonzero(gates[:, 0] != gates[:, 1]), 2)
                self.assertEqual(rank_and_spectrum(teacher, np.vstack((x, a)))[0], 9)
                rank_b, cond_b, _ = rank_and_spectrum(teacher, np.vstack((x, b)))
                self.assertEqual(rank_b, 10)
                self.assertLessEqual(cond_b, 500.0001)
            truth, other = (scalar(t, points) for t in (w, alt))
            np.testing.assert_allclose(truth[:-1], other[:-1], rtol=0, atol=1e-12)
            self.assertGreaterEqual(abs(truth[-1] - other[-1]), .003 - 1e-12)
            aligned = min(np.linalg.norm(w[:-1].reshape(3, 4)
                                         - alt[:-1].reshape(3, 4)[list(p)])
                          for p in permutations(range(3)))
            self.assertGreaterEqual(aligned, .05*max(map(np.linalg.norm, (w, alt))))

    def test_transmitted_values_and_blinding(self):
        for i in range(5):
            row = make(742151, i)
            x, w, alt = row['x'], row['w'], row['alt']
            self.assertEqual(row['prompt_a'].splitlines()[:-1],
                             row['prompt_b'].splitlines()[:-1])
            self.assertEqual(row['prompt_a'], _prompt(alt, x, row['a']))
            self.assertNotEqual(row['prompt_b'], _prompt(alt, x, row['b']))
            for suffix in ('a', 'b'):
                header, *table, extra = row['prompt_'+suffix].splitlines()
                self.assertIn('65 observations', header)
                self.assertEqual(len(table), 8)
                numbers = np.array([r.split() for r in table], dtype=int)
                self.assertEqual(numbers.shape, (8, 8))
                np.testing.assert_array_equal(numbers.ravel()/1e6, scalar(w, x).round(6))
                p = re.fullmatch(r'Extra observation: f\*1000000 at '
                                 r'\((-?\d\.\d{5}),(-?\d\.\d{5})\) is (-?\d+)\.', extra)
                self.assertIsNotNone(p)
                z = np.array([[float(p[1]), float(p[2])]])
                np.testing.assert_array_equal(z[0], row[suffix])
                self.assertEqual(int(p[3])/1e6, round(scalar(w, z)[0], 6))

    def test_replay_and_assignment(self):
        for i in range(3):
            row = make(6754, i)
            r = rng(6754, i, 610)
            while True:
                pair = _nearby_pair(r, row['x'])
                if pair is None:
                    continue
                q = _queries(r, row['x'], pair)
                if q is not None:
                    break
            np.testing.assert_array_equal(q, [row['a'], row['b']])
            bit = rng(6754, i, 611).integers(2)
            np.testing.assert_array_equal(pair[bit], row['w'])
            np.testing.assert_array_equal(pair[1-bit], row['alt'])
