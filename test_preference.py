"""Geometric and statistical guards for the Roofer-first policy."""

import unittest
import numpy as np
from canopy import predict
from hybrid_gis import assemble
from roof_parts import transfer
from roofer_score import local_loss, parse
from roofer_hybrid import fit_rule, equivalent
from test_roofer import block


class Preference(unittest.TestCase):
    def test_cost(self):
        scores = dict(
            e_mae=0.1,
            r_mae=0.14,
            e_p90=0.2,
            r_p90=0.26,
            e_bias=0.02,
            r_bias=0.01,
            e_tri=85,
            r_tri=9,
            e_bend=15,
            r_bend=2,
            loss_cells=0,
        )
        self.assertEqual(fit_rule(scores, "roofer-first"), "simpler")
        with self.assertRaisesRegex(ValueError, "fit"):
            fit_rule(scores, "strict")
        for update in [
            dict(r_tri=80, r_bend=14),
            dict(r_mae=0.18),
            dict(r_p90=0.38),
            dict(r_bias=0.16),
            dict(loss_cells=4),
            dict(loss_cells=None),
        ]:
            with self.assertRaises(ValueError):
                fit_rule(dict(scores, **update), "roofer-first")

    def test_local(self):
        xy = np.repeat([[0, 0], [1, 0], [2, 0], [2, 1], [3, 2]], 3, axis=0)
        old = np.zeros(len(xy))
        new = np.ones(len(xy))
        self.assertEqual(local_loss(xy, old, new), 4)
        self.assertEqual(local_loss(xy, new, new), 0)
        self.assertEqual(local_loss(xy[:2], old[:2], new[:2]), 0)

    def test_equal_volume_is_not_equal_geometry(self):
        obj, x = block()
        t = parse(obj, x)[0]
        a = (x, t, 80.0)
        self.assertTrue(equivalent(a, (x + [0, 0, 0.00001], t, 80.0), 20.0, {}))
        self.assertFalse(equivalent(a, (x + [0.25, 0, 0], t, 80.0), 20.0, {}))

    def test_linked_sections(self):
        o, x = block()
        t = parse(o, x)[0]
        half = x * [0.5, 1, 1]
        x[:, 2] *= 1.02
        a = [("p1", "", "CORE", half, t), ("p2", "", "SECTION", half + [2.5, 0, 0], t)]
        pieces = transfer(a, x, t)
        self.assertEqual([p[:3] for p in a], [p[:3] for p in pieces])
        self.assertAlmostEqual(assemble(pieces)[3], 81.6)

    def test_cap_contact(self):
        o, x = block()
        t = parse(o, x)[0]
        top = x * [0.3, 0.3, 0.2] + [1, 1, 3.25]
        a = [("p1", "", "CORE", x, t), ("p2", "p1", "RAISED", top, t)]
        pieces = transfer(a, x, t)
        self.assertEqual(pieces[1][1], "p1")
        self.assertAlmostEqual(assemble(pieces)[3], 80.0)
        with self.assertRaises(ValueError):
            transfer([a[0], ("p2", "p1", "RAISED", top + [0, 0, 3], t)], x, t)


class Canopy(unittest.TestCase):
    def test_vegetation_support_and_courtyard(self):
        xy = np.indices((61, 61)).reshape(2, -1).T * 0.2 - 6
        xy = xy[np.linalg.norm(xy, axis=1) > 3.6]
        q = np.c_[xy, 10 + 0.3 * xy[:, 0]]
        no = np.empty((0, 3))

        def run(v=no, g=no):
            z, method = predict(q, np.array([[0.0, 0.0]]), np.array([9.6]), v, g)
            return z[0], method[0]

        self.assertEqual(run()[1], "skip")
        canopy = np.array([[0.1, 0.1, 20.0]])
        self.assertEqual(run(canopy)[1], "canopy")
        self.assertAlmostEqual(run(canopy)[0], 10.0, places=5)
        self.assertEqual(run(canopy, np.array([[0.0, 0.0, 1.0]]))[1], "skip")
        self.assertEqual(run(np.array([[0.0, 0.0, 7.0]]))[1], "skip")

    def test_short_gap_fallback(self):
        no = np.empty((0, 3))
        q = np.array([[1.0 + 0.1 * i, 0.1 * i, 7.0] for i in range(20)])
        z, how = predict(q, np.array([[0.0, 0.0]]), np.array([6.7]), no, no)
        self.assertEqual(how[0], "v7")
        self.assertEqual(z[0], 6.7)
