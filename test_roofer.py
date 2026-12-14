"""Independent geometry tests for the opt-in Roofer adapter."""

import unittest
import numpy as np
from scipy.spatial import cKDTree
from roofer_trial import hidden
from roofer_score import face_triangles, surface, parse
from roofer_hybrid import candidate


def block():
    v = np.array(
        [[x, y, z] for z in (0.0, 4.0) for x, y in [(0, 0), (5, 0), (5, 4), (0, 4)]]
    )
    rings = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    sem = dict(
        surfaces=[dict(type=k + "Surface") for k in ["Ground", "Roof", "Wall"]],
        values=[[0, 1, 2, 2, 2, 2]],
    )
    geom = dict(
        type="Solid", lod="2.2", boundaries=[[[r] for r in rings]], semantics=sem
    )
    return dict(CityObjects={"a": dict(geometry=[geom])}), v


class TestRoofer(unittest.TestCase):
    def test_shell(self):
        obj, v = block()
        f, n, count, solids, vol = parse(obj, v)
        self.assertEqual((len(f), n, count, solids), (12, 2, 1, 1))
        self.assertAlmostEqual(vol, 80)
        obj["CityObjects"]["a"]["geometry"][0]["boundaries"][0][2][0].reverse()
        with self.assertRaises(ValueError):
            parse(obj, v)

    def test_grade(self):
        obj, v = block()
        f = parse(obj, v)[0]
        e = v.copy()
        e[:4, 2] = 0.5 + 0.2 * v[:4, 0]
        qa = dict(
            state="ok",
            r_low_coverage="False",
            r_solids="1",
            joint="70",
            r_missing="0",
            n="70",
            e_mae=".2",
            r_mae=".15",
            e_p90=".4",
            r_p90=".25",
        )
        _, _, vol = candidate(obj, v, e, f, 60, qa, {})
        self.assertAlmostEqual(vol, 60)
        with self.assertRaisesRegex(ValueError, "volume"):
            candidate(obj, v, e, f, 80, qa, {})

    def test_hole_and_overhang(self):
        v = np.array(
            [
                [x, y, 3.0]
                for x, y in [
                    (0, 0),
                    (6, 0),
                    (6, 6),
                    (0, 6),
                    (2, 2),
                    (2, 4),
                    (4, 4),
                    (4, 2),
                ]
            ]
        )
        f = np.array(face_triangles(v, [[0, 1, 2, 3], [4, 5, 6, 7]]))
        q = np.array([[1, 1], [3, 3]])
        np.testing.assert_array_equal(surface(v, f, q), [3.0, -np.inf])
        np.testing.assert_array_equal(
            surface(np.vstack([v, v + [0, 0, 2]]), np.vstack([f, f + 8]), q),
            [5.0, -np.inf],
        )

    def test_disks(self):
        disks = np.array([[0, 0, 1.5], [3, 0, 3]])
        self.assertEqual(
            hidden(
                np.array([[1.6, 0], [6, 0], [0, 1.49]]), cKDTree(disks[:, :2]), disks
            ).tolist(),
            [True, False, True],
        )


class TestRepeat(unittest.TestCase):
    def test_geometry_signature(self):
        from roofer_hybrid import signature

        o, v = block()
        digest = signature(o, v)
        face = o["CityObjects"]["a"]["geometry"][0]["boundaries"][0][0][0]
        face[:] = face[1:] + face[:1]
        self.assertEqual(digest, signature(o, v))
        v[-1, 2] += 0.001
        self.assertNotEqual(digest, signature(o, v))
