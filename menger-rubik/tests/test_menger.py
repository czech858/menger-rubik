import unittest

from mengercube.config import MengerParams, kept_cells, middle_indices
from mengercube.menger import MengerMesh


class MengerTests(unittest.TestCase):
    def test_classic_counts(self):
        self.assertEqual(middle_indices(3), {1})
        self.assertEqual(kept_cells(3, 2), 20)
        self.assertEqual(kept_cells(3, 1), 8)
        self.assertEqual(kept_cells(3, 3), 26)

    def test_mesh_levels(self):
        self.assertEqual(MengerMesh(MengerParams(iterations=0)).cube_count, 1)
        self.assertEqual(MengerMesh(MengerParams(iterations=1)).cube_count, 20)
        self.assertEqual(MengerMesh(MengerParams(iterations=2)).cube_count, 400)

    def test_gap_keeps_topology(self):
        a = MengerMesh(MengerParams(iterations=2, gap=0.0))
        b = MengerMesh(MengerParams(iterations=2, gap=0.15))
        self.assertEqual(a.cube_count, b.cube_count)
        # gap=0 culls hidden interior faces, gap>0 shows them between cubes
        self.assertLess(a.vertex_count, b.vertex_count)

    def test_generalized_divisions(self):
        params = MengerParams(divisions=5, removal_threshold=2)
        mesh = MengerMesh(params)
        self.assertEqual(mesh.cube_count, kept_cells(5, 2))

    def test_too_large_rejected(self):
        params = MengerParams(divisions=9, iterations=2)
        self.assertTrue(params.too_large())
        with self.assertRaises(ValueError):
            MengerMesh(params)

    def test_even_divisions_normalize_odd(self):
        params = MengerParams(divisions=4)
        params.normalize()
        self.assertEqual(params.divisions, 5)


if __name__ == "__main__":
    unittest.main()
