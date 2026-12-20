import unittest

import numpy as np

from mengercube.config import Config
from mengercube.cube import Cube, FACE_AXES, menger_cube_positions


def solved_colors():
    return Config().section("colors")


class CubeTests(unittest.TestCase):
    def setUp(self):
        self.cube = Cube(solved_colors())

    def test_26_cubies(self):
        self.assertEqual(len(self.cube.cubies), 26)
        self.assertTrue(self.cube.is_solved())

    def test_four_turns_identity(self):
        before = self.cube.state_signature()
        for _ in range(4):
            self.cube.turn(0, 1, 1)
        self.assertEqual(before, self.cube.state_signature())
        self.assertTrue(self.cube.is_solved())

    def test_turn_and_inverse(self):
        before = self.cube.state_signature()
        self.cube.turn(1, -1, 1)
        self.assertFalse(self.cube.is_solved())
        self.cube.turn(1, -1, -1)
        self.assertEqual(before, self.cube.state_signature())

    def test_corner_moves_under_u(self):
        corner = next(
            c for c in self.cube.cubies if tuple(c.pos) == (1, 1, 1)
        )
        axis, layer = FACE_AXES["U"]
        self.cube.turn(axis, layer, 1)
        self.assertEqual(tuple(corner.pos), (1, 1, -1))

    def test_undo_restores(self):
        before = self.cube.state_signature()
        self.cube.turn(2, 1, -1)
        self.cube.undo()
        self.assertEqual(before, self.cube.state_signature())
        self.assertEqual(self.cube.move_count, 0)

    def test_scramble_not_solved(self):
        import random

        self.cube.scramble(25, random.Random(7))
        self.assertFalse(self.cube.is_solved())

    def test_stickers_are_uniform_when_solved(self):
        self.assertTrue(self.cube.is_solved())
        self.cube.turn(0, 1, 1)
        self.assertFalse(self.cube.is_solved())

    def test_inner_positions(self):
        pos = menger_cube_positions(3, 2)
        self.assertEqual(len(pos), 20)
        self.assertIn((1, 1, 1), pos)
        self.assertNotIn((0, 0, 0), pos)

    def test_inner_cube_is_turn_invariant(self):
        inner = Cube(
            solved_colors(),
            positions=menger_cube_positions(3, 2),
            bounds=(-1, 1),
        )
        self.assertEqual(len(inner.cubies), 20)
        self.assertTrue(inner.is_solved())
        before = sorted(tuple(int(v) for v in c.pos) for c in inner.cubies)
        inner.turn(0, 1, 1)
        after = sorted(tuple(int(v) for v in c.pos) for c in inner.cubies)
        self.assertEqual(before, after)
        self.assertFalse(inner.is_solved())

    def test_five_by_five_layers_stay_in_set(self):
        inner = Cube(
            solved_colors(),
            positions=menger_cube_positions(5, 2),
            bounds=(-2, 2),
        )
        kept = sorted(tuple(int(v) for v in c.pos) for c in inner.cubies)
        for layer in (2, 0, -2):
            inner.turn(1, layer, 1)
            self.assertEqual(
                kept, sorted(tuple(int(v) for v in c.pos) for c in inner.cubies)
            )

    def test_face_layer_uses_level_bounds(self):
        inner = Cube(
            solved_colors(),
            positions=menger_cube_positions(5, 2),
            bounds=(-2, 2),
        )
        self.assertEqual(inner.face_layer("U"), (1, 2))
        self.assertEqual(inner.face_layer("D"), (1, -2))
        self.assertEqual(inner.face_layer("L"), (0, -2))

    def test_inner_scramble(self):
        import random

        inner = Cube(
            solved_colors(),
            positions=menger_cube_positions(3, 2),
            bounds=(-1, 1),
        )
        inner.scramble(12, random.Random(3))
        self.assertFalse(inner.is_solved())


if __name__ == "__main__":
    unittest.main()
