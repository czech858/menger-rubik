import unittest

import numpy as np

from mengercube.config import Config
from mengercube.game import Game


class LevelPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.cfg.data["render"]["max_width"] = 96
        self.cfg.data["render"]["max_height"] = 96
        self.game = Game(self.cfg, force=True)

    def tearDown(self):
        self.game._destroy_all_geometries()
        self.game.renderer.close()

    def enter(self, pos):
        self.game.selected_cubie = np.array(pos, dtype=np.int64)
        self.game.enter_selected()

    def turn_inner(self):
        g = self.game
        axis, layer = g.cube.face_layer("R")
        g.start_turn(axis, layer, 1)
        g.active.angle = g.active.target
        g._finish_turn()

    def turn_root(self):
        g = self.game
        g.start_turn(0, 1, 1)
        g.active.angle = g.active.target
        g._finish_turn()

    def test_state_restored_after_exit(self):
        self.enter((1, 1, 1))
        self.turn_inner()
        sig = self.game.cube.state_signature()
        self.game.exit_level()
        self.enter((1, 1, 1))
        self.assertEqual(self.game.cube.state_signature(), sig)

    def test_state_follows_cubie_after_parent_turn(self):
        self.enter((1, 1, 1))
        entry = self.game.level.entry_cubie
        self.turn_inner()
        sig = self.game.cube.state_signature()
        self.game.exit_level()

        self.turn_root()
        self.assertNotEqual(tuple(entry.pos), (1, 1, 1))
        self.enter(tuple(int(v) for v in entry.pos))
        self.assertIs(self.game.level.entry_cubie, entry)
        self.assertEqual(self.game.cube.state_signature(), sig)

    def test_different_cubie_is_fresh(self):
        self.enter((1, 1, 1))
        self.turn_inner()
        self.game.exit_level()
        self.enter((-1, -1, -1))
        self.assertTrue(self.game.cube.is_solved())
        self.assertEqual(self.game.cube.move_count, 0)


if __name__ == "__main__":
    unittest.main()
