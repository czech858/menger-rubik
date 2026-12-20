import unittest

import numpy as np

from mengercube.config import MengerParams
from mengercube.hud import Hud, HudState


class HudTests(unittest.TestCase):
    def setUp(self):
        self.hud = Hud()
        self.img = np.zeros((240, 320, 3), dtype=np.uint8)

    def test_params_panel(self):
        out = self.hud.draw(
            self.img,
            HudState(
                params=MengerParams(iterations=2),
                panel="params",
                field_index=1,
                moves=12,
                elapsed=34.0,
            ),
        )
        self.assertEqual(out.shape, self.img.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(int(out.sum()), 0)

    def test_help_panel_and_cache(self):
        self.hud.draw(self.img, HudState(params=MengerParams(), panel="help"))
        out = self.hud.draw(self.img, HudState(params=MengerParams(), panel="help"))
        self.assertGreater(int(out.sum()), 0)

    def test_solved_banner(self):
        out = self.hud.draw(
            self.img,
            HudState(params=MengerParams(), solved=True, moves=8, elapsed=12.0),
        )
        self.assertGreater(int(out.sum()), 0)


if __name__ == "__main__":
    unittest.main()
