import unittest

import numpy as np

from mengercube.camera import Camera
from mengercube.config import Config, MengerParams
from mengercube.cube import Cube, menger_cube_positions
from mengercube.renderer import LevelDraw, Renderer
from mengercube.scene import ActiveTurn


class RendererTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.renderer = Renderer(96, 96, self.cfg.section("colors"))
        self.geometry = self.renderer.create_geometry(MengerParams(iterations=1))
        self.cube = Cube(self.cfg.section("colors"))
        self.camera = Camera()

    def tearDown(self):
        self.geometry.destroy()
        self.renderer.close()

    def render(self, active=None, cube=None, model=None):
        cube = cube if cube is not None else self.cube
        self.geometry.sync_cube(cube, 0.47, 1.0)
        axis, layer = cube.face_layer("F")
        return self.renderer.render(
            self.camera.view_proj(1.0),
            self.camera.eye(),
            0.0,
            [
                LevelDraw(
                    geometry=self.geometry,
                    model=np.eye(4) if model is None else model,
                    active=active,
                    selected_axis=axis,
                    selected_layer=float(layer),
                )
            ],
            width=96,
            height=96,
        )

    def test_frame_shape_and_content(self):
        pixels = self.render()
        self.assertEqual(pixels.shape, (96, 96, 3))
        self.assertEqual(pixels.dtype, np.uint8)
        self.assertGreater(int(pixels.max()), 20)

    def test_sync_is_idempotent(self):
        self.render()
        self.render()

    def test_active_turn_changes_image(self):
        static = self.render()
        turning = self.render(ActiveTurn(axis=1, layer=1, angle=45.0))
        self.assertFalse(np.array_equal(static, turning))

    def test_turn_updates_geometry(self):
        before = self.render()
        self.cube.turn(0, 1, 1)
        after = self.render()
        self.assertFalse(np.array_equal(before, after))

    def test_inner_cube_render(self):
        inner = Cube(
            self.cfg.section("colors"),
            positions=menger_cube_positions(3, 2),
            bounds=(-1, 1),
        )
        pixels = self.render(cube=inner)
        self.assertEqual(pixels.shape, (96, 96, 3))
        self.assertGreater(int(pixels.max()), 20)

    def test_two_levels_in_one_frame(self):
        outer = self.render()
        inner = Cube(
            self.cfg.section("colors"),
            positions=menger_cube_positions(3, 2),
            bounds=(-1, 1),
        )
        geom2 = self.renderer.create_geometry(MengerParams(iterations=0))
        try:
            geom2.sync_cube(inner, 0.2, 0.4)
            model = np.eye(4)
            model[:3, 3] = (1.0, 1.0, 1.0)
            both = self.renderer.render(
                self.camera.view_proj(1.0),
                self.camera.eye(),
                0.0,
                [
                    LevelDraw(geometry=self.geometry, model=np.eye(4)),
                    LevelDraw(geometry=geom2, model=model),
                ],
                width=96,
                height=96,
            )
        finally:
            geom2.destroy()
        self.assertFalse(np.array_equal(outer, both))


if __name__ == "__main__":
    unittest.main()
