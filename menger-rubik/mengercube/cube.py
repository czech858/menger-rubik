"""Rubik puzzle state: cubies with integer positions and orientations.

The top level is the classic 3x3x3 cube (26 cubies).  Inner levels are
n x n x n grids containing only the cells kept by the Menger rule; every
occupied cell is a cubie and layers rotate exactly like a Rubik's cube.
"""

from __future__ import annotations

import random

import numpy as np

from .config import middle_indices
from .mathutil import int_rotation

FACE_AXES = {
    "U": (1, 1),
    "D": (1, -1),
    "R": (0, 1),
    "L": (0, -1),
    "F": (2, 1),
    "B": (2, -1),
}
FACE_ORDER = ["U", "D", "L", "R", "F", "B"]

# local face index: 0:+X 1:-X 2:+Y 3:-Y 4:+Z 5:-Z
_FACE_COLOR_KEY = [
    (0, 1, "right"),
    (0, -1, "left"),
    (1, 1, "up"),
    (1, -1, "down"),
    (2, 1, "front"),
    (2, -1, "back"),
]


def face_index(axis: int, sign: int) -> int:
    return axis * 2 + (0 if sign > 0 else 1)


def menger_cube_positions(
    divisions: int, threshold: int, exclude_core: bool = True
) -> list[tuple[int, int, int]]:
    """Occupied positions of one Menger subdivision, centred on the origin."""
    middle = middle_indices(divisions)
    half = (divisions - 1) // 2
    out: list[tuple[int, int, int]] = []
    for i in range(divisions):
        for j in range(divisions):
            for k in range(divisions):
                centers = (i in middle) + (j in middle) + (k in middle)
                if centers >= threshold:
                    continue
                p = (i - half, j - half, k - half)
                if exclude_core and p == (0, 0, 0):
                    continue
                out.append(p)
    return out


def top_level_positions() -> list[tuple[int, int, int]]:
    return [
        (x, y, z)
        for x in (-1, 0, 1)
        for y in (-1, 0, 1)
        for z in (-1, 0, 1)
        if (x, y, z) != (0, 0, 0)
    ]


class Cubie:
    __slots__ = ("home", "pos", "orient", "stickers")

    def __init__(self, home: np.ndarray, stickers: np.ndarray):
        self.home = home.copy()
        self.pos = home.copy()
        self.orient = np.eye(3, dtype=np.int64)
        self.stickers = stickers


class Cube:
    def __init__(
        self,
        colors: dict,
        positions: list[tuple[int, int, int]] | None = None,
        bounds: tuple[int, int] | None = None,
        face_colors=None,
    ):
        self.colors = colors
        self.positions = (
            [tuple(p) for p in positions]
            if positions is not None
            else top_level_positions()
        )
        self.bounds = bounds if bounds is not None else (-1, 1)
        # Optional six local face colours, inherited when nesting a cube
        # inside one cubie of its parent.
        self.face_colors = face_colors
        self.cubies: list[Cubie] = []
        self.history: list[tuple[int, int, int]] = []
        self.move_count = 0
        self.build()

    def build(self) -> None:
        body = np.array(self.colors["body"], dtype=np.float32)
        lo, hi = self.bounds
        self.cubies = []
        for pos in self.positions:
            home = np.array(pos, dtype=np.int64)
            stickers = np.tile(body, (6, 1))
            for axis, sign, key in _FACE_COLOR_KEY:
                edge = hi if sign > 0 else lo
                if home[axis] == edge:
                    fi = face_index(axis, sign)
                    color = None
                    if self.face_colors is not None:
                        inherited = self.face_colors[fi]
                        # Non-sticker faces get the full palette instead of
                        # the parent's dark body colour, so every level is a
                        # complete six-colour puzzle.
                        if not np.allclose(
                            inherited, self.colors["body"], atol=1e-6
                        ):
                            color = inherited
                    if color is None:
                        color = self.colors[key]
                    stickers[fi] = np.array(color, dtype=np.float32)
            self.cubies.append(Cubie(home, stickers))
        self.history.clear()
        self.move_count = 0

    def reset(self) -> None:
        for cubie in self.cubies:
            cubie.pos = cubie.home.copy()
            cubie.orient = np.eye(3, dtype=np.int64)
        self.history.clear()
        self.move_count = 0

    def face_layer(self, face: str) -> tuple[int, int]:
        axis, sign = FACE_AXES[face]
        return axis, (self.bounds[1] if sign > 0 else self.bounds[0])

    def affected(self, axis: int, layer: int) -> list[Cubie]:
        return [c for c in self.cubies if c.pos[axis] == layer]

    def cubie_at(self, pos) -> Cubie | None:
        p = tuple(int(v) for v in pos)
        for cubie in self.cubies:
            if tuple(int(v) for v in cubie.pos) == p:
                return cubie
        return None

    def turn(self, axis: int, layer: int, quarter: int, record: bool = True) -> None:
        q = int(quarter) % 4
        if q == 0:
            return
        r = int_rotation(axis, q)
        for cubie in self.affected(axis, layer):
            cubie.pos = r @ cubie.pos
            cubie.orient = r @ cubie.orient
        if record:
            self.history.append((axis, layer, q if q <= 2 else q - 4))
            self.move_count += 1

    def undo(self) -> tuple[int, int, int] | None:
        if not self.history:
            return None
        axis, layer, quarter = self.history.pop()
        r = int_rotation(axis, -quarter)
        for cubie in self.affected(axis, layer):
            cubie.pos = r @ cubie.pos
            cubie.orient = r @ cubie.orient
        self.move_count = max(0, self.move_count - 1)
        return axis, layer, quarter

    def scramble(self, turns: int = 25, rng: random.Random | None = None) -> None:
        rng = rng or random.Random()
        layers = [(axis, layer) for axis in range(3) for layer in self.bounds]
        last = None
        for _ in range(turns):
            choices = [x for x in layers if x != last]
            axis, layer = rng.choice(choices)
            quarter = rng.choice((-1, 1))
            self.turn(axis, layer, quarter, record=False)
            last = (axis, layer)
        self.history.clear()
        self.move_count = 0

    def is_solved(self) -> bool:
        face_colors: dict[int, np.ndarray] = {}
        for cubie in self.cubies:
            for local_face in range(6):
                color = cubie.stickers[local_face]
                if np.allclose(color, self.colors["body"], atol=1e-6):
                    continue
                local_normal = np.zeros(3, dtype=np.int64)
                local_normal[local_face // 2] = 1 if local_face % 2 == 0 else -1
                world_normal = cubie.orient @ local_normal
                axis = int(np.argmax(np.abs(world_normal)))
                sign = 1 if world_normal[axis] > 0 else -1
                key = face_index(axis, sign)
                if key in face_colors:
                    if not np.allclose(face_colors[key], color):
                        return False
                else:
                    face_colors[key] = color
        return True

    def state_signature(self) -> tuple:
        return tuple(
            (tuple(c.pos), tuple(c.orient.flatten())) for c in self.cubies
        )
