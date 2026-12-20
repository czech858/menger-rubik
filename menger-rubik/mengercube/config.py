"""Configuration for the game and for the generalized Menger sponge.

Every value can be edited either in ``config.json`` or live in the in-game
parameter panel (Tab).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

DEFAULT_CONFIG = {
    "menger": {
        "iterations": 1,
        "divisions": 3,
        "removal_threshold": 2,
        "gap": 0.0,
    },
    "render": {
        "max_width": 512,
        "max_height": 384,
        "fps": 30,
        "cell_width": 8,
        "cell_height": 16,
        "supersample": 1.0,
    },
    "cube": {
        "cubie_scale": 0.47,
        "cubie_spacing": 1.0,
    },
    "camera": {
        "yaw": 35.0,
        "pitch": 24.0,
        "distance": 8.6,
        "fov": 38.0,
    },
    "colors": {
        "background_top": [0.035, 0.05, 0.07],
        "background_bottom": [0.012, 0.016, 0.022],
        "body": [0.045, 0.05, 0.055],
        "sponge": [0.20, 0.23, 0.26],
        "right": [0.86, 0.12, 0.10],
        "left": [0.98, 0.42, 0.03],
        "up": [0.94, 0.94, 0.90],
        "down": [0.98, 0.82, 0.04],
        "front": [0.08, 0.70, 0.26],
        "back": [0.08, 0.30, 0.90],
    },
}

# Upper bound on subcubes per cubie.  The merged renderer stores 26 copies of
# the mesh, so this keeps the vertex buffer in the low hundreds of MB.  Raise
# it on a machine with lots of RAM (and lower the render resolution to match).
# Coarse cap on subcubes per cubie (Menger depth).  k=3 (8000) is the deepest
# practical level on this hardware; k=4 would build a multi-gigabyte VBO.
MAX_MENGER_CUBES = 8000

# Coarse cap for one rendered level (leaf subcubes across all its cubies).
MAX_LEVEL_CUBES = 5_000_000

# Precise cap: total vertices in one level's merged VBO.  3M vertices is about
# 144 MB of vertex data, which is already a lot for the target machine.
MAX_LEVEL_VERTICES = 3_000_000


@dataclass
class MengerParams:
    iterations: int = 1
    divisions: int = 3
    removal_threshold: int = 2
    gap: float = 0.0

    def normalize(self) -> None:
        self.iterations = max(0, min(4, int(self.iterations)))
        self.divisions = max(3, min(11, int(self.divisions)))
        if self.divisions % 2 == 0:
            self.divisions += 1
        self.removal_threshold = max(1, min(3, int(self.removal_threshold)))
        self.gap = max(0.0, min(0.45, float(self.gap)))

    @property
    def cubes_per_cubie(self) -> int:
        return kept_cells(self.divisions, self.removal_threshold) ** self.iterations

    def too_large(self) -> bool:
        return self.cubes_per_cubie > MAX_MENGER_CUBES

    def label(self) -> str:
        return (
            f"k={self.iterations}  n={self.divisions}  "
            f"t={self.removal_threshold}  g={self.gap:.2f}"
        )


def middle_indices(divisions: int) -> set[int]:
    """Indices whose cell centre lies in the middle third of the axis."""
    return {
        i
        for i in range(divisions)
        if (1.0 / 3.0) < (i + 0.5) / divisions < (2.0 / 3.0)
    }


def kept_cells(divisions: int, threshold: int) -> int:
    """Number of cells kept in one subdivision step.

    A cell is removed when at least ``threshold`` of its coordinates are in
    the middle band.  With n=3 and threshold=2 this is exactly the classic
    Menger sponge rule (20 of 27 cells survive).
    """
    middle = middle_indices(divisions)
    kept = 0
    for i in range(divisions):
        for j in range(divisions):
            for k in range(divisions):
                centers = (i in middle) + (j in middle) + (k in middle)
                if centers < threshold:
                    kept += 1
    return kept


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class Config:
    """Dictionary-backed config with attribute-ish access helpers."""

    def __init__(self, data: dict | None = None, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.data = _deep_merge(DEFAULT_CONFIG, data or {})

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        p = Path(path)
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                return cls(json.load(fh), p)
        return cls(path=p)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2)
            fh.write("\n")

    def section(self, name: str) -> dict:
        return self.data[name]

    @property
    def menger(self) -> MengerParams:
        m = self.data["menger"]
        params = MengerParams(
            iterations=m["iterations"],
            divisions=m["divisions"],
            removal_threshold=m["removal_threshold"],
            gap=m["gap"],
        )
        params.normalize()
        return params

    def set_menger(self, params: MengerParams) -> None:
        self.data["menger"] = asdict(params)
