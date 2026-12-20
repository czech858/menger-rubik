"""Shared scene state."""

from __future__ import annotations

from dataclasses import dataclass

from .cube import Cubie


@dataclass
class ActiveTurn:
    axis: int
    layer: int
    angle: float = 0.0
    target: float = 90.0
    speed: float = 720.0
    cubies: list[Cubie] | None = None
    dragging: bool = False
