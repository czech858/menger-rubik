"""Orbit camera with a framing tween for descending into nested levels."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .mathutil import look_at, perspective


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass
class Camera:
    yaw: float = 35.0
    pitch: float = 24.0
    distance: float = 8.6
    fov: float = 38.0
    target: np.ndarray = field(default_factory=lambda: np.zeros(3))
    goal_target: np.ndarray = field(default_factory=lambda: np.zeros(3))
    goal_distance: float | None = None
    goal_yaw: float | None = None
    goal_pitch: float | None = None
    distance_min: float = 4.0
    distance_max: float = 16.0

    def eye(self) -> np.ndarray:
        y = math.radians(self.yaw)
        p = math.radians(self.pitch)
        return self.target + self.distance * np.array(
            [math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)]
        )

    def view(self) -> np.ndarray:
        return look_at(self.eye(), self.target, np.array([0.0, 1.0, 0.0]))

    def view_proj(self, aspect: float, near: float = 0.1, far: float = 100.0) -> np.ndarray:
        return perspective(self.fov, aspect, near, far) @ self.view()

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw -= dx * 0.35
        self.pitch = _clamp(self.pitch + dy * 0.35, -85.0, 85.0)
        self.goal_yaw = self.yaw
        self.goal_pitch = self.pitch

    def zoom(self, amount: float) -> None:
        self.distance = _clamp(
            self.distance * (1.0 - amount * 0.12),
            self.distance_min,
            self.distance_max,
        )
        self.goal_distance = self.distance

    def frame(
        self,
        center: np.ndarray,
        extent: float,
        base_extent: float,
        base_distance: float,
        yaw: float | None = None,
        pitch: float | None = None,
    ) -> None:
        """Aim at a level and choose a distance that frames it."""
        self.goal_target = np.asarray(center, dtype=np.float64).copy()
        desired = base_distance * (extent / base_extent)
        self.distance_min = max(0.02, desired * 0.45)
        self.distance_max = max(self.distance_min * 2.0, desired * 2.6)
        self.goal_distance = _clamp(desired, self.distance_min, self.distance_max)
        if yaw is not None:
            self.goal_yaw = yaw
        if pitch is not None:
            self.goal_pitch = pitch

    def restore(
        self, yaw: float, pitch: float, distance: float, center: np.ndarray, extent: float, base_distance: float
    ) -> None:
        self.frame(center, extent, 1.47, base_distance)
        self.goal_yaw = yaw
        self.goal_pitch = pitch
        self.goal_distance = _clamp(distance, self.distance_min, self.distance_max)

    def moving(self) -> bool:
        if np.linalg.norm(self.goal_target - self.target) > 1e-3:
            return True
        if self.goal_distance is not None and abs(self.goal_distance - self.distance) > 1e-3:
            return True
        if self.goal_yaw is not None and abs(self.goal_yaw - self.yaw) > 1e-2:
            return True
        if self.goal_pitch is not None and abs(self.goal_pitch - self.pitch) > 1e-2:
            return True
        return False

    def snap(self) -> None:
        """Jump to the pending framing (used for snapshots/tests)."""
        self.target = self.goal_target.copy()
        if self.goal_distance is not None:
            self.distance = self.goal_distance
            self.goal_distance = None
        if self.goal_yaw is not None:
            self.yaw = self.goal_yaw
            self.goal_yaw = None
        if self.goal_pitch is not None:
            self.pitch = self.goal_pitch
            self.goal_pitch = None

    def update(self, dt: float) -> None:
        alpha = 1.0 - math.exp(-dt * 11.0)
        self.target += (self.goal_target - self.target) * alpha
        if self.goal_distance is not None:
            self.distance += (self.goal_distance - self.distance) * alpha
            if abs(self.goal_distance - self.distance) < 1e-4:
                self.distance = self.goal_distance
                self.goal_distance = None
        if self.goal_yaw is not None:
            delta = (self.goal_yaw - self.yaw + 180.0) % 360.0 - 180.0
            self.yaw += delta * alpha
            if abs(delta) < 0.05:
                self.yaw = self.goal_yaw
                self.goal_yaw = None
        if self.goal_pitch is not None:
            self.pitch += (self.goal_pitch - self.pitch) * alpha
            if abs(self.goal_pitch - self.pitch) < 0.05:
                self.pitch = self.goal_pitch
                self.goal_pitch = None
