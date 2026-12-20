"""Generalized Menger sponge mesh generation.

Formal definition used here
---------------------------
Let C_n = { i : (i + 1/2) / n is in (1/3, 2/3) } be the middle band of an
n x n x n subdivision, and let t be the removal threshold.  One subdivision
step keeps exactly the cells c = (i, j, k) with

    # { c_axis in C_n } < t

Iterating k times gives M_k.  n=3, t=2 is the classic Menger sponge.  A
small ``gap`` shrinks every child cube inside its cell so the recursive
structure can be seen; gap=0 is the solid sponge.
"""

from __future__ import annotations

import numpy as np

from .config import MengerParams, middle_indices

# Unit axis triples (u, v, n) with u x v = n, for CCW winding.
_FACE_BASIS = {
    (0, 1): ((0, 1, 0), (0, 0, 1)),   # +X
    (0, -1): ((0, 0, 1), (0, 1, 0)),  # -X
    (1, 1): ((0, 0, 1), (1, 0, 0)),   # +Y
    (1, -1): ((1, 0, 0), (0, 0, 1)),  # -Y
    (2, 1): ((1, 0, 0), (0, 1, 0)),   # +Z
    (2, -1): ((0, 1, 0), (1, 0, 0)),  # -Z
}
_TRI = np.array([0, 1, 2, 0, 2, 3])


class MengerMesh:
    """A single interleaved vertex array: position, normal, shade."""

    def __init__(self, params: MengerParams):
        self.params = params
        self.vertices = np.zeros((0, 7), dtype=np.float32)
        self.cube_count = 0
        self.build(params)

    def build(self, params: MengerParams) -> None:
        params.normalize()
        if params.too_large():
            raise ValueError(
                f"Menger sponge too large: {params.cubes_per_cubie} cubes per cubie"
            )
        self.params = params
        n = params.divisions
        middle = middle_indices(n)
        kept = [
            (i, j, k)
            for i in range(n)
            for j in range(n)
            for k in range(n)
            if (i in middle) + (j in middle) + (k in middle) < params.removal_threshold
        ]

        # Vectorised recursive subdivision: one row per leaf cube centre.
        centers = np.zeros((1, 3), dtype=np.float64)
        size = 2.0
        for _ in range(params.iterations):
            cell = size / n
            offs = (np.arange(n) - (n - 1) / 2.0) * cell
            child = np.array([[offs[i], offs[j], offs[k]] for i, j, k in kept])
            centers = (centers[:, None, :] + child[None, :, :]).reshape(-1, 3)
            size = cell * (1.0 - params.gap)
        half = size * 0.5

        # With no gap the cubes touch; cull faces shared with a neighbour.
        occupied = None
        keys = None
        if params.gap <= 1e-9 and len(centers):
            grid = np.rint(centers / (2.0 * half)).astype(np.int64)
            shift = int(np.abs(grid).max()) + 2
            g = grid + shift
            base = 2 * shift + 3
            keys = (g[:, 0] * base + g[:, 1]) * base + g[:, 2]
            occupied = np.unique(keys)

        positions: list[np.ndarray] = []
        normals: list[np.ndarray] = []
        shades: list[np.ndarray] = []

        for (axis, sign), (u, v) in _FACE_BASIS.items():
            nvec = np.zeros(3)
            nvec[axis] = sign
            if occupied is not None:
                delta = (
                    (sign * base * base) if axis == 0
                    else (sign * base) if axis == 1
                    else sign
                )
                neighbor = keys + delta
                idx = np.searchsorted(occupied, neighbor)
                idx_clipped = np.minimum(idx, len(occupied) - 1)
                present = (idx < len(occupied)) & (
                    occupied[idx_clipped] == neighbor
                )
                sel = centers[~present]
            else:
                sel = centers
            m = len(sel)
            if m == 0:
                continue
            u = np.asarray(u, dtype=np.float64)
            v = np.asarray(v, dtype=np.float64)
            face = sel + nvec * half
            corners = np.stack(
                [
                    face - u * half - v * half,
                    face + u * half - v * half,
                    face + u * half + v * half,
                    face - u * half + v * half,
                ],
                axis=1,
            )
            positions.append(corners[:, _TRI, :].reshape(-1, 3))
            normals.append(np.tile(nvec, (m * 6, 1)))
            shade = 0.55 + 0.45 * np.clip(
                np.linalg.norm(sel, axis=1) / 1.35, 0.0, 1.0
            )
            shades.append(np.repeat(shade, 6))

        if positions:
            self.vertices = np.column_stack(
                [
                    np.concatenate(positions),
                    np.concatenate(normals),
                    np.concatenate(shades),
                ]
            ).astype(np.float32)
        else:
            self.vertices = np.zeros((0, 7), dtype=np.float32)
        self.cube_count = len(centers)
        self._prepare()

    def _prepare(self) -> None:
        v = self.vertices
        self.positions = v[:, 0:3].copy()
        self.normals = v[:, 3:6].copy()
        self.shade = v[:, 6].copy()
        if len(v):
            axis = np.argmax(np.abs(self.normals), axis=1)
            sign = self.normals[np.arange(len(axis)), axis]
            self.face_idx = axis * 2 + (sign < 0).astype(np.int64)
            self.exposed = (
                np.einsum("ij,ij->i", self.positions, self.normals) > 0.999
            )
        else:
            self.face_idx = np.zeros(0, dtype=np.int64)
            self.exposed = np.zeros(0, dtype=bool)

    @property
    def vertex_count(self) -> int:
        return self.vertices.shape[0]
