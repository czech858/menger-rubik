"""Small numpy math helpers (row-major matrices, OpenGL uploads transpose)."""

from __future__ import annotations

import math

import numpy as np

Vec3 = np.ndarray
Mat4 = np.ndarray


def vec3(x: float, y: float, z: float) -> Vec3:
    return np.array([x, y, z], dtype=np.float64)


def normalize(v: Vec3) -> Vec3:
    n = np.linalg.norm(v)
    return v / n if n else v


def translation(t: Vec3) -> Mat4:
    m = np.eye(4, dtype=np.float64)
    m[:3, 3] = t
    return m


def scaling(s: float) -> Mat4:
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = m[1, 1] = m[2, 2] = s
    return m


def rotation_axis_angle(axis: Vec3, angle_deg: float) -> Mat4:
    """Right-handed rotation about a (not necessarily unit) axis."""
    a = normalize(np.asarray(axis, dtype=np.float64))
    x, y, z = a
    ang = math.radians(angle_deg)
    c, s = math.cos(ang), math.sin(ang)
    C = 1.0 - c
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ]
    )
    return m


def int_rotation(axis: int, quarter_turns: int) -> np.ndarray:
    """Integer 3x3 rotation by 90 degree steps about a coordinate axis."""
    q = quarter_turns % 4
    m = np.eye(3, dtype=np.int64)
    for _ in range(q):
        r = np.eye(3, dtype=np.int64)
        if axis == 0:  # +90 about X: y -> z, z -> -y
            r = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        elif axis == 1:  # +90 about Y: z -> x, x -> -z
            r = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        else:  # +90 about Z: x -> y, y -> -x
            r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        m = r @ m
    return m


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> Mat4:
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye: Vec3, target: Vec3, up: Vec3) -> Mat4:
    f = normalize(target - eye)
    s = normalize(np.cross(f, up))
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float64)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def project_to_screen(point: Vec3, view_proj: Mat4, width: int, height: int) -> tuple[float, float] | None:
    p = view_proj @ np.array([point[0], point[1], point[2], 1.0])
    if p[3] <= 1e-6:
        return None
    ndc = p[:3] / p[3]
    return ((ndc[0] * 0.5 + 0.5) * width, (0.5 - ndc[1] * 0.5) * height)


def ray_from_screen(
    x: float, y: float, view_proj: Mat4, width: int, height: int
) -> tuple[Vec3, Vec3]:
    ndc_x = 2.0 * x / width - 1.0
    ndc_y = 1.0 - 2.0 * y / height
    inv = np.linalg.inv(view_proj)
    near = inv @ np.array([ndc_x, ndc_y, -1.0, 1.0])
    far = inv @ np.array([ndc_x, ndc_y, 1.0, 1.0])
    near = near[:3] / near[3]
    far = far[:3] / far[3]
    return near, normalize(far - near)


def ray_aabb(origin: Vec3, direction: Vec3, half: float = 1.55) -> tuple[float, Vec3, Vec3] | None:
    """Slab intersection with the cube [-half, half]^3.

    Returns (t, point, normal) for the nearest hit, or None.
    """
    tmin, tmax = -math.inf, math.inf
    hit_axis, hit_sign = -1, 0
    for axis in range(3):
        o = origin[axis]
        d = direction[axis]
        if abs(d) < 1e-9:
            if o < -half or o > half:
                return None
            continue
        t1 = (-half - o) / d
        t2 = (half - o) / d
        sign = -1 if t1 < t2 else 1
        t_lo, t_hi = min(t1, t2), max(t1, t2)
        if t_lo > tmin:
            tmin = t_lo
            hit_axis, hit_sign = axis, sign
        tmax = min(tmax, t_hi)
        if tmin > tmax:
            return None
    if tmax < 0:
        return None
    t = tmin if tmin >= 0 else tmax
    point = origin + direction * t
    normal = np.zeros(3)
    if hit_axis >= 0:
        normal[hit_axis] = hit_sign
    else:
        # Camera inside the box: face the camera.
        normal = normalize(origin - point)
    return t, point, normal
