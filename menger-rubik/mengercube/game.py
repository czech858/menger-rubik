"""Game loop, interaction state machine and Kitty display.

The puzzle is a stack of levels.  Level 0 is the classic 3x3x3 Rubik cube
whose cubies are Menger sponges.  Descending into a cubie creates the next
level: an n x n x n grid containing the cells kept by the Menger rule, each
cell again a sponge one iteration shallower.  Every level stays in the stack
and is rendered in its true nested position, so the surrounding cube remains
visible when zoomed in.
"""

from __future__ import annotations

import math
import os
import select
import signal
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .camera import Camera
from .config import (
    MAX_LEVEL_CUBES,
    MAX_LEVEL_VERTICES,
    MAX_MENGER_CUBES,
    Config,
    MengerParams,
    kept_cells,
)
from .cube import FACE_AXES, FACE_ORDER, Cube, Cubie, menger_cube_positions
from .hud import Hud, HudState
from .input import Event, InputParser, Key, Mouse, Terminal, terminal_size
from .kitty import KittyGraphics
from .mathutil import project_to_screen, ray_aabb, ray_from_screen, rotation_axis_angle, scaling, translation
from .renderer import Geometry, LevelDraw, NO_LAYER, Renderer
from .scene import ActiveTurn

FACE_KEYS = {"1": "U", "2": "D", "3": "L", "4": "R", "5": "F", "6": "B"}
TARGET_EXTENT = 1.47


@dataclass
class Level:
    cube: Cube
    world_model: np.ndarray
    depth: int
    path: list[tuple[int, int, int]]
    geometry: Geometry
    entry_cubie: Cubie | None = None
    # Stable identity of this level: home coordinates of each entered cubie.
    # Unlike the display path it does not change when a parent layer turns.
    lineage: tuple[tuple[int, int, int], ...] = ()
    started: bool = False
    start_time: float = field(default_factory=time.monotonic)
    solved_at: float | None = None
    last_clock: int = 0
    saved_cam: tuple[float, float, float] | None = None
    last_cam: tuple[float, float, float] | None = None


@dataclass
class CachedLevel:
    """A level's puzzle state kept after leaving it."""
    cube: Cube
    started: bool
    start_time: float
    solved_at: float | None
    last_clock: int
    cam: tuple[float, float, float] | None = None


def _face_from_normal(normal: np.ndarray) -> str:
    axis = int(np.argmax(np.abs(normal)))
    sign = 1 if normal[axis] > 0 else -1
    for name, (a, s) in FACE_AXES.items():
        if a == axis and s == sign:
            return name
    return "F"


def _apply_notation(cube: Cube, text: str) -> None:
    for token in text.split():
        if not token:
            continue
        name = token[0].upper()
        if name not in FACE_AXES:
            continue
        quarter = -1 if "'" in token else (2 if "2" in token else 1)
        axis, layer = cube.face_layer(name)
        cube.turn(axis, layer, quarter)


def _rot4(orient: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = orient
    return m


class Game:
    def __init__(self, cfg: Config, force: bool = False):
        self.cfg = cfg
        self.force = force
        self.params = cfg.menger
        colors = cfg.section("colors")
        self.colors = colors
        cam = cfg.section("camera")
        self.camera = Camera(
            yaw=cam["yaw"], pitch=cam["pitch"], distance=cam["distance"], fov=cam["fov"]
        )
        self.base_distance = self.camera.distance
        cube_cfg = cfg.section("cube")
        self.cubie_scale = float(cube_cfg["cubie_scale"])
        self.cubie_spacing = float(cube_cfg["cubie_spacing"])
        render_cfg = cfg.section("render")
        self.max_width = int(render_cfg["max_width"])
        self.max_height = int(render_cfg["max_height"])
        self.fps = max(5, int(render_cfg["fps"]))
        self.supersample = float(render_cfg.get("supersample", 1.0))
        self.cell_w = float(render_cfg.get("cell_width", 8))
        self.cell_h = float(render_cfg.get("cell_height", 16))

        self.renderer = Renderer(self.max_width, self.max_height, colors)
        self.hud = Hud()

        root_cube = Cube(colors)
        root_extent = (1 + self.cubie_scale) * self.cubie_spacing
        self.root_model = scaling(TARGET_EXTENT / root_extent)
        root_geometry = self.renderer.create_geometry(self.params)
        if root_geometry.vertex_count * len(root_cube.cubies) > MAX_LEVEL_VERTICES:
            raise ValueError(
                "Menger parameters exceed the vertex budget "
                f"({root_geometry.vertex_count * len(root_cube.cubies)} > "
                f"{MAX_LEVEL_VERTICES}); lower iterations or gap"
            )
        self.levels: list[Level] = [
            Level(
                cube=root_cube,
                world_model=self.root_model,
                depth=0,
                path=[],
                geometry=root_geometry,
            )
        ]
        self.level_cache: OrderedDict[tuple, CachedLevel] = OrderedDict()
        # Levels that were left but are still drawn inside their parent.
        self.dormant: OrderedDict[tuple, Level] = OrderedDict()
        self._frame_camera(self.level)

        self.selected_face = "F"
        self.selected_cubie: np.ndarray | None = None
        self.active: ActiveTurn | None = None
        self.queue: list[tuple[int, int, int]] = []
        self.panel: str | None = None
        self.field_index = 0
        self.message = ""
        self.message_until = 0.0
        self.running = True
        self.dirty = True
        self.last_draw = 0.0
        self.resize_pending = True

        # mouse interaction
        self.mouse_mode: str | None = None
        self.orbit_last: tuple[int, int] | None = None
        self.press: dict | None = None
        self.drag_screen_dir: np.ndarray | None = None
        self.drag_sign = 1
        self.drag_scale = 100.0

        # last frame metrics, used to map terminal cells to pixels
        self.cols = 80
        self.rows = 24
        self.frame_w = 640
        self.frame_h = 480
        self.view_proj = self.camera.view_proj(self.frame_w / self.frame_h)

    # ------------------------------------------------------------- level state
    @property
    def level(self) -> Level:
        return self.levels[-1]

    @property
    def cube(self) -> Cube:
        return self.level.cube

    @property
    def depth(self) -> int:
        return self.level.depth

    @property
    def started(self) -> bool:
        return self.level.started

    @started.setter
    def started(self, value: bool) -> None:
        self.level.started = value

    @property
    def start_time(self) -> float:
        return self.level.start_time

    @start_time.setter
    def start_time(self, value: float) -> None:
        self.level.start_time = value

    @property
    def solved_at(self) -> float | None:
        return self.level.solved_at

    @solved_at.setter
    def solved_at(self, value: float | None) -> None:
        self.level.solved_at = value

    @property
    def _last_clock(self) -> int:
        return self.level.last_clock

    @_last_clock.setter
    def _last_clock(self, value: int) -> None:
        self.level.last_clock = value

    def _local_extent(self, level: Level) -> float:
        n = max(abs(level.cube.bounds[0]), abs(level.cube.bounds[1]))
        return (n + self.cubie_scale) * self.cubie_spacing

    def _level_center_extent(self, level: Level) -> tuple[np.ndarray, float]:
        center = (level.world_model @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]
        scale = float(np.linalg.norm(level.world_model[:3, 0]))
        return center, self._local_extent(level) * scale

    def _frame_camera(
        self, level: Level, yaw: float | None = None, pitch: float | None = None
    ) -> None:
        center, extent = self._level_center_extent(level)
        self.camera.frame(
            center, extent, TARGET_EXTENT, self.base_distance, yaw=yaw, pitch=pitch
        )

    def _restore_camera(self, level: Level) -> None:
        self._frame_camera(level)
        saved = level.saved_cam
        if saved is not None:
            yaw, pitch, distance = saved
            self.camera.goal_yaw = yaw
            self.camera.goal_pitch = pitch
            self.camera.goal_distance = max(
                self.camera.distance_min,
                min(self.camera.distance_max, distance),
            )
            level.saved_cam = None

    def _all_levels(self) -> dict[tuple, Level]:
        levels = {level.lineage: level for level in self.levels}
        levels.update(self.dormant)
        return levels

    def _recompute_world_models(self) -> None:
        """Rebuild nested transforms from the current cubie positions."""
        levels = self._all_levels()
        root = self.levels[0]
        for lineage in sorted(levels, key=len):
            level = levels[lineage]
            if level is root:
                level.world_model = self.root_model
                level.path = []
                continue
            parent = levels.get(lineage[:-1])
            cubie = level.entry_cubie
            if parent is None or cubie is None:
                continue
            level.path = parent.path + [tuple(int(v) for v in cubie.pos)]
            extent = self._local_extent(level)
            local = (
                translation(cubie.pos.astype(np.float64) * self.cubie_spacing)
                @ _rot4(cubie.orient)
                @ scaling(self.cubie_scale / extent)
            )
            level.world_model = parent.world_model @ local

    def _retarget_camera(self) -> None:
        center, _extent = self._level_center_extent(self.level)
        self.camera.goal_target = center.copy()

    def enter_selected(self) -> None:
        if self.selected_cubie is None:
            self.set_message("click a cubie first")
            return
        if self.depth >= self.params.iterations:
            self.set_message("maximum depth reached")
            return
        cubie = self.cube.cubie_at(self.selected_cubie)
        if cubie is None:
            self.set_message("no cubie there")
            return
        n = self.params.divisions
        t = self.params.removal_threshold
        positions = menger_cube_positions(n, t)
        if not positions:
            self.set_message("this structure has no inner cells")
            return
        remaining = self.params.iterations - (self.depth + 1)
        total = len(positions) * (kept_cells(n, t) ** remaining)
        if total > MAX_LEVEL_CUBES:
            self.set_message(
                f"inner level too large: {total} cubes (max {MAX_LEVEL_CUBES})"
            )
            return

        parent = self.level
        # Key by cubie identity (home coordinate chain), not current position,
        # so a child's state survives turns of its enclosing cube.
        lineage = parent.lineage + (tuple(int(v) for v in cubie.home),)
        dormant_level = self.dormant.pop(lineage, None)
        cached = self.level_cache.pop(lineage, None)
        restored_cam = None
        if dormant_level is not None:
            # Promote the still-visible level: geometry and state are reused.
            level = dormant_level
            level.entry_cubie = cubie
            level.saved_cam = None
            restored_cam = level.last_cam
        else:
            if cached is not None:
                child = cached.cube
            else:
                child = Cube(
                    self.colors,
                    positions=positions,
                    bounds=(-(n // 2), n // 2),
                    face_colors=cubie.stickers,
                )
            geometry = self.renderer.create_geometry(
                MengerParams(
                    iterations=remaining,
                    divisions=n,
                    removal_threshold=t,
                    gap=self.params.gap,
                )
            )
            if geometry.vertex_count * len(positions) > MAX_LEVEL_VERTICES:
                geometry.destroy()
                self.set_message("inner level exceeds the vertex budget")
                return
            level = Level(
                cube=child,
                world_model=np.eye(4),
                depth=parent.depth + 1,
                path=[],
                geometry=geometry,
                entry_cubie=cubie,
                lineage=lineage,
                started=cached.started if cached else False,
                start_time=cached.start_time if cached else time.monotonic(),
                solved_at=cached.solved_at if cached else None,
                last_clock=cached.last_clock if cached else 0,
            )
            restored_cam = cached.cam if cached else None
        parent.saved_cam = (self.camera.yaw, self.camera.pitch, self.camera.distance)
        self.levels.append(level)
        self._recompute_world_models()
        self.selected_cubie = None
        self.active = None
        self.queue.clear()
        self.press = None
        self.drag_screen_dir = None
        self.mouse_mode = None
        self.orbit_last = None
        center, _extent = self._level_center_extent(self.level)
        parent_center, _ = self._level_center_extent(parent)
        outward = center - parent_center
        yaw = pitch = None
        if np.linalg.norm(outward) > 1e-9:
            outward = outward / np.linalg.norm(outward)
            yaw = math.degrees(math.atan2(outward[0], outward[2]))
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, outward[1]))))
        self._frame_camera(self.level, yaw=yaw, pitch=pitch)
        if restored_cam is not None:
            self.camera.goal_yaw = restored_cam[0]
            self.camera.goal_pitch = restored_cam[1]
            self.camera.goal_distance = max(
                self.camera.distance_min,
                min(self.camera.distance_max, restored_cam[2]),
            )
        self.set_message(
            f"{'restored' if (dormant_level is not None or cached) else 'entered'}"
            f" depth {self.depth}"
        )

    def _local_extent_for_positions(self, positions) -> float:
        n = max(max(abs(p[0]), abs(p[1]), abs(p[2])) for p in positions)
        return (n + self.cubie_scale) * self.cubie_spacing

    def exit_level(self) -> None:
        if len(self.levels) <= 1:
            self.set_message("already at the top level")
            return
        level = self.levels.pop()
        level.last_cam = (self.camera.yaw, self.camera.pitch, self.camera.distance)
        self.level_cache[level.lineage] = CachedLevel(
            cube=level.cube,
            started=level.started,
            start_time=level.start_time,
            solved_at=level.solved_at,
            last_clock=level.last_clock,
            cam=level.last_cam,
        )
        while len(self.level_cache) > 64:
            self.level_cache.popitem(last=False)
        # Keep the level drawn inside its parent so its altered colours stay
        # visible after leaving.
        self.dormant.pop(level.lineage, None)
        self.dormant[level.lineage] = level
        self.dormant.move_to_end(level.lineage)
        self._trim_dormant()
        self._recompute_world_models()
        self.selected_cubie = None
        self.active = None
        self.queue.clear()
        self.press = None
        self.drag_screen_dir = None
        self.mouse_mode = None
        self.orbit_last = None
        self._restore_camera(self.level)
        self.set_message(f"back to depth {self.depth}")

    MAX_DORMANT = 4

    def _trim_dormant(self) -> None:
        while len(self.dormant) > self.MAX_DORMANT:
            key, old = self.dormant.popitem(last=False)
            old.geometry.destroy()
            for other in list(self.dormant):
                if len(other) > len(key) and other[: len(key)] == key:
                    self.dormant.pop(other).geometry.destroy()

    def _destroy_all_geometries(self) -> None:
        while len(self.levels) > 1:
            self.levels.pop().geometry.destroy()
        for level in self.levels:
            level.geometry.destroy()
        for level in self.dormant.values():
            level.geometry.destroy()
        self.dormant.clear()

    def _reset_levels(self) -> None:
        while len(self.levels) > 1:
            self.levels.pop().geometry.destroy()
        for level in self.dormant.values():
            level.geometry.destroy()
        self.dormant.clear()
        self.level_cache.clear()
        self.selected_cubie = None
        self.active = None
        self.queue.clear()
        self.press = None
        self.drag_screen_dir = None
        self.mouse_mode = None
        self.orbit_last = None
        self.levels[0].saved_cam = None
        self.levels[0].geometry.set_mesh(self.params)
        self._restore_camera(self.levels[0])

    # ------------------------------------------------------------------ util
    def set_message(self, text: str, seconds: float = 2.5) -> None:
        self.message = text
        self.message_until = time.monotonic() + seconds
        self.dirty = True

    def elapsed(self) -> float:
        if not self.started:
            return 0.0
        end = self.solved_at if self.solved_at is not None else time.monotonic()
        return max(0.0, end - self.start_time)

    @property
    def solved(self) -> bool:
        return self.started and self.cube.is_solved()

    def _touch(self) -> None:
        """A new user move: restart the clock if the puzzle was solved."""
        if self.solved_at is not None:
            self.started = True
            self.start_time = time.monotonic()
            self.solved_at = None
        elif not self.started:
            self.started = True
            self.start_time = time.monotonic()

    def _after_state_change(self) -> None:
        now = time.monotonic()
        if self.cube.is_solved():
            if self.started and self.solved_at is None:
                self.solved_at = now
                self.set_message("solved!")
        else:
            self.solved_at = None
        self._recompute_world_models()
        self._retarget_camera()
        self.dirty = True

    # ---------------------------------------------------------------- turns
    def start_turn(self, axis: int, layer: int, quarter: int) -> None:
        if quarter == 0:
            return
        self._touch()
        if self.active is not None:
            self.queue.append((axis, layer, quarter))
            return
        cubies = self.cube.affected(axis, layer)
        if not cubies:
            return
        self.active = ActiveTurn(
            axis=axis,
            layer=layer,
            angle=0.0,
            target=quarter * 90.0,
            speed=720.0,
            cubies=cubies,
            dragging=False,
        )
        self.dirty = True

    def _finish_turn(self) -> None:
        active = self.active
        if active is None:
            return
        quarter = int(round(active.target / 90.0))
        if quarter % 4:
            self.cube.turn(active.axis, active.layer, quarter, record=True)
        self.active = None
        self._after_state_change()
        if self.queue:
            axis, layer, q = self.queue.pop(0)
            self.start_turn(axis, layer, q)

    def update(self, dt: float) -> None:
        if self.camera.moving():
            self.camera.update(dt)
            self.dirty = True
        now = time.monotonic()
        if self.message and now >= self.message_until:
            self.message = ""
            self.dirty = True
        if self.started and self.solved_at is None:
            tick = int(self.elapsed())
            if tick != self._last_clock:
                self._last_clock = tick
                self.dirty = True

        active = self.active
        if active is not None and not active.dragging:
            remaining = active.target - active.angle
            if abs(remaining) <= 0.01:
                active.angle = active.target
                self._finish_turn()
            else:
                step = active.speed * dt
                if abs(remaining) <= step:
                    active.angle = active.target
                    self.dirty = True
                    self._finish_turn()
                else:
                    active.angle += math.copysign(step, remaining)
                    self.dirty = True

    # ----------------------------------------------------------------- input
    def handle_event(self, event: Event) -> None:
        if isinstance(event, Key):
            self.handle_key(event)
        elif isinstance(event, Mouse):
            self.handle_mouse(event)

    def handle_key(self, key: Key) -> None:
        name = key.name
        if key.ctrl and name == "c":
            self.running = False
            return
        if name == "q":
            self.running = False
            return
        if name == "tab":
            self.panel = None if self.panel == "params" else "params"
            self.dirty = True
            return
        if name == "h":
            self.panel = None if self.panel == "help" else "help"
            self.dirty = True
            return
        if self.panel == "params":
            self._handle_params_key(key)
            return
        if self.panel == "help":
            if name in ("escape", "enter"):
                self.panel = None
                self.dirty = True
            return

        if name in FACE_KEYS:
            self.selected_face = FACE_KEYS[name]
            self.dirty = True
        elif name in FACE_ORDER:
            self.selected_face = name
            self.dirty = True
        elif name in ("up", "down"):
            idx = FACE_ORDER.index(self.selected_face)
            idx = (idx - 1) % len(FACE_ORDER) if name == "up" else (idx + 1) % len(FACE_ORDER)
            self.selected_face = FACE_ORDER[idx]
            self.dirty = True
        elif name in ("left", "right"):
            axis, layer = self.cube.face_layer(self.selected_face)
            quarter = (1 if name == "left" else -1) * (1 if layer > 0 else -1)
            if key.shift:
                quarter = -quarter
            self.start_turn(axis, layer, quarter)
        elif name == "enter":
            self.enter_selected()
        elif name in ("escape", "backspace"):
            self.exit_level()
        elif name in ("s", " "):
            self.scramble()
        elif name == "S":
            self.scramble_all()
        elif name == "r":
            self.reset()
        elif name == "z":
            self.undo()
        elif name in ("+", "="):
            self.adjust_param(0, +1)
        elif name in ("-", "_"):
            self.adjust_param(0, -1)

    def _handle_params_key(self, key: Key) -> None:
        name = key.name
        if name == "escape":
            self.panel = None
            self.cfg.save()
            self.dirty = True
        elif name in ("up", "down"):
            delta = -1 if name == "up" else 1
            self.field_index = (self.field_index + delta) % 4
            self.dirty = True
        elif name in ("left", "right"):
            self.adjust_param(self.field_index, -1 if name == "left" else 1)
        elif name in ("s", " "):
            self.scramble()
        elif name == "r":
            self.reset()

    def adjust_param(self, field: int, direction: int) -> None:
        p = MengerParams(
            iterations=self.params.iterations,
            divisions=self.params.divisions,
            removal_threshold=self.params.removal_threshold,
            gap=self.params.gap,
        )
        if field == 0:
            p.iterations += direction
        elif field == 1:
            p.divisions += 2 * direction
        elif field == 2:
            p.removal_threshold += direction
        else:
            p.gap = round(p.gap + 0.05 * direction, 2)
        p.normalize()
        if p.too_large():
            self.set_message(
                f"too large: {p.cubes_per_cubie} cubes/cubie (max {MAX_MENGER_CUBES})"
            )
            return
        if p == self.params:
            return
        from .menger import MengerMesh

        candidate = MengerMesh(p)
        if candidate.vertex_count * 26 > MAX_LEVEL_VERTICES:
            self.set_message("too many vertices; lower iterations or gap")
            return
        self.params = p
        self.cfg.set_menger(p)
        self.cfg.save()
        self._reset_levels()
        self.set_message(f"menger {p.label()}")

    # ---------------------------------------------------------------- actions
    def scramble(self) -> None:
        self.active = None
        self.queue.clear()
        self.cube.scramble(25)
        self.started = True
        self.start_time = time.monotonic()
        self.solved_at = None
        self._recompute_world_models()
        self._retarget_camera()
        self.set_message("scrambled")

    def scramble_all(self) -> None:
        """Scramble every level in the current nested stack."""
        self.active = None
        self.queue.clear()
        now = time.monotonic()
        seen: set[int] = set()
        total = 0
        for level in list(self.levels) + list(self.dormant.values()):
            if id(level.cube) in seen:
                continue
            seen.add(id(level.cube))
            total += 1
            level.cube.scramble(25)
            level.started = True
            level.start_time = now
            level.solved_at = None
            level.last_clock = 0
        for cached in self.level_cache.values():
            if id(cached.cube) in seen:
                continue
            seen.add(id(cached.cube))
            total += 1
            cached.cube.scramble(25)
            cached.started = True
            cached.start_time = now
            cached.solved_at = None
            cached.last_clock = 0
        self._recompute_world_models()
        self._retarget_camera()
        self.set_message(f"scrambled {total} levels")

    def reset(self) -> None:
        self.active = None
        self.queue.clear()
        self.cube.reset()
        self.started = False
        self.solved_at = None
        self._recompute_world_models()
        self._retarget_camera()
        self.set_message("reset")

    def undo(self) -> None:
        if self.active is not None:
            return
        if self.cube.undo() is None:
            return
        self._after_state_change()

    # ------------------------------------------------------------------ mouse
    def handle_mouse(self, mouse: Mouse) -> None:
        if mouse.wheel:
            self.camera.zoom(mouse.wheel)
            self.dirty = True
            return
        if mouse.action == "press":
            self._mouse_press(mouse)
        elif mouse.action == "motion":
            self._mouse_motion(mouse)
        elif mouse.action == "release":
            self._mouse_release(mouse)

    def _pixel_from_cell(self, x: int, y: int) -> tuple[float, float]:
        px = (x + 0.5) / max(1, self.cols) * self.frame_w
        py = (y + 0.5) / max(1, self.rows) * self.frame_h
        return px, py

    def _pick(self, x: int, y: int):
        px, py = self._pixel_from_cell(x, y)
        origin, direction = ray_from_screen(
            px, py, self.view_proj, self.frame_w, self.frame_h
        )
        inv = np.linalg.inv(self.level.world_model)
        o = inv @ np.array([origin[0], origin[1], origin[2], 1.0])
        d = inv @ np.array([direction[0], direction[1], direction[2], 0.0])
        o = o[:3] / o[3]
        d = d[:3]
        nd = np.linalg.norm(d)
        if nd < 1e-12:
            return None
        d = d / nd
        half = self._local_extent(self.level) + 0.15
        hit = ray_aabb(o, d, half=half)
        if hit is None or not self.cube.cubies:
            return None
        _t, point, normal = hit
        best = min(
            self.cube.cubies,
            key=lambda c: float(
                np.sum((c.pos.astype(np.float64) * self.cubie_spacing - point) ** 2)
            ),
        )
        world_point = (self.level.world_model @ np.array([point[0], point[1], point[2], 1.0]))[:3]
        return {
            "point": point,
            "world_point": world_point,
            "normal": normal,
            "coord": best.pos.copy(),
            "cell": (x, y),
        }

    def _mouse_press(self, mouse: Mouse) -> None:
        if mouse.button == 2:
            self.mouse_mode = "orbit"
            self.orbit_last = (mouse.x, mouse.y)
            return
        if mouse.button != 0:
            return
        pick = self._pick(mouse.x, mouse.y)
        if pick is None or self.panel is not None:
            self.mouse_mode = "orbit"
            self.orbit_last = (mouse.x, mouse.y)
            return
        self.press = pick
        self.selected_face = _face_from_normal(pick["normal"])
        self.selected_cubie = np.asarray(pick["coord"], dtype=np.int64)
        self.dirty = True

    def _mouse_motion(self, mouse: Mouse) -> None:
        if self.mouse_mode == "orbit" and self.orbit_last is not None:
            dx = mouse.x - self.orbit_last[0]
            dy = mouse.y - self.orbit_last[1]
            self.orbit_last = (mouse.x, mouse.y)
            if dx or dy:
                self.camera.orbit(dx * 5.0, dy * 5.0)
                self.dirty = True
            return

        if self.press is None:
            return

        if self.active is None:
            sx, sy = self.press["cell"]
            if max(abs(mouse.x - sx), abs(mouse.y - sy)) < 3:
                return
            self._begin_drag(mouse)
        if self.active is not None and self.active.dragging:
            self._update_drag(mouse)

    def _begin_drag(self, mouse: Mouse) -> None:
        press = self.press
        if press is None:
            return
        sx, sy = press["cell"]
        dpx = (mouse.x - sx) / max(1, self.cols) * self.frame_w
        dpy = (mouse.y - sy) / max(1, self.rows) * self.frame_h
        drag = np.array([dpx, dpy])
        if np.linalg.norm(drag) < 1e-6:
            return
        drag /= np.linalg.norm(drag)

        normal = press["normal"]
        axis_n = int(np.argmax(np.abs(normal)))
        candidates = [a for a in range(3) if a != axis_n]
        best = None
        model3 = self.level.world_model[:3, :3]
        step = 0.35 * max(float(np.linalg.norm(model3[:, 0])), 1e-6)
        for cand in candidates:
            for sign in (-1, 1):
                direction = np.zeros(3)
                direction[cand] = sign
                p0 = project_to_screen(
                    press["world_point"], self.view_proj, self.frame_w, self.frame_h
                )
                p1 = project_to_screen(
                    press["world_point"] + model3 @ direction * step,
                    self.view_proj,
                    self.frame_w,
                    self.frame_h,
                )
                if p0 is None or p1 is None:
                    continue
                sd = np.array([p1[0] - p0[0], p1[1] - p0[1]])
                if np.linalg.norm(sd) < 1e-6:
                    continue
                sd /= np.linalg.norm(sd)
                score = float(np.dot(sd, drag))
                if best is None or score > best[0]:
                    best = (score, direction, sd)
        if best is None:
            return
        _score, direction, screen_dir = best
        rot_axis = np.cross(normal, direction)
        axis = int(np.argmax(np.abs(rot_axis)))
        sign = 1 if rot_axis[axis] > 0 else -1
        layer = int(press["coord"][axis])
        cubies = self.cube.affected(axis, layer)
        if not cubies:
            return
        self._touch()
        self.active = ActiveTurn(
            axis=axis,
            layer=layer,
            angle=0.0,
            target=0.0,
            speed=1400.0,
            cubies=cubies,
            dragging=True,
        )
        self.drag_screen_dir = screen_dir
        self.drag_sign = sign
        self.drag_scale = max(70.0, 0.22 * self.frame_h)
        self.dirty = True

    def _update_drag(self, mouse: Mouse) -> None:
        if self.active is None or self.press is None or self.drag_screen_dir is None:
            return
        sx, sy = self.press["cell"]
        dpx = (mouse.x - sx) / max(1, self.cols) * self.frame_w
        dpy = (mouse.y - sy) / max(1, self.rows) * self.frame_h
        along = dpx * self.drag_screen_dir[0] + dpy * self.drag_screen_dir[1]
        self.active.angle = along / self.drag_scale * 90.0 * self.drag_sign
        self.dirty = True

    def _mouse_release(self, mouse: Mouse) -> None:
        if self.mouse_mode == "orbit":
            self.mouse_mode = None
            self.orbit_last = None
            return
        if self.active is not None and self.active.dragging:
            self.active.dragging = False
            self.active.target = round(self.active.angle / 90.0) * 90.0
            self.active.speed = 1500.0
            self.dirty = True
        self.press = None
        self.drag_screen_dir = None

    # --------------------------------------------------------------- geometry
    def _metrics(self, cols: int, rows: int, xpix: int, ypix: int) -> tuple[int, int, float]:
        if xpix > 0 and ypix > 0 and cols > 0 and rows > 0:
            cw, ch = xpix / cols, ypix / rows
        else:
            cw, ch = self.cell_w, self.cell_h
        aspect = (cols * cw) / (rows * ch)
        max_w, max_h = self.max_width, self.max_height
        # Largest w x h fitting the caps while keeping the terminal aspect.
        h = min(max_h, max_w / aspect)
        w = h * aspect
        w = max(32, min(w, max_w))
        h = max(24, min(h, max_h))
        return int(round(w)), int(round(h)), aspect

    def _view_proj(self, aspect: float) -> np.ndarray:
        _center, extent = self._level_center_extent(self.level)
        near = max(1e-5, extent * 0.02)
        far = max(20.0, 5.0 + self.camera.distance * 2.0)
        vp = self.camera.view_proj(aspect, near=near, far=far)
        if self.panel == "params":
            # Slide the cube left so the definition panel does not cover it.
            vp = vp.copy()
            vp[0] += -0.36 * vp[3]
        return vp

    def render_image(
        self, cols: int, rows: int, xpix: int = 0, ypix: int = 0
    ) -> np.ndarray:
        self.cols, self.rows = cols, rows
        w, h, aspect = self._metrics(cols, rows, xpix, ypix)
        self.frame_w, self.frame_h = w, h
        self.view_proj = self._view_proj(aspect)

        all_levels = self._all_levels()
        hidden_map: dict[tuple, set[tuple[int, int, int]]] = {
            lineage: set() for lineage in all_levels
        }
        for lineage, level in all_levels.items():
            if not lineage:
                continue
            parent = all_levels.get(lineage[:-1])
            if parent is not None and level.entry_cubie is not None:
                hidden_map[lineage[:-1]].add(
                    tuple(int(v) for v in level.entry_cubie.pos)
                )
        for lineage, level in all_levels.items():
            level.geometry.sync_cube(
                level.cube,
                self.cubie_scale,
                self.cubie_spacing,
                hidden=hidden_map.get(lineage),
            )

        ancestor_draws = [
            LevelDraw(geometry=level.geometry, model=level.world_model, alpha=0.28)
            for level in self.levels[:-1]
        ]
        focused = self.level
        sel_axis, sel_layer = focused.cube.face_layer(self.selected_face)
        focused_draw = LevelDraw(
            geometry=focused.geometry,
            model=focused.world_model,
            active=self.active,
            selected_axis=sel_axis,
            selected_layer=float(sel_layer),
            selected_cubie=self.selected_cubie,
            alpha=1.0,
        )
        dormant_draws = [
            LevelDraw(geometry=level.geometry, model=level.world_model, alpha=1.0)
            for level in self.dormant.values()
        ]
        # Ghost ancestors first (no depth writes), then the focused level and
        # the still-visible levels nested inside it.
        draws = ancestor_draws + [focused_draw] + dormant_draws

        ss = max(1.0, self.supersample)
        rw = min(self.max_width, int(round(w * ss)))
        rh = int(round(rw / aspect))
        if rh > self.max_height:
            rh = self.max_height
            rw = int(round(rh * aspect))
        rw = max(64, rw)
        rh = max(48, rh)

        pixels = self.renderer.render(
            self._view_proj(rw / rh),
            self.camera.eye(),
            time.monotonic(),
            draws,
            width=rw,
            height=rh,
        )
        if (rw, rh) != (w, h):
            pixels = np.asarray(
                Image.fromarray(pixels).resize((w, h), Image.LANCZOS)
            )

        path = " › ".join(
            "(" + ",".join(str(v) for v in p) + ")" for p in self.level.path
        )
        selected = (
            "(" + ",".join(str(int(v)) for v in self.selected_cubie) + ")"
            if self.selected_cubie is not None
            else ""
        )
        hud_state = HudState(
            params=self.params,
            selected_face=self.selected_face,
            moves=self.cube.move_count,
            elapsed=self.elapsed(),
            solved=self.solved,
            panel=self.panel,
            field_index=self.field_index,
            message=self.message,
            message_until=self.message_until,
            now=time.monotonic(),
            depth=self.depth,
            max_depth=self.params.iterations,
            breadcrumb=path,
            selected=selected,
            can_enter=self.depth < self.params.iterations,
        )
        return self.hud.draw(pixels, hud_state)

    # ------------------------------------------------------------------- loop
    def run(self) -> int:
        parser = InputParser()
        kitty = KittyGraphics(sys.stdout.buffer)
        in_fd, out_fd = 0, 1

        def on_winch(_sig, _frame):
            self.resize_pending = True

        def on_term(_sig, _frame):
            self.running = False

        old_winch = signal.signal(signal.SIGWINCH, on_winch)
        old_term = signal.signal(signal.SIGTERM, on_term)
        try:
            with Terminal(in_fd, out_fd):
                kitty.hide_cursor()
                last = time.monotonic()
                esc_since: float | None = None
                try:
                    while self.running:
                        now = time.monotonic()
                        dt = min(0.1, now - last)
                        last = now
                        if self.resize_pending:
                            self.resize_pending = False
                            self.dirty = True
                        timeout = 1.0 / self.fps if (self.dirty or self.active) else 0.2
                        if parser.pending_escape():
                            timeout = 0.03
                        ready, _, _ = select.select([in_fd], [], [], timeout)
                        if ready:
                            data = os.read(in_fd, 4096)
                            if not data:
                                break
                            for event in parser.feed(data):
                                self.handle_event(event)
                        if parser.pending_escape():
                            if esc_since is None:
                                esc_since = time.monotonic()
                            elif time.monotonic() - esc_since > 0.05:
                                self.handle_event(parser.take_escape())
                                esc_since = None
                        else:
                            esc_since = None
                        self.update(dt)
                        now = time.monotonic()
                        if self.dirty and now - self.last_draw >= 1.0 / self.fps:
                            cols, rows, xpix, ypix = terminal_size(out_fd)
                            frame = self.render_image(cols, rows, xpix, ypix)
                            kitty.send_rgb(frame, cols, rows)
                            self.last_draw = now
                            self.dirty = False
                finally:
                    kitty.clear()
        finally:
            signal.signal(signal.SIGWINCH, old_winch)
            signal.signal(signal.SIGTERM, old_term)
            self._destroy_all_geometries()
            self.renderer.close()
        return 0

    # --------------------------------------------------------------- snapshot
    def snapshot(
        self,
        path: str,
        cols: int = 160,
        rows: int = 50,
        scramble: int = 0,
        turns: str = "",
        panel: str | None = None,
    ) -> None:
        try:
            if scramble:
                self.cube.scramble(scramble)
                self.started = True
            if turns:
                _apply_notation(self.cube, turns)
            self.panel = panel
            frame = self.render_image(cols, rows)
            Image.fromarray(frame).save(path)
        finally:
            self._destroy_all_geometries()
            self.renderer.close()
