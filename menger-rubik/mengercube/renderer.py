"""OpenGL 2.1 / GLSL 1.20 renderer for the Menger Rubik cube.

The puzzle is a nested stack of levels.  Each level has its own Geometry
(mesh + merged VBO) and world model; the renderer draws all of them into the
same frame, so ancestors remain visible around the focused cube.  Per vertex
we store level-space position, normal, base colour and the cubie's grid
coordinate.  The animated layer and selected layer are matched against that
coordinate in the shader.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field

import numpy as np
from OpenGL import GL

from .config import MengerParams
from .cube import Cubie
from .glcontext import GLContext
from .mathutil import rotation_axis_angle
from .menger import MengerMesh

_FLOATS = 12          # pos3 normal3 colour3 coord3
_STRIDE = _FLOATS * 4
NO_LAYER = -1000.0
NO_CUBIE = np.array([1000.0, 1000.0, 1000.0])

_VERTEX_SHADER = """
#version 120
attribute vec3 aPos;
attribute vec3 aNormal;
attribute vec3 aColor;
attribute vec3 aCoord;
uniform mat4 uViewProj;
uniform mat4 uFrame;
uniform mat4 uActiveRot;
uniform vec3 uActiveAxis;
uniform float uActiveLayer;
uniform vec3 uSelAxis;
uniform float uSelLayer;
uniform vec3 uSelCubie;
varying vec3 vWorldNormal;
varying vec3 vColor;
varying float vSelected;
varying float vCubieSel;

float inLayer(vec3 coord, vec3 axis, float layer) {
    return 1.0 - step(0.25, abs(dot(coord, axis) - layer));
}

void main() {
    vec4 wp = vec4(aPos, 1.0);
    vec3 n = aNormal;
    if (inLayer(aCoord, uActiveAxis, uActiveLayer) > 0.5) {
        wp = uActiveRot * wp;
        n = mat3(uActiveRot) * n;
    }
    wp = uFrame * wp;
    n = mat3(uFrame) * n;
    vWorldNormal = n;
    vColor = aColor;
    vSelected = inLayer(aCoord, uSelAxis, uSelLayer);
    vCubieSel = 1.0 - step(0.25, length(aCoord - uSelCubie));
    gl_Position = uViewProj * wp;
}
"""

_FRAGMENT_SHADER = """
#version 120
uniform vec3 uLightDir;
uniform vec3 uHalf;
uniform float uGlow;
uniform float uDim;
uniform float uAlpha;
varying vec3 vWorldNormal;
varying vec3 vColor;
varying float vSelected;
varying float vCubieSel;

void main() {
    vec3 n = normalize(vWorldNormal);
    float diff = max(dot(n, uLightDir), 0.0);
    vec3 col = vColor * (0.48 + 0.52 * diff);
    float spec = max(dot(n, uHalf), 0.0);
    spec = spec * spec;
    spec = spec * spec;
    spec = spec * spec;
    col += vec3(0.9, 0.94, 1.0) * spec * 0.13;
    col += vec3(0.34, 0.26, 0.06) * uGlow * vSelected;
    col += vec3(0.22, 0.24, 0.20) * vCubieSel;
    col *= 1.0 - 0.5 * uDim;
    gl_FragColor = vec4(col, uAlpha);
}
"""

_BG_VERTEX = """
#version 120
attribute vec2 aPos;
varying vec2 vUV;
void main() {
    vUV = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

_BG_FRAGMENT = """
#version 120
uniform vec3 uTop;
uniform vec3 uBottom;
uniform vec2 uRes;
varying vec2 vUV;
void main() {
    vec3 col = mix(uBottom, uTop, vUV.y);
    vec2 p = (vUV - vec2(0.5, 0.52)) * vec2(uRes.x / max(uRes.y, 1.0), 1.0);
    float r = max(abs(p.x), abs(p.y));
    col += vec3(0.035, 0.045, 0.055) * (1.0 - r);
    col *= 1.0 - 0.28 * r;
    gl_FragColor = vec4(col, 1.0);
}
"""


def _compile(source: str, kind: int) -> int:
    shader = GL.glCreateShader(kind)
    GL.glShaderSource(shader, source)
    GL.glCompileShader(shader)
    if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
        log = GL.glGetShaderInfoLog(shader)
        raise RuntimeError(f"shader compile failed: {log.decode(errors='replace')}")
    return shader


def _program(vs: str, fs: str, attribs: dict[str, int]) -> int:
    prog = GL.glCreateProgram()
    v = _compile(vs, GL.GL_VERTEX_SHADER)
    f = _compile(fs, GL.GL_FRAGMENT_SHADER)
    GL.glAttachShader(prog, v)
    GL.glAttachShader(prog, f)
    for name, loc in attribs.items():
        GL.glBindAttribLocation(prog, loc, name)
    GL.glLinkProgram(prog)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        log = GL.glGetProgramInfoLog(prog)
        raise RuntimeError(f"program link failed: {log.decode(errors='replace')}")
    GL.glDeleteShader(v)
    GL.glDeleteShader(f)
    return prog


class Geometry:
    """One level's Menger mesh and merged per-cubie vertex buffer."""

    def __init__(self, renderer: "Renderer", params: MengerParams):
        self.renderer = renderer
        self.mesh = MengerMesh(params)
        self.vbo = GL.glGenBuffers(1)
        self._cubie_count = 0
        self._cube_id: int | None = None
        self._cache: list[tuple | None] = []
        self._allocate(0)

    def _allocate(self, cubie_count: int) -> None:
        self._cubie_count = cubie_count
        self.vertex_count = self.mesh.vertex_count
        self.total_vertices = cubie_count * self.vertex_count
        self.data = np.empty((self.total_vertices, _FLOATS), dtype=np.float32)
        self._sponge_colors = (
            np.asarray(self.renderer.colors["sponge"], dtype=np.float32)[None, :]
            * self.mesh.shade[:, None]
        )
        self._cache = [None] * cubie_count
        self._cube_id = None
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(
            GL.GL_ARRAY_BUFFER, max(4, self.data.nbytes), None, GL.GL_DYNAMIC_DRAW
        )

    def set_mesh(self, params: MengerParams) -> None:
        self.mesh = MengerMesh(params)
        self._allocate(0)

    def destroy(self) -> None:
        if self.vbo:
            GL.glDeleteBuffers(1, [self.vbo])
            self.vbo = 0

    def _block(self, cubie: Cubie, scale: float, spacing: float) -> np.ndarray:
        mesh = self.mesh
        rot = cubie.orient.astype(np.float64)
        offset = cubie.pos.astype(np.float64) * spacing
        pos = (mesh.positions @ rot.T) * scale + offset
        norm = mesh.normals @ rot.T
        colors = self._sponge_colors.copy()
        if mesh.exposed.any():
            colors[mesh.exposed] = cubie.stickers[mesh.face_idx[mesh.exposed]]

        block = np.empty((mesh.vertex_count, _FLOATS), dtype=np.float32)
        block[:, 0:3] = pos
        block[:, 3:6] = norm
        block[:, 6:9] = colors
        block[:, 9:12] = cubie.pos
        return block

    def sync_cube(self, cube, scale: float, spacing: float, hidden=None) -> None:
        if id(cube) != self._cube_id:
            if len(cube.cubies) != self._cubie_count:
                self._allocate(len(cube.cubies))
            else:
                self._cache = [None] * self._cubie_count
            self._cube_id = id(cube)
        if hidden is None:
            hidden_set: set[tuple[int, int, int]] = set()
        elif (
            isinstance(hidden, (tuple, list, np.ndarray))
            and len(hidden) == 3
            and np.isscalar(hidden[0])
        ):
            hidden_set = {tuple(int(v) for v in hidden)}
        else:
            hidden_set = {tuple(int(v) for v in p) for p in hidden}
        changed: list[tuple[int, np.ndarray]] = []
        for i, cubie in enumerate(cube.cubies):
            is_hidden = tuple(int(v) for v in cubie.pos) in hidden_set
            key = (tuple(int(v) for v in cubie.pos), cubie.orient.tobytes(), is_hidden)
            if key == self._cache[i]:
                continue
            if is_hidden:
                block = np.zeros((self.vertex_count, _FLOATS), dtype=np.float32)
            else:
                block = self._block(cubie, scale, spacing)
            self.data[i * self.vertex_count:(i + 1) * self.vertex_count] = block
            self._cache[i] = key
            changed.append((i, block))
        if not changed:
            return
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        if len(changed) > max(4, self._cubie_count // 2):
            GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, self.data.nbytes, self.data)
        else:
            for i, block in changed:
                GL.glBufferSubData(
                    GL.GL_ARRAY_BUFFER,
                    i * self.vertex_count * _STRIDE,
                    block.nbytes,
                    block,
                )


@dataclass
class LevelDraw:
    geometry: Geometry
    model: np.ndarray
    active: object | None = None
    selected_axis: int = 0
    selected_layer: float = NO_LAYER
    selected_cubie: np.ndarray | None = None
    dim: float = 0.0
    alpha: float = 1.0


class Renderer:
    def __init__(self, max_width: int, max_height: int, colors: dict):
        self.width = max_width
        self.height = max_height
        self.colors = colors
        self.ctx = GLContext(max_width, max_height)
        self.cube_program = _program(
            _VERTEX_SHADER,
            _FRAGMENT_SHADER,
            {"aPos": 0, "aNormal": 1, "aColor": 2, "aCoord": 3},
        )
        self.bg_program = _program(_BG_VERTEX, _BG_FRAGMENT, {"aPos": 0})
        self._init_uniforms()
        self._init_background()

    def create_geometry(self, params: MengerParams) -> Geometry:
        return Geometry(self, params)

    # ---------------------------------------------------------------- setup
    def _init_uniforms(self) -> None:
        p = self.cube_program
        self.u_viewproj = GL.glGetUniformLocation(p, "uViewProj")
        self.u_frame = GL.glGetUniformLocation(p, "uFrame")
        self.u_active_rot = GL.glGetUniformLocation(p, "uActiveRot")
        self.u_active_axis = GL.glGetUniformLocation(p, "uActiveAxis")
        self.u_active_layer = GL.glGetUniformLocation(p, "uActiveLayer")
        self.u_sel_axis = GL.glGetUniformLocation(p, "uSelAxis")
        self.u_sel_layer = GL.glGetUniformLocation(p, "uSelLayer")
        self.u_sel_cubie = GL.glGetUniformLocation(p, "uSelCubie")
        self.u_light = GL.glGetUniformLocation(p, "uLightDir")
        self.u_half = GL.glGetUniformLocation(p, "uHalf")
        self.u_glow = GL.glGetUniformLocation(p, "uGlow")
        self.u_dim = GL.glGetUniformLocation(p, "uDim")
        self.u_alpha = GL.glGetUniformLocation(p, "uAlpha")
        b = self.bg_program
        self.bg_top = GL.glGetUniformLocation(b, "uTop")
        self.bg_bottom = GL.glGetUniformLocation(b, "uBottom")
        self.bg_res = GL.glGetUniformLocation(b, "uRes")

    def _init_background(self) -> None:
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.bg_vbo = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.bg_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, quad.nbytes, quad, GL.GL_STATIC_DRAW)

    def close(self) -> None:
        self.ctx.close()

    # --------------------------------------------------------------- render
    def render(
        self,
        view_proj: np.ndarray,
        eye: np.ndarray,
        time_s: float,
        draws: list[LevelDraw],
        width: int | None = None,
        height: int | None = None,
    ) -> np.ndarray:
        w = min(width or self.width, self.width)
        h = min(height or self.height, self.height)
        GL.glViewport(0, 0, w, h)
        # The background quad covers every pixel, so only depth needs clearing.
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glDisable(GL.GL_DITHER)

        # background
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glUseProgram(self.bg_program)
        GL.glUniform3fv(self.bg_top, 1, np.array(self.colors["background_top"], dtype=np.float32))
        GL.glUniform3fv(self.bg_bottom, 1, np.array(self.colors["background_bottom"], dtype=np.float32))
        GL.glUniform2f(self.bg_res, float(w), float(h))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.bg_vbo)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))
        for loc in (1, 2, 3):
            GL.glDisableVertexAttribArray(loc)
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)

        # cube levels
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_BACK)
        GL.glFrontFace(GL.GL_CCW)
        GL.glUseProgram(self.cube_program)
        GL.glUniformMatrix4fv(self.u_viewproj, 1, GL.GL_TRUE, view_proj.astype(np.float32))

        light = np.array([0.45, 0.82, 0.60], dtype=np.float32)
        light /= np.linalg.norm(light)
        view = eye / max(float(np.linalg.norm(eye)), 1e-6)
        half = light + view
        half /= max(float(np.linalg.norm(half)), 1e-6)
        GL.glUniform3fv(self.u_light, 1, light)
        GL.glUniform3fv(self.u_half, 1, half.astype(np.float32))
        GL.glUniform1f(self.u_glow, 0.65 + 0.35 * np.sin(time_s * 4.0))
        identity = np.eye(4, dtype=np.float32)

        for draw in draws:
            geom = draw.geometry
            if geom.total_vertices == 0:
                continue
            translucent = draw.alpha < 0.999
            if translucent:
                GL.glEnable(GL.GL_BLEND)
                GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
                GL.glDepthMask(GL.GL_FALSE)
            else:
                GL.glDisable(GL.GL_BLEND)
                GL.glDepthMask(GL.GL_TRUE)
            GL.glUniform1f(self.u_alpha, float(draw.alpha))
            GL.glUniformMatrix4fv(
                self.u_frame, 1, GL.GL_TRUE, np.asarray(draw.model, dtype=np.float32)
            )
            active = draw.active
            if active is not None and abs(active.angle) > 1e-6:
                axis = np.zeros(3)
                axis[active.axis] = 1.0
                rot = rotation_axis_angle(axis, active.angle)
                GL.glUniformMatrix4fv(
                    self.u_active_rot, 1, GL.GL_TRUE, rot.astype(np.float32)
                )
                GL.glUniform3fv(self.u_active_axis, 1, axis.astype(np.float32))
                GL.glUniform1f(self.u_active_layer, float(active.layer))
            else:
                GL.glUniformMatrix4fv(self.u_active_rot, 1, GL.GL_TRUE, identity)
                GL.glUniform3fv(
                    self.u_active_axis, 1, np.array([0.0, 1.0, 0.0], np.float32)
                )
                GL.glUniform1f(self.u_active_layer, NO_LAYER)

            sel_axis = np.zeros(3)
            sel_axis[draw.selected_axis] = 1.0
            GL.glUniform3fv(self.u_sel_axis, 1, sel_axis.astype(np.float32))
            GL.glUniform1f(self.u_sel_layer, float(draw.selected_layer))
            cubie = NO_CUBIE if draw.selected_cubie is None else draw.selected_cubie
            GL.glUniform3fv(self.u_sel_cubie, 1, np.asarray(cubie, dtype=np.float32))
            GL.glUniform1f(self.u_dim, float(draw.dim))

            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, geom.vbo)
            for loc in range(4):
                GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, _STRIDE, ctypes.c_void_p(0))
            GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, _STRIDE, ctypes.c_void_p(12))
            GL.glVertexAttribPointer(2, 3, GL.GL_FLOAT, GL.GL_FALSE, _STRIDE, ctypes.c_void_p(24))
            GL.glVertexAttribPointer(3, 3, GL.GL_FLOAT, GL.GL_FALSE, _STRIDE, ctypes.c_void_p(36))
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, geom.total_vertices)

        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
        buf = np.empty((h, w, 3), dtype=np.uint8)
        GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, buf)
        return np.ascontiguousarray(buf[::-1])
