"""Pillow-drawn HUD on top of the OpenGL frame."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import MengerParams, kept_cells

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

FACE_COLORS = {
    "U": (238, 238, 232),
    "D": (245, 208, 20),
    "L": (245, 112, 18),
    "R": (220, 38, 30),
    "F": (32, 178, 78),
    "B": (30, 92, 225),
}

TEXT = (232, 238, 244)
DIM = (150, 162, 174)
ACCENT = (255, 198, 86)
WARN = (255, 110, 96)
PANEL_FILL = (8, 12, 17)
PANEL_EDGE = (78, 94, 110)
ROW_FILL = (46, 38, 18)
ROW_EDGE = (168, 134, 58)


@dataclass
class HudState:
    params: MengerParams
    selected_face: str = "F"
    moves: int = 0
    elapsed: float = 0.0
    solved: bool = False
    panel: str | None = None
    field_index: int = 0
    message: str = ""
    message_until: float = 0.0
    now: float = 0.0
    depth: int = 0
    max_depth: int = 0
    breadcrumb: str = ""
    selected: str = ""
    can_enter: bool = False


@lru_cache(maxsize=32)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size)


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class Hud:
    CACHE_LIMIT = 1024

    def __init__(self) -> None:
        self.field_labels = [
            ("iterations  k", "int"),
            ("divisions   n", "int"),
            ("threshold   t", "int"),
            ("gap         g", "float"),
        ]
        self._cache: dict[tuple, tuple[Image.Image, tuple[int, int, int, int]]] = {}

    def field_value(self, params: MengerParams, index: int) -> str:
        return [
            str(params.iterations),
            str(params.divisions),
            str(params.removal_threshold),
            f"{params.gap:.2f}",
        ][index]

    # ------------------------------------------------------------------ text
    def _text(self, img: Image.Image, xy, text: str, font, fill, shadow: bool = True) -> None:
        if shadow:
            self._text(img, (xy[0] + 1, xy[1] + 1), text, font, (0, 0, 0), shadow=False)
        key = (text, font.path, font.size, fill)
        cached = self._cache.get(key)
        if cached is None:
            bbox = font.getbbox(text)
            w = max(1, bbox[2] - bbox[0])
            h = max(1, bbox[3] - bbox[1])
            glyphs = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(glyphs).text(
                (-bbox[0], -bbox[1]), text, font=font, fill=(*fill, 255)
            )
            cached = (glyphs, bbox)
            if len(self._cache) >= self.CACHE_LIMIT:
                self._cache.clear()
            self._cache[key] = cached
        glyphs, bbox = cached
        img.paste(glyphs, (int(xy[0] + bbox[0]), int(xy[1] + bbox[1])), glyphs)

    # ------------------------------------------------------------------ draw
    def draw(self, pixels: np.ndarray, state: HudState) -> np.ndarray:
        img = Image.fromarray(pixels)
        d = ImageDraw.Draw(img)
        W, H = img.size
        fs = max(10, round(H / 46))
        small = max(9, round(fs * 0.82))
        f = _font(fs)
        fb = _font(fs, bold=True)
        fsmall = _font(small)
        ftitle = _font(round(fs * 1.45), bold=True)
        pad = max(8, round(H * 0.022))

        # --- top-left title ------------------------------------------------
        self._text(img, (pad, pad), "MENGER RUBIK", ftitle, TEXT)
        self._text(
            img,
            (pad + 2, pad + round(fs * 1.8)),
            f"fractal cubies  {state.params.label()}",
            fsmall,
            DIM,
        )
        level_line = f"level {state.depth + 1}/{state.max_depth + 1}"
        if state.breadcrumb:
            level_line += "  " + state.breadcrumb
        self._text(img, (pad + 2, pad + round(fs * 3.0)), level_line, fsmall, DIM)
        if state.selected:
            sel = f"picked {state.selected}"
            if state.can_enter:
                sel += "   ENTER to enter"
            self._text(img, (pad + 2, pad + round(fs * 4.05)), sel, fsmall, ACCENT)

        # --- top-right stats ----------------------------------------------
        face = state.selected_face
        badge_w = round(fs * 3.1)
        badge_h = round(fs * 1.9)
        bx = W - pad - badge_w
        by = pad
        d.rounded_rectangle(
            [bx, by, bx + badge_w, by + badge_h],
            radius=round(fs * 0.4),
            fill=FACE_COLORS[face],
            outline=(235, 235, 235),
        )
        fw = d.textlength(face, font=fb)
        d.text(
            (bx + (badge_w - fw) / 2, by + round(fs * 0.22)),
            face,
            font=fb,
            fill=(10, 12, 14),
        )
        stats = f"moves {state.moves:3d}   {_clock(state.elapsed)}"
        sw = d.textlength(stats, font=f)
        self._text(img, (bx - sw - pad, by + round(fs * 0.35)), stats, f, TEXT)

        # --- bottom hints --------------------------------------------------
        hint1 = "ARROWS turn/select  1-6 face  ENTER in  ESC up  TAB params  H help"
        hint2 = "DRAG swivel/orbit  WHEEL zoom  S/SHIFT+S scramble  R reset  Z undo  Q quit"
        y2 = H - pad - small - 5
        y1 = y2 - small - 6
        self._text(img, (pad, y1), hint1, fsmall, DIM)
        self._text(img, (pad, y2), hint2, fsmall, DIM)

        # --- message toast -------------------------------------------------
        if state.message and state.now < state.message_until:
            tw = min(d.textlength(state.message, font=f), W - 4 * pad)
            x0 = (W - tw) / 2 - pad
            y0 = y1 - fs * 1.9
            d.rounded_rectangle(
                [x0, y0, x0 + tw + 2 * pad, y0 + fs * 1.7],
                radius=fs * 0.5,
                fill=(0, 0, 0),
                outline=PANEL_EDGE,
            )
            self._text(img, (x0 + pad, y0 + fs * 0.28), state.message, f, ACCENT)

        # --- solved banner --------------------------------------------------
        if state.solved:
            title = "SOLVED"
            sub = f"{state.moves} moves  ·  {_clock(state.elapsed)}"
            fbig = _font(round(fs * 2.3), bold=True)
            tw = max(d.textlength(title, font=fbig), d.textlength(sub, font=f))
            bw, bh = tw + pad * 4, fs * 5
            x0, y0 = (W - bw) / 2, (H - bh) / 2
            d.rounded_rectangle(
                [x0, y0, x0 + bw, y0 + bh],
                radius=fs,
                fill=(6, 10, 14),
                outline=ACCENT,
                width=2,
            )
            tw1 = d.textlength(title, font=fbig)
            d.text((x0 + (bw - tw1) / 2, y0 + fs * 0.7), title, font=fbig, fill=ACCENT)
            tw2 = d.textlength(sub, font=f)
            d.text((x0 + (bw - tw2) / 2, y0 + fs * 3.0), sub, font=f, fill=TEXT)

        # --- panels ----------------------------------------------------------
        if state.panel == "params":
            self._draw_params(img, d, W, H, pad, fs, f, fb, fsmall, state)
        elif state.panel == "help":
            self._draw_help(img, d, W, H, pad, fs, fb, fsmall)

        return np.asarray(img)

    # ------------------------------------------------------------------ bits
    def _draw_params(self, img, d, W, H, pad, fs, f, fb, fsmall, state: HudState) -> None:
        params = state.params
        pw = min(W - 2 * pad, max(round(W * 0.48), round(fs * 26)))
        x0 = W - pad - pw
        y0 = pad + round(fs * 3.4)
        y1 = H - pad - round(fs * 3.2)
        d.rounded_rectangle(
            [x0, y0, x0 + pw, y1], radius=fs, fill=PANEL_FILL, outline=PANEL_EDGE, width=2
        )
        x = x0 + pad
        y = y0 + pad
        self._text(img, (x, y), "MENGER DEFINITION", fb, ACCENT)
        y += round(fs * 1.9)
        self._text(img, (x, y), "M[k+1] = M[k] ∩ ⋃ cell(c)", fsmall, TEXT)
        y += round(fs * 1.25)
        self._text(img, (x, y), "K = { c ∈ n³ : #center(c) < t }", fsmall, TEXT)
        y += round(fs * 1.25)
        kept = kept_cells(params.divisions, params.removal_threshold)
        total = params.divisions ** 3
        self._text(
            img,
            (x, y),
            f"kept {kept}/{total} per step  ·  {params.cubes_per_cubie} cubes/cubie",
            fsmall,
            DIM,
        )
        y += round(fs * 2.2)
        d.line([x, y, x + pw - 2 * pad, y], fill=PANEL_EDGE, width=1)
        y += pad

        for i, (label, _kind) in enumerate(self.field_labels):
            row_h = round(fs * 2.0)
            selected = i == state.field_index
            if selected:
                d.rounded_rectangle(
                    [x - 4, y - 3, x + pw - 2 * pad + 4, y + row_h - 8],
                    radius=fs * 0.35,
                    fill=ROW_FILL,
                    outline=ROW_EDGE,
                )
            self._text(img, (x + 2, y), label, f, ACCENT if selected else TEXT)
            val = self.field_value(params, i)
            vw = d.textlength(val, font=fb)
            self._text(img, (x + pw - 2 * pad - vw - 2, y), val, fb, TEXT)
            y += row_h

        y += pad
        d.line([x, y, x + pw - 2 * pad, y], fill=PANEL_EDGE, width=1)
        y += pad
        self._text(img, (x, y), "UP/DOWN field   LEFT/RIGHT change", fsmall, DIM)
        y += round(fs * 1.3)
        self._text(img, (x, y), "TAB close   k/n/t changes return to top", fsmall, DIM)
        if params.too_large():
            y += round(fs * 1.3)
            self._text(img, (x, y), "too large - reduce k or n", fsmall, WARN)

    def _draw_help(self, img, d, W, H, pad, fs, fb, fsmall) -> None:
        lines = [
            ("ARROW KEYS", "LEFT/RIGHT turn selected face, UP/DOWN choose face"),
            ("1-6", "select U D L R F B directly"),
            ("SHIFT + ARROW", "turn the other direction"),
            ("ENTER", "descend into the picked cubie"),
            ("ESC / BACKSPACE", "go up one level"),
            ("MOUSE DRAG", "on the cube: swivel that layer"),
            ("", "on the background: orbit the camera"),
            ("MOUSE WHEEL", "zoom in / out"),
            ("CLICK", "pick a cubie and its face"),
            ("S / SPACE", "scramble this level"),
            ("SHIFT+S", "scramble every level in the stack"),
            ("R", "reset this level"),
            ("Z", "undo last turn"),
            ("TAB", "Menger parameter editor"),
            ("+ / -", "quickly change iteration depth"),
            ("H", "close this help"),
            ("Q / CTRL-C", "quit"),
        ]
        pw = min(W - 2 * pad, round(fs * 44))
        ph = min(H - 2 * pad, round(fs * (len(lines) * 1.55 + 4.2)))
        x0, y0 = (W - pw) / 2, (H - ph) / 2
        d.rounded_rectangle(
            [x0, y0, x0 + pw, y0 + ph], radius=fs, fill=PANEL_FILL, outline=PANEL_EDGE, width=2
        )
        x, y = x0 + pad * 1.4, y0 + pad
        self._text(img, (x, y), "CONTROLS", fb, ACCENT)
        y += round(fs * 2.1)
        for key, desc in lines:
            if key:
                self._text(img, (x, y), key, fsmall, ACCENT)
            self._text(img, (x + round(fs * 11.5), y), desc, fsmall, TEXT)
            y += round(fs * 1.5)
