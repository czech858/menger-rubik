"""Kitty terminal graphics protocol encoder."""

from __future__ import annotations

import base64
import zlib
from typing import BinaryIO

import numpy as np

CHUNK = 3072


class KittyGraphics:
    """Streams RGB frames to a Kitty terminal.

    Two image ids are alternated so the new frame can be placed before the
    old one is deleted, which avoids a blank flicker between frames.
    """

    def __init__(self, out: BinaryIO):
        self.out = out
        self.ids = (1, 2)
        self.slot = 0
        self.have_image = False

    def _write(self, sequence: str) -> None:
        self.out.write(sequence.encode("ascii"))

    def send_rgb(self, rgb: np.ndarray, cols: int, rows: int) -> None:
        h, w, _ = rgb.shape
        payload = base64.b64encode(zlib.compress(rgb.tobytes(), 1)).decode("ascii")
        image_id = self.ids[self.slot]
        prev_id = self.ids[1 - self.slot] if self.have_image else None

        # Cursor home; C=1 keeps the cursor from moving past the image.
        self._write("\x1b[H")
        chunks = [payload[i:i + CHUNK] for i in range(0, len(payload), CHUNK)]
        control = (
            f"a=T,f=24,s={w},v={h},o=z,c={cols},r={rows},"
            f"i={image_id},p=1,C=1,q=2"
        )
        for idx, chunk in enumerate(chunks):
            more = 1 if idx < len(chunks) - 1 else 0
            if idx == 0:
                self._write(f"\x1b_G{control},m={more};{chunk}\x1b\\")
            else:
                self._write(f"\x1b_Gm={more};{chunk}\x1b\\")
        if prev_id is not None:
            self._write(f"\x1b_Ga=d,d=i,i={prev_id},q=2\x1b\\")
        self.out.flush()
        self.have_image = True
        self.slot = 1 - self.slot

    def clear(self) -> None:
        self._write("\x1b_Ga=d,d=A,q=2\x1b\\")
        self.out.flush()
        self.have_image = False

    def hide_cursor(self) -> None:
        self._write("\x1b[?25l")

    def show_cursor(self) -> None:
        self._write("\x1b[?25h")
