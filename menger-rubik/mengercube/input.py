"""Terminal raw mode and escape-sequence input parsing."""

from __future__ import annotations

import fcntl
import os
import struct
import termios
import tty
from dataclasses import dataclass


@dataclass(frozen=True)
class Key:
    name: str
    shift: bool = False
    ctrl: bool = False
    alt: bool = False


@dataclass(frozen=True)
class Mouse:
    x: int          # 0-based terminal cell
    y: int
    button: int     # 0 left, 1 middle, 2 right, 3 none
    action: str     # press | release | motion
    wheel: int = 0  # +1 up, -1 down
    shift: bool = False
    ctrl: bool = False
    alt: bool = False


Event = Key | Mouse

_ARROWS = {"A": "up", "B": "down", "C": "right", "D": "left"}


class InputParser:
    def __init__(self) -> None:
        self.buf = bytearray()

    def pending_escape(self) -> bool:
        """True when the buffer is exactly one ESC, waiting to be resolved."""
        return self.buf == bytearray(b"\x1b")

    def take_escape(self) -> Key:
        self.buf.clear()
        return Key("escape")

    def feed(self, data: bytes) -> list[Event]:
        self.buf.extend(data)
        events: list[Event] = []
        while self.buf:
            used, event = self._parse_one()
            if used == 0:
                break
            del self.buf[:used]
            if event is not None:
                events.append(event)
        return events

    def _parse_one(self) -> tuple[int, Event | None]:
        b = self.buf
        first = b[0]

        if first == 0x1B:
            if len(b) < 2:
                return 0, None
            second = b[1]
            if second == ord("["):
                for i in range(2, len(b)):
                    if 0x40 <= b[i] <= 0x7E:
                        body = bytes(b[2:i])
                        final = chr(b[i])
                        return i + 1, self._csi(body, final)
                return 0, None
            if second == ord("O"):
                if len(b) < 3:
                    return 0, None
                final = chr(b[2])
                if final in _ARROWS:
                    return 3, Key(_ARROWS[final])
                return 3, None
            # Alt + character
            if second < 0x80:
                return 2, Key(chr(second), alt=True)
            return 2, None

        if first == 0x03:
            return 1, Key("c", ctrl=True)
        if first == 0x09:
            return 1, Key("tab")
        if first in (0x0A, 0x0D):
            return 1, Key("enter")
        if first in (0x08, 0x7F):
            return 1, Key("backspace")
        if first < 0x20:
            return 1, None
        if first < 0x80:
            return 1, Key(chr(first))

        # Multi-byte UTF-8: consume when complete, otherwise wait.
        if first & 0xE0 == 0xC0:
            need = 2
        elif first & 0xF0 == 0xE0:
            need = 3
        elif first & 0xF8 == 0xF0:
            need = 4
        else:
            return 1, None
        if len(b) < need:
            return 0, None
        try:
            ch = bytes(b[:need]).decode("utf-8")
        except UnicodeDecodeError:
            return 1, None
        return need, Key(ch)

    def _csi(self, body: bytes, final: str) -> Event | None:
        if body.startswith(b"<") and final in ("M", "m"):
            return self._sgr_mouse(body[1:], final)
        if final in _ARROWS:
            parts = body.split(b";") if body else []
            mod = 1
            if len(parts) >= 2:
                try:
                    mod = int(parts[1])
                except ValueError:
                    mod = 1
            bits = mod - 1
            return Key(
                _ARROWS[final],
                shift=bool(bits & 1),
                alt=bool(bits & 2),
                ctrl=bool(bits & 4),
            )
        return None

    def _sgr_mouse(self, body: bytes, final: str) -> Mouse | None:
        try:
            code, x, y = (int(part) for part in body.split(b";"))
        except ValueError:
            return None
        button = code & 3
        shift = bool(code & 4)
        alt = bool(code & 8)
        ctrl = bool(code & 16)
        wheel = 0
        if code & 64:
            wheel = 1 if button == 0 else -1
            action = "press"
        elif code & 32:
            action = "motion"
        elif final == "m":
            action = "release"
        else:
            action = "press"
        return Mouse(
            x=max(0, x - 1),
            y=max(0, y - 1),
            button=button,
            action=action,
            wheel=wheel,
            shift=shift,
            ctrl=ctrl,
            alt=alt,
        )


def terminal_size(fd: int = 1) -> tuple[int, int, int, int]:
    """Return (cols, rows, xpixels, ypixels)."""
    try:
        data = fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\0" * 8)
        rows, cols, xpix, ypix = struct.unpack("HHHH", data)
        return cols, rows, xpix, ypix
    except OSError:
        return 80, 24, 0, 0


class Terminal:
    """Context manager: raw mode, alternate screen, mouse reporting."""

    def __init__(self, in_fd: int = 0, out_fd: int = 1):
        self.in_fd = in_fd
        self.out_fd = out_fd
        self.saved = None

    def _out(self, text: str) -> None:
        os.write(self.out_fd, text.encode("ascii", errors="ignore"))

    def __enter__(self) -> "Terminal":
        self.saved = termios.tcgetattr(self.in_fd)
        tty.setraw(self.in_fd)
        self._out(
            "\x1b[?1049h"      # alternate screen
            "\x1b[2J\x1b[H"    # clear
            "\x1b[?25l"        # hide cursor
            "\x1b[?1000h"      # button events
            "\x1b[?1002h"      # button-motion events
            "\x1b[?1006h"      # SGR mouse encoding
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._out(
            "\x1b_Ga=d,d=A,q=2\x1b\\"
            "\x1b[?1006l"
            "\x1b[?1002l"
            "\x1b[?1000l"
            "\x1b[?25h"
            "\x1b[?1049l"
        )
        if self.saved is not None:
            termios.tcsetattr(self.in_fd, termios.TCSADRAIN, self.saved)
