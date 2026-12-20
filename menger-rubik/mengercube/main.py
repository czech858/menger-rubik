"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import sys

from .config import MAX_MENGER_CUBES, Config
from .game import Game


def _default_config_path() -> str:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
        os.path.expanduser("~"), ".config"
    )
    return os.path.join(base, "menger-rubik", "config.json")


def _kitty_available() -> bool:
    return (
        bool(os.environ.get("KITTY_WINDOW_ID"))
        or bool(os.environ.get("KITTY_PID"))
        or "kitty" in os.environ.get("TERM", "")
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="mengercube",
        description="A Menger-sponge Rubik's cube, rendered with OpenGL in Kitty.",
    )
    ap.add_argument(
        "--config",
        default=_default_config_path(),
        help="config file (default $XDG_CONFIG_HOME/menger-rubik/config.json)",
    )
    ap.add_argument("--png", metavar="PATH", help="render one frame to PNG and exit")
    ap.add_argument("--cols", type=int, default=160, help="terminal columns for --png")
    ap.add_argument("--rows", type=int, default=50, help="terminal rows for --png")
    ap.add_argument("--scramble", type=int, default=0, help="scramble N turns for --png")
    ap.add_argument("--turns", default="", help="apply notation turns for --png, e.g. \"R U F'\"")
    ap.add_argument("--panel", choices=["params", "help"], help="open a panel for --png")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--divisions", type=int)
    ap.add_argument("--threshold", type=int)
    ap.add_argument("--gap", type=float)
    ap.add_argument("--force", action="store_true", help="run even if Kitty is not detected")
    args = ap.parse_args(argv)

    cfg = Config.load(args.config)
    menger = cfg.section("menger")
    if args.iterations is not None:
        menger["iterations"] = args.iterations
    if args.divisions is not None:
        menger["divisions"] = args.divisions
    if args.threshold is not None:
        menger["removal_threshold"] = args.threshold
    if args.gap is not None:
        menger["gap"] = args.gap

    params = cfg.menger
    if params.too_large():
        print(
            f"Menger parameters are too large: {params.cubes_per_cubie} cubes per "
            f"cubie (limit {MAX_MENGER_CUBES}). Lower iterations/divisions in "
            f"{args.config}.",
            file=sys.stderr,
        )
        return 2

    if args.png:
        try:
            game = Game(cfg, force=True)
        except (ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        game.snapshot(
            args.png,
            cols=args.cols,
            rows=args.rows,
            scramble=args.scramble,
            turns=args.turns,
            panel=args.panel,
        )
        print(f"wrote {args.png}")
        return 0

    if not args.force and not _kitty_available():
        print(
            "This game draws through Kitty's graphics protocol.\n"
            "Run it inside Kitty, or pass --force if your terminal supports it.",
            file=sys.stderr,
        )
        return 1

    try:
        game = Game(cfg, force=args.force)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        return game.run()
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
