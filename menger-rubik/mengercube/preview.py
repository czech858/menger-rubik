"""Render a single frame to PNG (headless preview / smoke test).

Usage:
    python -m mengercube.preview --out preview.png --iterations 2
"""

from __future__ import annotations

import argparse

from PIL import Image

import numpy as np

from .camera import Camera
from .config import Config
from .cube import Cube
from .renderer import LevelDraw, Renderer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render one Menger Rubik frame to PNG")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="preview.png")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--divisions", type=int)
    ap.add_argument("--threshold", type=int)
    ap.add_argument("--gap", type=float)
    ap.add_argument("--yaw", type=float)
    ap.add_argument("--pitch", type=float)
    ap.add_argument("--distance", type=float)
    ap.add_argument("--scramble", type=int, default=0)
    ap.add_argument("--turns", default="", help="e.g. R U F'")
    args = ap.parse_args(argv)

    cfg = Config.load(args.config)
    m = cfg.section("menger")
    if args.iterations is not None:
        m["iterations"] = args.iterations
    if args.divisions is not None:
        m["divisions"] = args.divisions
    if args.threshold is not None:
        m["removal_threshold"] = args.threshold
    if args.gap is not None:
        m["gap"] = args.gap
    params = cfg.menger

    render_cfg = cfg.section("render")
    cube_cfg = cfg.section("cube")
    cam_cfg = cfg.section("camera")
    camera = Camera(
        yaw=args.yaw if args.yaw is not None else cam_cfg["yaw"],
        pitch=args.pitch if args.pitch is not None else cam_cfg["pitch"],
        distance=args.distance if args.distance is not None else cam_cfg["distance"],
        fov=cam_cfg["fov"],
    )

    cube = Cube(cfg.section("colors"))
    if args.scramble:
        cube.scramble(args.scramble)
    for token in args.turns.split():
        name = token[0].upper()
        quarter = -1 if "'" in token else (2 if "2" in token else 1)
        axis, layer = FACE_AXES[name]
        cube.turn(axis, layer, quarter)

    renderer = Renderer(
        max_width=args.width,
        max_height=args.height,
        colors=cfg.section("colors"),
    )
    geometry = renderer.create_geometry(params)
    try:
        geometry.sync_cube(
            cube,
            scale=cube_cfg["cubie_scale"],
            spacing=cube_cfg["cubie_spacing"],
        )
        aspect = args.width / args.height
        axis, layer = cube.face_layer("F")
        pixels = renderer.render(
            camera.view_proj(aspect),
            camera.eye(),
            0.0,
            [
                LevelDraw(
                    geometry=geometry,
                    model=np.eye(4),
                    selected_axis=axis,
                    selected_layer=float(layer),
                )
            ],
            width=args.width,
            height=args.height,
        )
    finally:
        geometry.destroy()
        renderer.close()

    Image.fromarray(pixels).save(args.out)
    print(f"wrote {args.out} ({pixels.shape[1]}x{pixels.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
