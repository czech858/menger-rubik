# Menger Rubik

A Rubik's cube whose 26 cubies are generalized **Menger sponges**, rendered with
OpenGL and displayed inside the **Kitty** terminal through its graphics
protocol. The fractal's formal definition is editable live: change the
iteration depth, subdivision, removal threshold or gap and the whole puzzle
rebuilds.

![Menger Rubik](docs/preview.png)

## Requirements

- Linux with EGL + OpenGL 2.1 or newer (Mesa software or hardware drivers)
- Kitty terminal (any terminal supporting the Kitty graphics protocol works;
  run with `--force` if detection fails)
- Python 3.10+
- `PyOpenGL` (Debian: `python3-opengl`), `numpy`, `Pillow`
- DejaVu Sans Mono (`fonts-dejavu-core`)

On Debian/Raspberry Pi OS:

```bash
sudo apt install python3-venv python3-numpy python3-pil fonts-dejavu-core libegl1 libgl1
```

## Setup and run

```bash
./scripts/setup.sh     # creates .venv and installs PyOpenGL
./menger-rubik        # executable launcher (play.sh is equivalent)
```

### Debian package

```bash
./packaging/build-deb.sh
sudo apt install ./dist/menger-rubik_0.1.0_all.deb
```

This installs `/usr/games/menger-rubik`, the `mengercube` Python package, a
menu entry, the icon and a man page. Remove it with
`sudo apt remove menger-rubik`.

### Any platform

`install.sh` detects apt, dnf, pacman, zypper, apk or Homebrew, installs the
dependencies it can, falls back to pip for the Python modules, and installs
the app into a prefix together with a desktop entry.

```bash
./install.sh --check          # report what would happen
./install.sh                  # ~/.local, or /usr/local as root
./install.sh --prefix /opt/menger-rubik --software-gl
```

Useful options: `--no-deps`, `--no-desktop`, `--repo URL` (clone with git if
the source is not next to the script).  Linux and macOS/Homebrew are the
supported platforms; Windows is only supported through WSL.

The installed app keeps its settings in
`$XDG_CONFIG_HOME/menger-rubik/config.json`.  The development launchers use
the checkout's `config.json`.

Render a single frame without a terminal:

```bash
.venv/bin/python -m mengercube --png shot.png --cols 160 --rows 50 \
    --iterations 2 --scramble 10
```

## Controls

| Input | Action |
| --- | --- |
| `UP` / `DOWN` | choose the selected face |
| `LEFT` / `RIGHT` | turn the selected face (hold `Shift` to reverse) |
| `1`-`6` (or shifted `U D L R F B`) | select a face directly |
| `ENTER` | descend into the picked cubie |
| `ESC` / `BACKSPACE` | go up one level |
| Drag on the cube | swivel the grabbed layer (any layer of the level) |
| Drag on the background | orbit the camera |
| Mouse wheel | zoom |
| Click | select the face under the pointer |
| `S` / `Space` | scramble the focused level |
| `Shift+S` | scramble every level in the nested stack |
| `R` | reset the focused level |
| `Z` | undo |
| `TAB` | Menger parameter editor |
| `+` / `-` | change iteration depth quickly |
| `H` | help |
| `Q` / `Ctrl-C` | quit |

In the parameter editor use `UP`/`DOWN` to choose a field and `LEFT`/`RIGHT` to
change it. Changes apply immediately and are written back to `config.json`.

## The sponge

Let `C_n = { i : (i + 1/2) / n in (1/3, 2/3) }` be the middle band of an
`n x n x n` subdivision and `t` the removal threshold. One step keeps

```
K = { c = (i, j, k) : #{ axes with c_axis in C_n } < t }
M[k+1] = M[k] ∩ ⋃ { cell(c) : c in K }
```

`n=3, t=2` is the classic Menger sponge (20 of 27 cells survive). Every cubie of
the Rubik's cube is `M[k]`, and all four variables are exposed:

| Variable | Config key | Range |
| --- | --- | --- |
| iterations `k` | `menger.iterations` | 0-4 |
| divisions `n` | `menger.divisions` | odd, 3-11 |
| threshold `t` | `menger.removal_threshold` | 1-3 |
| gap `g` | `menger.gap` | 0.0-0.45 |

The gap is a visual parameter: it shrinks each child cube inside its cell so
the recursive structure is visible. `MAX_MENGER_CUBES` in `mengercube/config.py`
caps the mesh size (default 3000 subcubes per cubie) to bound memory and
render time; raise it on a bigger machine.

## Recursive levels

The puzzle is a hierarchy. Level 0 is the classic 3x3x3 cube whose 26 cubies
are `M[k]` sponges. Click a cubie and press `ENTER` to descend: the next level
is an `n x n x n` grid containing exactly the cells kept by the Menger rule,
and each occupied cell is again a sponge one iteration shallower. You can
descend `k` times, until the cubies are solid cubes.

Every level in the stack stays rendered in its true nested position. The
ancestors are drawn as translucent ghosts and the focused level is drawn
opaque on top, so the selected sub-cube can be inspected from any angle. The
camera turns to look at the entered cubie from outside and slides into it;
`ESC`/`BACKSPACE` restores the previous view.

Each level keeps its own puzzle state, timer and move count. Leaving a level
keeps it drawn inside its parent (the four most recent levels) so alterations
stay visible, and caches its state and camera view; returning restores it.
Because the identity is the cubie's home-coordinate lineage, the state also
survives turns of the enclosing cube. Child sticker colours are inherited
from the parent cubie where it has stickers, and the remaining faces use the
full six-colour palette, so every level is a complete puzzle. Changing `k`,
`n` or `t` returns to the top level and clears the caches.

`S` scrambles the focused level; `Shift+S` scrambles every level currently in
the stack, which gives a fully mixed hierarchy in one keystroke.

`MAX_MENGER_CUBES`, `MAX_LEVEL_CUBES` and `MAX_LEVEL_VERTICES` in
`mengercube/config.py` bound mesh size and memory. The default settings allow
descending three levels; deeper iterations are available but the top level's
vertex buffer grows quickly.

## How it works

- **Display** - an EGL surfaceless OpenGL context renders into a pbuffer.
  Pixels are read back, zlib-compressed, base64-encoded and sent as Kitty
  graphics-protocol escape sequences. Two image ids alternate so a new frame
  is in place before the old one is deleted.
- **Geometry** - every cubie of a level shares one Menger mesh, and they are
  baked into a single interleaved VBO: position, normal, base colour and grid
  coordinate. Each level is one draw call. A turn is applied in the vertex
  shader by rotating only vertices whose coordinate lies in the active layer,
  so animating never touches the vertex buffer. A level frame matrix carries
  the accumulated orientation of nested cubes; ancestor levels are drawn with
  alpha blending and no depth writes, then the focused level is drawn opaque.
- **Puzzle state** - cubies keep integer grid positions and a 3x3 integer
  orientation matrix. Sticker colours live on the cubie's local faces, so they
  move correctly with every turn. Solved detection checks that each world face
  is uniform, rather than requiring identity orientations.
- **Input** - the terminal is put in raw mode and parses arrow keys, modifier
  arrows and SGR mouse reports. Mouse picking ray-casts against the cube's
  bounding box.
- **HUD** - Pillow draws the overlay; rendered strings are cached so the
  per-frame cost stays low.

## Performance notes

This was tuned on a very slow Mali450 / panfrost GPU. Readback and fill rate
dominate, so the default render cap is `512x384`. If your machine is faster,
raise `render.max_width` / `render.max_height` (960x720 looks great) and
`render.supersample` in `config.json`. If it is slower, lower them, or reduce
`render.fps`.

Kitty itself needs OpenGL 3.1+, which some older GPUs do not expose. In that
case launch Kitty with software GL:

```bash
LIBGL_ALWAYS_SOFTWARE=1 kitty
```

and, if you want the game to keep using the GPU instead of llvmpipe:

```bash
env -u LIBGL_ALWAYS_SOFTWARE ./play.sh
```

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Covers the Menger counts and mesh, cube group moves and undo, input escape
parsing, Kitty protocol chunking, HUD rendering and an OpenGL render smoke test.
