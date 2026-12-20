#!/usr/bin/env bash
# Cross-platform installer for Menger Rubik.
#
# It detects the system package manager, installs the dependencies it can,
# falls back to pip for the Python modules, and installs the app into a prefix
# (default: ~/.local for users, /usr/local for root) together with a desktop
# entry.  Run it from a checkout, or use --repo URL if git is available.
set -euo pipefail

APP_ID="menger-rubik"
VERSION="0.1.0"
REPO_URL="${MENGER_REPO_URL:-}"
PREFIX=""
DO_DEPS=1
DO_DESKTOP=1
CHECK_ONLY=0
SOFTWARE_GL=0

usage() {
    cat <<'EOF'
usage: ./install.sh [options]

  --prefix DIR      install under DIR (default: ~/.local, or /usr/local as root)
  --user            same as --prefix "$HOME/.local"
  --system          same as --prefix /usr/local
  --no-deps         do not touch system packages
  --no-desktop      do not install a desktop entry or icon
  --software-gl     make the desktop entry force software GL for Kitty
                    (needed when the GPU driver is older than OpenGL 3.1)
  --repo URL        clone the project with git if the source is not next to
                    this script (or set MENGER_REPO_URL)
  --check           only report what would be done
  -h, --help        show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) PREFIX="${2:?--prefix needs a directory}"; shift 2 ;;
        --user) PREFIX="$HOME/.local"; shift ;;
        --system) PREFIX="/usr/local"; shift ;;
        --no-deps) DO_DEPS=0; shift ;;
        --no-desktop) DO_DESKTOP=0; shift ;;
        --software-gl) SOFTWARE_GL=1; shift ;;
        --repo) REPO_URL="${2:?--repo needs a URL}"; shift 2 ;;
        --check) CHECK_ONLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- source tree
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
SOURCE_DIR="$SCRIPT_DIR"
TMP_SRC=""
if [[ ! -d "$SOURCE_DIR/mengercube" ]]; then
    if [[ -n "$REPO_URL" ]]; then
        command -v git >/dev/null || die "git is required to clone $REPO_URL"
        TMP_SRC="$(mktemp -d)"
        say "cloning $REPO_URL"
        git clone --depth 1 "$REPO_URL" "$TMP_SRC/src"
        SOURCE_DIR="$TMP_SRC/src"
    else
        die "no mengercube source next to this script; run from a checkout or pass --repo URL"
    fi
fi
cleanup() {
    if [[ -n "$TMP_SRC" ]]; then rm -rf "$TMP_SRC"; fi
    return 0
}
trap cleanup EXIT

# --------------------------------------------------------------------- prefix
if [[ -z "$PREFIX" ]]; then
    if [[ $EUID -eq 0 ]]; then PREFIX="/usr/local"; else PREFIX="$HOME/.local"; fi
fi
PREFIX="${PREFIX%/}"

SUDO=""
if [[ $EUID -ne 0 ]] && command -v sudo >/dev/null 2>&1; then SUDO="sudo"; fi
run_priv() { if [[ -n "$SUDO" ]]; then $SUDO "$@"; else "$@"; fi; }

# ------------------------------------------------------------------- platform
OS="$(uname -s)"
PM=""
if [[ "$OS" == "Darwin" ]]; then
    PM="brew"
elif command -v apt-get >/dev/null 2>&1; then PM="apt"
elif command -v dnf >/dev/null 2>&1; then PM="dnf"
elif command -v pacman >/dev/null 2>&1; then PM="pacman"
elif command -v zypper >/dev/null 2>&1; then PM="zypper"
elif command -v apk >/dev/null 2>&1; then PM="apk"
elif command -v brew >/dev/null 2>&1; then PM="brew"
fi

PYTHON=""
if command -v python3 >/dev/null 2>&1; then PYTHON="python3"
elif command -v python >/dev/null 2>&1; then PYTHON="python"
fi

BASE_PKGS=""
PY_PKGS=""
TERM_PKGS=""
case "$PM" in
    apt)
        BASE_PKGS="python3 python3-venv python3-pip fonts-dejavu-core libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri"
        PY_PKGS="python3-numpy python3-pil python3-opengl"
        TERM_PKGS="kitty" ;;
    dnf)
        BASE_PKGS="python3 python3-pip dejavu-sans-mono-fonts mesa-libEGL mesa-libGL mesa-dri-drivers"
        PY_PKGS="python3-numpy python3-pillow python3-pyopengl"
        TERM_PKGS="kitty" ;;
    pacman)
        BASE_PKGS="python python-pip ttf-dejavu mesa"
        PY_PKGS="python-numpy python-pillow python-opengl"
        TERM_PKGS="kitty" ;;
    zypper)
        BASE_PKGS="python3 python3-pip dejavu-fonts mesa-libEGL1 libGL1 Mesa-libGL-devel"
        PY_PKGS="python3-numpy python3-Pillow python3-opengl"
        TERM_PKGS="kitty" ;;
    apk)
        BASE_PKGS="python3 py3-pip font-dejavu mesa-egl mesa-gl"
        PY_PKGS="py3-numpy py3-pillow py3-opengl"
        TERM_PKGS="" ;;
    brew)
        BASE_PKGS="python"
        PY_PKGS="numpy pillow"
        TERM_PKGS="kitty" ;;
esac

pkg_install() {
    # $@ = package names
    [[ $# -eq 0 ]] && return 0
    case "$PM" in
        apt) run_priv apt-get install -y "$@" ;;
        dnf) run_priv dnf install -y "$@" ;;
        pacman) run_priv pacman -S --needed --noconfirm "$@" ;;
        zypper) run_priv zypper --non-interactive install "$@" ;;
        apk) run_priv apk add "$@" ;;
        brew) brew install "$@" ;;
        *) return 1 ;;
    esac
}

python_imports_ok() {
    [[ -n "$PYTHON" ]] && "$PYTHON" - <<'PY' >/dev/null 2>&1
import numpy, PIL, OpenGL
PY
}

pip_install_python_deps() {
    [[ -n "$PYTHON" ]] || return 0
    python_imports_ok && return 0
    "$PYTHON" -m pip --version >/dev/null 2>&1 \
        || "$PYTHON" -m ensurepip --user >/dev/null 2>&1 || true
    "$PYTHON" -m pip install --user PyOpenGL numpy Pillow 2>/dev/null \
        || "$PYTHON" -m pip install --user --break-system-packages PyOpenGL numpy Pillow \
        || warn "could not install the Python modules with pip"
}

# --------------------------------------------------------------------- report
say "Menger Rubik $VERSION installer"
say "  platform : $OS${PM:+ ($PM)}"
say "  prefix   : $PREFIX"
say "  python   : ${PYTHON:-not found}"

if [[ $CHECK_ONLY -eq 1 ]]; then
    if python_imports_ok; then
        say "  python modules: numpy, Pillow, PyOpenGL present"
    else
        say "  python modules: missing (would pip-install PyOpenGL numpy Pillow)"
    fi
    command -v kitty >/dev/null 2>&1 && say "  kitty   : present" || say "  kitty   : missing (needed for the desktop entry)"
    if [[ $DO_DEPS -eq 1 && -n "$PM" ]]; then
        say "  would install: $BASE_PKGS $PY_PKGS $TERM_PKGS"
    fi
    say "  would install app to $PREFIX/lib/$APP_ID and $PREFIX/bin/menger-rubik"
    exit 0
fi

# ------------------------------------------------------------------ dependencies
if [[ $DO_DEPS -eq 1 ]]; then
    if [[ -n "$PM" ]]; then
        say "installing system dependencies with $PM"
        # shellcheck disable=SC2086
        pkg_install $BASE_PKGS $PY_PKGS || warn "some packages failed to install"
        if [[ -n "$TERM_PKGS" ]]; then
            # shellcheck disable=SC2086
            pkg_install $TERM_PKGS || warn "could not install kitty; use a kitty-compatible terminal"
        fi
    else
        warn "no known package manager found; skipping system packages"
    fi
    pip_install_python_deps
else
    say "skipping dependency installation (--no-deps)"
fi

[[ -n "$PYTHON" ]] || die "python3 is required"
python_imports_ok || warn "PyOpenGL/numpy/Pillow may be missing; the game may not start"

# -------------------------------------------------------------------- payload
APP_LIB="$PREFIX/lib/$APP_ID"
BIN_DIR="$PREFIX/bin"
say "installing to $PREFIX"
run_priv mkdir -p "$APP_LIB" "$BIN_DIR"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"; cleanup' EXIT
cp -r "$SOURCE_DIR/mengercube" "$STAGE/mengercube"
find "$STAGE" -name __pycache__ -type d -prune -exec rm -rf {} +
run_priv rm -rf "$APP_LIB/mengercube"
run_priv cp -r "$STAGE/mengercube" "$APP_LIB/"

cat > "$STAGE/menger-rubik" <<EOF
#!/bin/sh
PYTHONPATH="$APP_LIB\${PYTHONPATH:+:\$PYTHONPATH}" exec $PYTHON -m mengercube "\$@"
EOF
chmod 755 "$STAGE/menger-rubik"
run_priv install -m 755 "$STAGE/menger-rubik" "$BIN_DIR/menger-rubik"

# --------------------------------------------------------------- desktop entry
if [[ $DO_DESKTOP -eq 1 ]]; then
    DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
    if [[ $EUID -eq 0 ]]; then
        APPS_DIR="/usr/share/applications"
        ICON_DIR="/usr/share/icons/hicolor/256x256/apps"
    else
        APPS_DIR="$DATA_HOME/applications"
        ICON_DIR="$DATA_HOME/icons/hicolor/256x256/apps"
    fi
    run_priv mkdir -p "$APPS_DIR" "$ICON_DIR"
    run_priv install -m 644 "$SOURCE_DIR/docs/icon.png" "$ICON_DIR/menger-rubik.png"

    EXEC_LINE="kitty --class menger-rubik -e $BIN_DIR/menger-rubik"
    if [[ $SOFTWARE_GL -eq 1 ]]; then
        EXEC_LINE="env LIBGL_ALWAYS_SOFTWARE=1 kitty --class menger-rubik -e env -u LIBGL_ALWAYS_SOFTWARE $BIN_DIR/menger-rubik"
    fi
    cat > "$STAGE/menger-rubik.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Menger Rubik
GenericName=Fractal Rubik's Cube
Comment=Rubik's cube built from iterated Menger sponges, rendered in Kitty
Exec=$EXEC_LINE
Icon=menger-rubik
Terminal=false
Categories=Game;LogicGame;
Keywords=rubik;menger;fractal;sponge;3d;opengl;
StartupNotify=true
EOF
    run_priv install -m 644 "$STAGE/menger-rubik.desktop" "$APPS_DIR/menger-rubik.desktop"
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
    say "desktop entry: $APPS_DIR/menger-rubik.desktop"
fi

say "done. run: $BIN_DIR/menger-rubik"
if ! command -v kitty >/dev/null 2>&1; then
    warn "kitty was not found; install a terminal with Kitty graphics support"
fi
