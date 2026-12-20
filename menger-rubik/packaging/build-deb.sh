#!/usr/bin/env bash
# Build a binary Debian package without debhelper: stage a root tree and
# hand it to dpkg-deb.  Output: dist/menger-rubik_<version>_all.deb
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="$(python3 -c 'import mengercube; print(mengercube.__version__)')"
PKG="menger-rubik"
ARCH="all"
ROOT="build/deb-root"
OUT="dist/${PKG}_${VERSION}_${ARCH}.deb"

rm -rf "$ROOT"
mkdir -p "$ROOT/DEBIAN"

# ---- payload ---------------------------------------------------------------
install -Dm755 packaging/menger-rubik "$ROOT/usr/games/menger-rubik"

mkdir -p "$ROOT/usr/lib/python3/dist-packages/mengercube"
cp mengercube/*.py "$ROOT/usr/lib/python3/dist-packages/mengercube/"
chmod 644 "$ROOT"/usr/lib/python3/dist-packages/mengercube/*.py

install -Dm644 packaging/menger-rubik.desktop \
    "$ROOT/usr/share/applications/menger-rubik.desktop"
install -Dm644 docs/icon.png \
    "$ROOT/usr/share/icons/hicolor/256x256/apps/menger-rubik.png"
install -Dm644 README.md "$ROOT/usr/share/doc/menger-rubik/README.md"
install -Dm644 LICENSE "$ROOT/usr/share/doc/menger-rubik/copyright"
install -Dm644 packaging/menger-rubik.6 \
    "$ROOT/usr/share/man/man6/menger-rubik.6"
gzip -9n "$ROOT/usr/share/man/man6/menger-rubik.6"

# ---- control metadata ------------------------------------------------------
SIZE="$(du -sk "$ROOT" | cut -f1)"
cat > "$ROOT/DEBIAN/control" <<EOF
Package: $PKG
Version: $VERSION
Architecture: $ARCH
Maintainer: DietPi User <dietpi@localhost>
Installed-Size: $SIZE
Depends: python3, python3-opengl, python3-numpy, python3-pil, fonts-dejavu-core, libegl1, libegl-mesa0, libgl1, libgl1-mesa-dri
Recommends: kitty
Section: games
Priority: optional
Description: fractal Rubik's cube rendered in the Kitty terminal
 Menger Rubik is a Rubik's cube whose 26 cubies are iterated generalized
 Menger sponges.  Faces turn like an ordinary cube, while the fractal
 structure can be reshaped live by editing the variables of its formal
 definition.  The OpenGL scene is streamed to the terminal through the
 Kitty graphics protocol.
EOF

( cd "$ROOT" && find . -type f ! -path './DEBIAN/*' -printf '%P\0' \
    | sort -z | xargs -0 md5sum > DEBIAN/md5sums )
chmod 644 "$ROOT/DEBIAN/control" "$ROOT/DEBIAN/md5sums"
find "$ROOT" -type d -exec chmod 755 {} +

mkdir -p dist
dpkg-deb --build --root-owner-group "$ROOT" "$OUT"
echo "built $OUT"
