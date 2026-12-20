"""Menger Rubik - a fractal Rubik's cube rendered with OpenGL in Kitty."""

import os

# We always create an EGL context; tell PyOpenGL to track contexts through
# EGL rather than GLX/WGL.  Must happen before OpenGL is imported.
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

__version__ = "0.3.1"
