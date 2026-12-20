"""Headless OpenGL context via EGL (surfaceless platform + pbuffer).

The terminal is the display: we render into an off-screen pbuffer and hand
the pixels to Kitty's graphics protocol.  This works without X/Wayland.
"""

from __future__ import annotations

import ctypes

from OpenGL import EGL

EGL_PLATFORM_SURFACELESS_MESA = 0x31DD


class GLContext:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.display = None
        self.config = None
        self.surface = None
        self.context = None

        dpy = EGL.eglGetPlatformDisplayEXT(
            EGL_PLATFORM_SURFACELESS_MESA, EGL.EGL_DEFAULT_DISPLAY, None
        )
        major, minor = ctypes.c_int(), ctypes.c_int()
        if not dpy or not EGL.eglInitialize(
            dpy, ctypes.byref(major), ctypes.byref(minor)
        ):
            # Older PyOpenGL / driver combinations do not expose the
            # surfaceless platform display; the default display usually works.
            dpy = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
            if not dpy:
                raise RuntimeError("EGL: no usable display")
            major, minor = ctypes.c_int(), ctypes.c_int()
            if not EGL.eglInitialize(dpy, ctypes.byref(major), ctypes.byref(minor)):
                raise RuntimeError("EGL: eglInitialize failed")
        self.display = dpy

        attrs = [
            EGL.EGL_SURFACE_TYPE, EGL.EGL_PBUFFER_BIT,
            EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT,
            EGL.EGL_RED_SIZE, 8,
            EGL.EGL_GREEN_SIZE, 8,
            EGL.EGL_BLUE_SIZE, 8,
            EGL.EGL_ALPHA_SIZE, 8,
            EGL.EGL_DEPTH_SIZE, 24,
            EGL.EGL_NONE,
        ]
        cfg = ctypes.c_void_p()
        count = ctypes.c_int()
        if not EGL.eglChooseConfig(
            dpy, (ctypes.c_int * len(attrs))(*attrs), ctypes.byref(cfg), 1, ctypes.byref(count)
        ) or count.value < 1:
            raise RuntimeError("EGL: no matching pbuffer config")
        self.config = cfg

        pattrs = [EGL.EGL_WIDTH, width, EGL.EGL_HEIGHT, height, EGL.EGL_NONE]
        surf = EGL.eglCreatePbufferSurface(
            dpy, cfg, (ctypes.c_int * len(pattrs))(*pattrs)
        )
        if not surf:
            raise RuntimeError("EGL: could not create pbuffer surface")
        self.surface = surf

        if not EGL.eglBindAPI(EGL.EGL_OPENGL_API):
            raise RuntimeError("EGL: could not bind desktop OpenGL")
        ctx = EGL.eglCreateContext(
            dpy, cfg, EGL.EGL_NO_CONTEXT, (ctypes.c_int * 1)(EGL.EGL_NONE)
        )
        if not ctx:
            raise RuntimeError("EGL: could not create OpenGL context")
        self.context = ctx
        if not EGL.eglMakeCurrent(dpy, surf, surf, ctx):
            raise RuntimeError("EGL: eglMakeCurrent failed")

    def close(self) -> None:
        if self.display is None:
            return
        EGL.eglMakeCurrent(
            self.display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT
        )
        if self.context:
            EGL.eglDestroyContext(self.display, self.context)
        if self.surface:
            EGL.eglDestroySurface(self.display, self.surface)
        EGL.eglTerminate(self.display)
        self.display = None
