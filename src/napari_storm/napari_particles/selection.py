"""Which renderer the plugin uses, and what happens when it cannot.

Level 3 asked for the production backend to be chosen "behind a measured backend
decision". The measurement is in `docs/backend-comparison.md` and it is not
close: the instanced backend costs 28 B/localization against 352, and one update
on the 5M fixture takes 0.16 s against 2.47 s. So it is the default.

It is not, however, unconditional. Instancing needs VisPy's ``gl+`` GL backend:
on the default, ``gl2``, there is no ``glDrawElementsInstanced`` at all and the
draw call raises. napari 0.7 and later select ``gl+`` themselves --
`napari/_vispy/visuals/markers.py` calls ``use(gl='gl+')`` at import, for
napari's own instanced Points -- but napari 0.4 to 0.6, which napari-storm also
supports, never do. So when the session is not on ``gl+`` the choice selects
it, and falls back only when that fails, which in practice means PyOpenGL is
missing or broken.

Selecting it this late, with napari's canvas already drawing, is safe:
``vispy.use`` does not look for a GL context, it only swaps the table VisPy
calls OpenGL through, and both tables drive the same context. napari's own image,
shapes and labels layers draw the same pixels before and after the switch
(checked on macOS). The switch is process-wide -- every layer then renders
through PyOpenGL -- which is the state every napari 0.7 session is in anyway.

A viewer that cannot instance must still be able to show a reconstruction, so
the fallback says why rather than failing at the first draw.
"""

from __future__ import annotations

from ._napari_compat import instancing_available

__all__ = [
    "instanced_backend_problem",
    "renderer_class_for_session",
    "select_renderer",
]

_FALLBACK = (
    "Falling back to the original billboard renderer -- the image is the same, "
    "but it uses about 12x more memory per localization and updates more slowly."
)


def _use_gl_plus():
    """Switch VisPy to ``gl+``; return ``None``, or VisPy's reason it could not.

    Not `enable_instanced_backend`, which swallows the error: the error is what
    tells a user what to install.
    """
    import vispy

    try:
        vispy.use(gl="gl+")
    except Exception as exc:  # noqa: BLE001 - no PyOpenGL, or a broken one
        return " ".join(str(exc).split()) or type(exc).__name__
    return None


def instanced_backend_problem():
    """Make instancing available if it can be; ``None`` if it is, else why not.

    Selects ``gl+`` when the session is not on it already, which on napari 0.7
    and later it always is.
    """
    if instancing_available():
        return None
    error = _use_gl_plus()
    if instancing_available():
        return None
    if error is not None:
        return (
            f"VisPy's 'gl+' backend could not be selected ({error}). It needs "
            "PyOpenGL: pip install PyOpenGL."
        )
    return "VisPy's 'gl+' backend is selected but offers no instanced draw call."


def renderer_class_for_session():
    """The renderer class this session can actually use, and why.

    Returns ``(class, reason)``. *reason* is ``None`` when the preferred backend
    is available -- after selecting ``gl+`` if need be -- and a human-readable
    explanation when it is not.
    """
    from .instanced_renderer import InstancedRenderer
    from .renderer import NapariParticlesRenderer

    problem = instanced_backend_problem()
    if problem is None:
        return InstancedRenderer, None
    return (
        NapariParticlesRenderer,
        f"Instanced rendering is unavailable: {problem} {_FALLBACK}",
    )


def select_renderer(viewer, notify=True):
    """Build the best renderer this session supports.

    Set *notify* to False to keep the fallback silent, which is what the tests
    that force the fallback want.
    """
    renderer_class, reason = renderer_class_for_session()
    if reason is not None and notify:
        try:
            from napari.utils.notifications import show_warning

            show_warning(reason)
        except Exception:  # noqa: BLE001 - never block rendering on a notification
            pass
    return renderer_class(viewer)
