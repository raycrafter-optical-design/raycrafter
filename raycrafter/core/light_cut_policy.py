"""Whether a spot that rims cut only lightly is refitted to its light, or keeps its pattern.

A spot whose drawn rays a rim stops is measured again over the part of the pupil its light
gets through (``analysis.refit_sparse_spots``: ``shadow_quadrature``, else ``pupil_fit``;
#129, #410, #412). That costs a trace or two of each such field, which on an objective of
some 30 surfaces is 0.3 to 0.8 s at every settle. Where the rims stop only a little of it,
the pattern over the whole beam is close: with ``QUICK_THROUGH_SHARE`` or more of its drawn
rays through, its RMS spot was within 1.4 % of the refitted one on every cut field of the
evaluation and test designs (Rob, 261216).

So the window keeps the pattern for those while it is being edited
(``quick_light_cuts``), and measures them exactly in the background once the bench has been
still for a few seconds (``gui.exact_spots``). Everything else (the report, scripts, the AI
agents' tools) refits every cut spot, as the default is. Obstructions are not affected: a
spot they cut is always measured over its lit pupil.

It has no Qt code.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar

# The share of a spot's drawn rays that must get through for the window to keep its pattern.
QUICK_THROUGH_SHARE = 0.9

# Set within ``quick_light_cuts``; a context variable, so another thread (such as the one
# that measures the spots exactly) is not affected.
_quick: ContextVar[bool] = ContextVar("quick_light_cuts", default=False)


@contextlib.contextmanager
def quick_light_cuts() -> Iterator[None]:
    """Within this block, in this thread, a spot with at least ``QUICK_THROUGH_SHARE`` of its
    drawn rays through keeps its pattern instead of being refitted (``keeps_pattern``)."""
    token = _quick.set(True)
    try:
        yield
    finally:
        _quick.reset(token)


@contextlib.contextmanager
def exact_light_cuts() -> Iterator[None]:
    """Within this block every cut spot is refitted, even inside ``quick_light_cuts``: for
    what changes the design itself, such as a refocus that moves the image plane."""
    token = _quick.set(False)
    try:
        yield
    finally:
        _quick.reset(token)


def lightly_cut(drawn_rays_through: int, drawn_rays: int) -> bool:
    """Whether few enough of a spot's drawn rays are stopped for its pattern to be kept."""
    return drawn_rays_through >= QUICK_THROUGH_SHARE * drawn_rays


def keeps_pattern(drawn_rays_through: int, drawn_rays: int) -> bool:
    """Whether a spot with ``drawn_rays_through`` of its ``drawn_rays`` through keeps its
    pattern: only within ``quick_light_cuts``, and only if it is ``lightly_cut``."""
    return _quick.get() and lightly_cut(drawn_rays_through, drawn_rays)
