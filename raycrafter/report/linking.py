"""Tags that link a figure's drawings to the rest of the report (stage 5 of the redesign).

A drawing of a field's rays or spot gets the id ``field-N``, and one of a lens, aperture or
mirror ``element-N`` (N counts from 0, as ``state.fields`` and ``state.elements`` do).
``figures.figure_to_inline_svg`` turns the ids into ``data-field`` and ``data-element``
attributes, which ``assets/report.js`` uses to hide or highlight a field everywhere, and to
tell which part the pointer is over.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager

LINK_PATTERN = re.compile(r'<g id="(field|element)-(\d+)"')


@contextmanager
def tagged(axes, gid: str) -> Iterator[None]:
    """Everything drawn on ``axes`` inside the block gets the id ``gid``."""
    before = set(axes.get_children())
    yield
    for artist in axes.get_children():
        if artist not in before:
            artist.set_gid(gid)


def link_attributes(svg_text: str) -> str:
    """``svg_text`` with each ``<g id="field-3">`` written as ``<g class="linked" data-field="3">``."""
    return LINK_PATTERN.sub(r'<g class="linked" data-\1="\2"', svg_text)
