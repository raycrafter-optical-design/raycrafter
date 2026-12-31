"""The interactive 3D view in the HTML report (#51).

The page carries everything the view needs, so that the report stays one file that can be
sent to someone and opened without an internet connection:

- the scene (``raycrafter.core.scene``, the same one the app's 3D view draws) as JSON in
  the data format documented there;
- three.js (``assets/three``);
- ``assets/viewer3d.js``, which draws the scene.

All three are gzip-compressed and written in base64 (about a third of their size: a page
was 2.6 MB, of which these made 1.7), then unpacked by ``assets/viewer3d_boot.js`` with the
browser's own ``DecompressionStream`` (Chrome 80, Firefox 113, Safari 16.4).
"""

from __future__ import annotations

import base64
import gzip
import json
from importlib import resources

from raycrafter.core.scene import STANDARD_VIEWS, Scene, scene_to_dict
from raycrafter.core.scene_camera import DEFAULT_VIEW, opening_view

# The names the viewer script imports, and the packaged files that provide them.
THREE_MODULES = {
    "three": "three/three.module.min.js",
    "three-orbit-controls": "three/OrbitControls.js",
}


def read_asset(file_name: str) -> str:
    """Text of one of the report's packaged asset files (CSS or JavaScript)."""
    return resources.files("raycrafter.report").joinpath("assets", file_name).read_text("utf-8")


def json_for_script(data: object) -> str:
    """Data as JSON that is safe inside a <script> element."""
    # "</script" inside a script block would end it early, and "<!--" can make the parser miss
    # the real end, so no "<" is written as itself (JSON reads "\u003c" as "<").
    return json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


# The box the view is drawn in, width over height, on a full-width page (``report.css``): the
# opening angles are chosen for it, and the script then fits the distance to the real box.
VIEWER_ASPECT = 2.8

# What the layer buttons switch, by the kinds of scene object (``core.scene``) each holds.
LAYERS = {
    "Optics": ("lens", "aperture", "mirror", "obstruction", "detector"),
    "Mounts": ("mount",),
    "Rays": ("rays",),
    "Planes": ("plane",),
    "Axis": ("axis",),
}


def viewer_html() -> str:
    """The view itself: its buttons (standard views, layers, a section cut, a snapshot) and the
    box the scene is drawn in."""
    buttons = "".join(
        f'<button type="button" data-view="{name}">{name}</button>' for name in STANDARD_VIEWS
    )
    layers = "".join(
        f'<button type="button" class="layer" data-layer="{" ".join(kinds)}" aria-pressed="true">{name}</button>'
        for name, kinds in LAYERS.items()
    )
    tools = (
        '<label class="section-cut" title="Cut the scene away from one side, to look inside">'
        'Section <input type="range" id="section-cut" min="0" max="100" value="100"></label>'
        '<button type="button" id="snapshot" title="Save the view as a picture">Snapshot</button>'
    )
    return (
        f'<div class="views"><span class="group">{buttons}</span>'
        f'<span class="group">{layers}</span><span class="group">{tools}</span></div>'
        '<div id="viewer3d"><p id="viewer3d-message">Loading the 3D view…</p></div>'
    )


def pack(text: str) -> str:
    """Text gzip-compressed and written in base64, for a ``<script>`` element of the page."""
    # mtime 0 keeps the same text giving the same bytes.
    return base64.b64encode(gzip.compress(text.encode("utf-8"), 9, mtime=0)).decode("ascii")


def unpack(packed: str) -> str:
    """The text ``pack`` made ``packed`` from."""
    return gzip.decompress(base64.b64decode(packed)).decode("utf-8")


def packed_script_html(name: str, text: str) -> str:
    """A ``<script>`` that carries ``text`` packed, which the browser does not run; the boot
    script (``assets/viewer3d_boot.js``) finds it by ``data-packed``."""
    return f'<script type="text/plain" data-packed="{name}">{pack(text)}</script>'


def scripts_html(scene: Scene) -> str:
    """The data and scripts that fill in the view; they go at the end of the page."""
    lying, azimuth_deg, elevation_deg = opening_view(scene, VIEWER_ASPECT)
    views = {**STANDARD_VIEWS, DEFAULT_VIEW: (azimuth_deg, elevation_deg)}
    data = {**scene_to_dict(scene), "views": views, "opening_view_lies": lying}
    packed = [
        packed_script_html(name, read_asset(file_name)) for name, file_name in THREE_MODULES.items()
    ]
    packed.append(packed_script_html("viewer", read_asset("viewer3d.js")))
    packed.append(packed_script_html("scene", json_for_script(data)))
    return (
        "<!-- The 3D view uses three.js (MIT licence, Copyright 2010-2023 Three.js Authors). -->\n"
        + "\n".join(packed)
        + f"\n<script>{read_asset('viewer3d_boot.js')}</script>"
    )
