"""The agent tools for planes: key planes (focal points and foci), putting elements on them,
and the shape of the image surface.

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from
that module to keep it a manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core import key_planes
from raycrafter.core.model import OpticalModel


class PlaneTools:
    """Key planes, moving elements onto them and the image's shape, for ``DesignTools``."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def get_key_planes(self) -> dict:
        """The focal points of every lens and assembly, and where the light comes to a focus.

        ``planes`` lists each with its ``z_mm``, ``kind`` ("front focal point", "rear focal
        point" or "focus"), ``owner`` (the lens, assembly or field), ``element_indices``
        and, for a focal point, ``distance_mm`` from the outermost glass vertex on that side.
        An assembly is one optic with one pair of focal points. Focal points are paraxial, at
        the selected field's wavelength; foci are where that field's traced rays come to
        their smallest spot.

        To put an element on a plane use ``move_element_to``. ``anchors`` gives, for each
        element, the points of it that can go on a plane, as ``offset_mm`` behind its front
        vertex: for an offset o, ``front_z_mm = plane z_mm - o`` (e.g. an objective's rear
        focal plane on a tube lens's focal point).
        """
        state = self.model.state
        planes = [*key_planes.all_focal_planes(state), *key_planes.foci(state)]
        return {
            "planes": [
                {
                    "z_mm": round(plane.z_mm, 4),
                    "kind": plane.kind,
                    "owner": plane.owner,
                    "element_indices": list(plane.element_indices),
                    "distance_mm": None
                    if plane.distance_mm is None
                    else round(plane.distance_mm, 4),
                }
                for plane in sorted(planes, key=lambda each: each.z_mm)
            ],
            "anchors": [
                [
                    {"name": anchor.name, "offset_mm": round(anchor.offset_mm, 4)}
                    for anchor in key_planes.anchors(state, index)
                ]
                for index in range(len(state.elements))
            ],
        }

    def set_image_radius(self, radius_mm: float) -> dict:
        """Curve the image surface to a sphere of this radius (mm) at the image plane, or
        make it flat with 0.

        Positive puts the centre of curvature beyond the image (towards +z along the light),
        negative towards the lenses. Spots, wavefronts and the like are then taken on that
        surface, and autofocus and the through-focus plot move it with its shape.
        """
        self.model.set_image_radius(float(radius_mm))
        return self.get_design()

    def move_element_to(self, element: int | str, front_z_mm: float) -> dict:
        """Put an element's front vertex exactly at ``front_z_mm``, or refuse.

        Unlike ``move_element``, which goes as near as it can, this fails (changing nothing)
        if the element cannot get exactly there. Elements joined to it by locked gaps come
        too. The result includes ``moved_element_index``.
        """
        element_index = self._element_index(element)
        new_order = self.model.move_to(element_index, float(front_z_mm))
        moved = element_index if new_order is None else new_order.index(element_index)
        return {**self.get_design(), "moved_element_index": moved}
