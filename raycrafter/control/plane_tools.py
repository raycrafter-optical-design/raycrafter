"""The agent tools for planes: key planes (focal points and foci), putting elements on them,
and the shape of the image surface.

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from
that module to keep it a manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core import key_planes
from raycrafter.core.model import OpticalModel


def evaluation_plane_properties(model: OpticalModel) -> dict:
    """The evaluation plane for ``get_design``: separate or not, its z in use and as chosen."""
    state = model.state
    return {
        "separate": state.evaluation_plane_separate,
        "z_mm": model.evaluation_z(),
        "chosen_z_mm": state.evaluation_z,
    }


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
        their smallest spot. A lens or assembly with a cylindrical lens has the focal points
        of each section, ``section`` "y" (y-z) or "x" (x-z; "" for a round one), and a focus
        may be a line focus, labelled with its section ("..., x line").

        To put an element on a plane use ``move_element_to``. ``anchors`` gives, for each
        element, the points of it that can go on a plane, as ``offset_mm`` behind its front
        vertex: for an offset o, ``front_z_mm = plane z_mm - o`` (e.g. an objective's rear
        focal plane on a tube lens's focal point). A black-box scan lens also has "its scan
        plane", where its vendor puts the scan mirror: put that, not "its F", on a scanner.

        With a scan, ``kind`` "least beam walk" is where behind the lenses the scanned beams move
        least across the light (its ``owner`` says how far): put an objective's back aperture there, the
        anchor named so or a lens's "its F". With large scan angles it is well short of 1f.
        """
        state = self.model.state
        planes = [
            *key_planes.all_focal_planes(state),
            *key_planes.foci(state),
            *key_planes.least_walk_at_objective(state),
        ]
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
                    "section": plane.section,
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

    def set_image_radius(
        self,
        radius_mm: float,
        sagittal_radius_mm: float | None = None,
        conic: float = 0.0,
        aspheric_coefficients: list[float] | None = None,
    ) -> dict:
        """Curve the image surface at the image plane (radii in mm), or make it flat with 0.

        With ``radius_mm`` alone the surface is a bowl (a sphere). ``sagittal_radius_mm``
        gives the x-z plane its own radius (0: flat there), and ``radius_mm`` is then the
        tangential (y-z) one: a toroid, as Zemax's TOROIDAL surface. Positive puts a centre
        of curvature beyond the image (towards +z along the light), negative towards the
        lenses. A surface with one radius may have a ``conic`` constant (-1: a paraboloid) and
        ``aspheric_coefficients``, those of r^2, r^4, ... r^16 as in Zemax's EVENASPH (these
        also with ``radius_mm`` 0); each call sets them anew, so without them the surface is
        a sphere. Spots, wavefronts and the like are taken on the surface, and autofocus and
        the through-focus plot move it with its shape.
        """
        sagittal = None if sagittal_radius_mm is None else float(sagittal_radius_mm)
        self.model.set_image_radius(
            float(radius_mm), sagittal, float(conic), aspheric_coefficients or ()
        )
        return self.get_design()

    def set_image_semi_aperture(self, radius_mm: float) -> dict:
        """Give the image surface a round clear opening of this radius (mm), centred on the
        axis, or none with 0. Rays that reach the image outside it are stopped: a sensor's
        edge, a field stop at the image, a pinhole, a fibre core. It moves with the image
        (autofocus, through focus) and is written to ZMX as the image surface's CLAP.
        """
        self.model.set_image_semi_aperture(float(radius_mm))
        return self.get_design()

    def set_evaluation_plane(self, z_mm: float | None = None) -> dict:
        """Work out the spot, through-focus, focus rays, PSF, MTF, ray fan, field of view, RMS
        and Strehl against field, field curvature, distortion, colour and vignetting at a plane
        z_mm along the axis instead of at the image plane: the design is cut off there (the
        elements behind it are left out, but a stop behind it still sets the pupil). The image
        plane, detector, footprint diagram, back aperture, f-number and summary stay as
        they are. The image simulation follows it, and so does the Seidel plot, whose sums are then those
        of the surfaces in front of the plane. Without z_mm it goes back where it last was. It must be
        in a gap behind the first lens; behind the image plane the light is taken to go on as if nothing were there.
        ``couple_evaluation_plane`` undoes it; see ``evaluation_plane`` in ``get_design``.
        """
        if z_mm is None:
            self.model.separate_evaluation_plane()
        else:
            self.model.set_evaluation_plane(float(z_mm))
        return self.get_design()

    def couple_evaluation_plane(self) -> dict:
        """Work the analyses out at the image plane again (the evaluation plane is the image
        plane). Its z is kept for the next ``set_evaluation_plane``."""
        self.model.couple_evaluation_plane()
        return self.get_design()

    def move_evaluation_plane_to_nearest_focus(self) -> dict:
        """Put the evaluation plane on the selected field's real focus nearest it (e.g. the
        intermediate image of a relay), separating it from the image plane, which stays where
        it is."""
        self.model.move_evaluation_plane_to_nearest_focus()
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
