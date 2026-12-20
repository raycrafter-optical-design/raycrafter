"""The agent tools that design a part and save it as a user part (#368): a glass singlet,
round or rectangular, spherical or cylindrical (#365), or a curved mirror.

``DesignTools`` (``raycrafter.control.tools``) inherits them. The designs are
``raycrafter.core.singlet_design``'s and ``raycrafter.core.mirror_design``'s; a refused
request raises their ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.control.analysis_tools import json_number
from raycrafter.core.mirror_design import DEFAULT_OFF_AXIS_DEG, SPHERE, MirrorSpec, rim_sag_mm
from raycrafter.core.model import OpticalModel
from raycrafter.core.singlet_design import (
    BEST_FORM,
    DEFAULT_GLASS,
    NO_ASPHERE,
    SingletSpec,
)


class SingletTools:
    """Making a glass singlet or a curved mirror as a user part, for ``DesignTools``."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def list_user_parts(self) -> dict: ...

    def make_singlet_part(
        self,
        focal_length_mm: float,
        diameter_mm: float,
        glass: str = DEFAULT_GLASS,
        wavelength_nm: float | None = None,
        shape: str = BEST_FORM,
        shape_factor: float | None = None,
        asphere: str = NO_ASPHERE,
        min_thickness_mm: float | None = None,
        centre_thickness_mm: float | None = None,
        name: str | None = None,
        overwrite: bool = False,
        cylinder: bool = False,
        width_mm: float | None = None,
    ) -> dict:
        """Design a real glass singlet for an object at infinity and save it as a user part,
        to be placed with ``insert_user_part``. The bench is not changed.

        Parameters
        ----------
        focal_length_mm : float
            Effective focal length at ``wavelength_nm``; negative for a diverging lens.
        diameter_mm : float
            Clear diameter.
        glass : str
            A catalogue glass name ("N-BK7", "SILICA", "N-SF11", "CAF2", ...).
        wavelength_nm : float, optional
            Where the focal length is meant; the selected field's wavelength if left out.
        shape : str
            "plano" (plano-convex or plano-concave, curved face to the light), "equi"
            (biconvex or biconcave), "best form" (least spherical aberration, q = 2(n^2-1)/(n+2))
            or "meniscus" (give ``shape_factor``).
        shape_factor : float, optional
            Coddington's q = (R2 + R1)/(R2 - R1) of a meniscus, |q| > 1. Only for a meniscus.
        asphere : str
            "none", "conic" (the front face a conic) or "even" (a conic with h^4, h^6, h^8
            terms), solved so that the on-axis spot from infinity has no spherical aberration.
        min_thickness_mm : float, optional
            The thinnest the glass may be (the rim of a positive lens, the centre of a negative
            one); by default 8 % of the diameter, at least 1 mm.
        centre_thickness_mm : float, optional
            The centre thickness, instead of the minimum thickness rule.
        name : str, optional
            The part's name (and the lens's on the bench); by default one from the design, e.g.
            "N-BK7 f=100 Ø25.4 best form".
        overwrite : bool
            Replace a part of that name.
        cylinder : bool
            True for a cylindrical lens (#365): the faces curve in the lens's own y-z section
            only, so the focal length is in that section and there is none along x. Turn it on
            the bench with ``set_lens_rotation``.
        width_mm : float, optional
            Makes the lens rectangular: this wide along its own x (a cylinder's axis), and
            ``diameter_mm`` high. Round if left out.

        The result has ``name``, ``file``, ``design`` (refractive_index, shape_factor, each
        surface's radius_mm, conic and aspheric_coefficients, centre_thickness_mm,
        edge_thickness_mm, back_focal_length_mm, rms_spot_um: the on-axis RMS spot of a beam
        filling the lens, at the paraxial focus) and ``user_parts``.
        """
        if wavelength_nm is None:
            wavelength_nm = self.model.state.selected_field.wavelength_nm
        spec = SingletSpec(
            focal_length_mm=float(focal_length_mm),
            diameter_mm=float(diameter_mm),
            glass=glass,
            wavelength_nm=float(wavelength_nm),
            shape=shape,
            shape_factor=None if shape_factor is None else float(shape_factor),
            asphere=asphere,
            min_thickness_mm=None if min_thickness_mm is None else float(min_thickness_mm),
            centre_thickness_mm=None if centre_thickness_mm is None else float(centre_thickness_mm),
            cylinder=bool(cylinder),
            width_mm=None if width_mm is None else float(width_mm),
        )
        design, part = self.model.make_singlet_part(spec, name, overwrite)
        return {
            "name": part.name,
            "file": str(part.file_path),
            "design": {
                "glass": design.spec.glass,
                "wavelength_nm": design.spec.wavelength_nm,
                "refractive_index": json_number(design.refractive_index, 6),
                "shape_factor": json_number(design.shape_factor, 6),
                "surfaces": [
                    {
                        "radius_mm": json_number(surface.radius, 6),
                        "conic": json_number(surface.conic, 6),
                        "aspheric_coefficients": list(surface.aspheric_coefficients),
                    }
                    for surface in design.surfaces
                ],
                "centre_thickness_mm": json_number(design.centre_thickness_mm),
                "edge_thickness_mm": json_number(design.edge_thickness_mm),
                "back_focal_length_mm": json_number(design.back_focal_length_mm),
                "rms_spot_um": json_number(design.rms_spot_um),
            },
            **self.list_user_parts(),
        }

    def make_mirror_part(
        self,
        focal_length_mm: float,
        diameter_mm: float,
        face: str = SPHERE,
        conic: float = 0.0,
        off_axis_deg: float = DEFAULT_OFF_AXIS_DEG,
        collimates: bool = False,
        name: str | None = None,
        overwrite: bool = False,
    ) -> dict:
        """Design a curved mirror and save it as a user part, to be placed with
        ``insert_user_part``. The bench is not changed.

        Parameters
        ----------
        focal_length_mm : float
            Positive for a concave mirror, negative for a convex one (R = 2 f). For an
            off-axis parabola, its reflected focal length (positive).
        diameter_mm : float
            Of the round face.
        face : str
            "sphere", "parabola", "conic" (give ``conic``) or "off-axis parabola" (give
            ``off_axis_deg``).
        conic : float
            The conic constant of a "conic" face; ignored for the others.
        off_axis_deg : float
            The off-axis angle of an off-axis parabola (degrees); 90 by default.
        collimates : bool
            For an off-axis parabola: True to collimate light from its focus.
        name : str, optional
            The part's name (and the mirror's label on the bench); by default one from the
            design, e.g. "Concave paraboloid f=100 Ø25.4".
        overwrite : bool
            Replace a part of that name.

        The result has ``name``, ``file``, ``mirror`` (radius_mm, conic, focal_length_mm,
        off_axis_deg, rim_sag_mm: how deep the face is at its rim, 0 for an off-axis
        parabola) and ``user_parts``.
        """
        spec = MirrorSpec(
            focal_length_mm=float(focal_length_mm),
            diameter_mm=float(diameter_mm),
            face=face,
            conic=float(conic),
            off_axis_deg=float(off_axis_deg),
            collimates=bool(collimates),
        )
        mirror, part = self.model.make_mirror_part(spec, name, overwrite)
        return {
            "name": part.name,
            "file": str(part.file_path),
            "mirror": {
                "radius_mm": json_number(mirror.radius_mm or 0.0, 6),  # always curved
                "conic": json_number(mirror.conic, 6),
                "focal_length_mm": json_number(mirror.focal_length_mm, 6),
                "off_axis_deg": json_number(mirror.off_axis_deg, 6),
                "rim_sag_mm": json_number(0.0 if mirror.is_off_axis else rim_sag_mm(mirror), 6),
            },
            **self.list_user_parts(),
        }
