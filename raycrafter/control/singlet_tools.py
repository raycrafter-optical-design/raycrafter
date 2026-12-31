"""The agent tools that design a part and save it as a user part (#368): a glass singlet,
round or rectangular, spherical or cylindrical (#365), a curved mirror, or an electrically
tunable lens.

``DesignTools`` (``raycrafter.control.tools``) inherits them. The designs are
``raycrafter.core.singlet_design``'s, ``raycrafter.core.mirror_design``'s and
``raycrafter.core.tunable_lens``'s; a refused request raises their ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.control.analysis_tools import json_number
from raycrafter.core.mirror_design import SPHERE, MirrorSpec, rim_sag_mm
from raycrafter.core.model import OpticalModel
from raycrafter.core.singlet_design import (
    BEST_FORM,
    DEFAULT_GLASS,
    NO_ASPHERE,
    SingletSpec,
)


class SingletTools:
    """Making a glass singlet, a curved mirror or a tunable lens as a user part, for
    ``DesignTools``."""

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
        name: str | None = None,
        overwrite: bool = False,
    ) -> dict:
        """Design a curved mirror and save it as a user part, to be placed with
        ``insert_user_part``. The bench is not changed.

        Parameters
        ----------
        focal_length_mm : float
            Positive for a concave mirror, negative for a convex one (R = 2 f).
        diameter_mm : float
            Of the round face.
        face : str
            "sphere", "parabola" or "conic" (give ``conic``). Off-axis parabolas are catalogue
            parts only: ``search_lenses`` them and place one with ``add_mirror(part_number=...)``.
        conic : float
            The conic constant of a "conic" face; ignored for the others.
        name : str, optional
            The part's name (and the mirror's label on the bench); by default one from the
            design, e.g. "Concave paraboloid f=100 Ø25.4".
        overwrite : bool
            Replace a part of that name.

        The result has ``name``, ``file``, ``mirror`` (radius_mm, conic, focal_length_mm,
        rim_sag_mm: how deep the face is at its rim) and ``user_parts``.
        """
        spec = MirrorSpec(
            focal_length_mm=float(focal_length_mm),
            diameter_mm=float(diameter_mm),
            face=face,
            conic=float(conic),
        )
        mirror, part = self.model.make_mirror_part(spec, name, overwrite)
        return {
            "name": part.name,
            "file": str(part.file_path),
            "mirror": {
                "radius_mm": json_number(mirror.radius_mm or 0.0, 6),  # always curved
                "conic": json_number(mirror.conic, 6),
                "focal_length_mm": json_number(mirror.focal_length_mm, 6),
                "rim_sag_mm": json_number(rim_sag_mm(mirror), 6),
            },
            **self.list_user_parts(),
        }

    def make_tunable_lens_part(
        self,
        min_power_dpt: float,
        max_power_dpt: float,
        diameter_mm: float,
        power_dpt: float | None = None,
        wavelength_nm: float | None = None,
        liquid_index: float | None = None,
        liquid_abbe: float | None = None,
        liquid_mm: float | None = None,
        air_mm: float | None = None,
        window_mm: float | None = None,
        window_glass: str | None = None,
        facing: str | None = None,
        name: str | None = None,
        overwrite: bool = False,
    ) -> dict:
        """Save a custom electrically tunable lens (ETL) as a user part, to be placed with
        ``insert_user_part``. The bench is not changed.

        It is a generic liquid lens, no maker's: a liquid between a flat window and a membrane
        whose curvature sets the power, behind a cover window. On the bench its power is set with
        ``set_instrument_inputs`` (``power_dpt``), within its range; its length does not change.

        Parameters
        ----------
        min_power_dpt, max_power_dpt : float
            The tuning range (dioptres; negative: diverging). A focal length f mm is 1000 / f.
        diameter_mm : float
            Clear diameter.
        power_dpt : float, optional
            What it is set to at first; by default the power nearest none in the range.
        wavelength_nm : float, optional
            Where the powers are meant; the selected field's wavelength if left out.
        liquid_index, liquid_abbe : float, optional
            Of the liquid, at 587.6 nm.
        liquid_mm, air_mm : float, optional
            With the membrane flat: the thickness of the liquid, and the air between the
            membrane and the cover window.
        window_mm : float, optional
            Thickness of each window.
        window_glass : str, optional
            Glass of both windows: "N-BK7", "SILICA", "B270", "BOROFLOAT33", ...
        facing : str, optional
            "membrane_first" (the light meets the membrane before the liquid) or
            "membrane_last".
        name : str, optional
            The part's name; by default one from the design, e.g. "ETL Ø16 -2 to 3 dpt".
        overwrite : bool
            Replace a part of that name.

        The result has ``name``, ``file``, ``inputs`` (all of them, as saved), ``length_mm`` (from
        window to window) and ``user_parts``.
        """
        if wavelength_nm is None:
            wavelength_nm = self.model.state.selected_field.wavelength_nm
        settings = {
            "min_power_dpt": min_power_dpt,
            "max_power_dpt": max_power_dpt,
            "diameter_mm": diameter_mm,
            "power_dpt": power_dpt,
            "wavelength_nm": wavelength_nm,
            "liquid_index": liquid_index,
            "liquid_abbe": liquid_abbe,
            "liquid_mm": liquid_mm,
            "air_mm": air_mm,
            "window_mm": window_mm,
            "window_glass": window_glass,
            "facing": facing,
        }
        given = {key: value for key, value in settings.items() if value is not None}
        part = self.model.make_tunable_lens_part(given, name, overwrite)
        assert part.instrument is not None  # it is one
        return {
            "name": part.name,
            "file": str(part.file_path),
            "inputs": dict(part.instrument.inputs),
            "length_mm": json_number(part.length_mm),
            **self.list_user_parts(),
        }
