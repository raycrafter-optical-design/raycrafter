"""The agent tools for mirrors: flat fold mirrors that bend the light path, and curved mirrors
(#373) and off-axis parabolas (#376) that also focus it.

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that
module to keep it a manageable size. The rules and limits are those of
``raycrafter.core.fold_mirrors``; a refused request raises its ``ValueError``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from raycrafter.control.analysis_tools import json_number
from raycrafter.core import fold_path
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState


class FoldMirrorTools:
    """Adding, setting and locating mirrors, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

        def _place(self, new_element, front_z_mm: float, no_room_message: str) -> dict: ...

    def add_mirror(
        self,
        incidence_deg: float | None = None,
        turn_deg: float | None = None,
        shape: str | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        length_mm: float | None = None,
        label: str | None = None,
        radius_mm: float | None = None,
        conic: float | None = None,
        off_axis_deg: float | None = None,
        reflected_focal_length_mm: float | None = None,
        collimates: bool | None = None,
        part_number: str | None = None,
        vendor: str | None = None,
    ) -> dict:
        """Put a mirror (flat, or curved with ``radius_mm``) after the last element; see insert_mirror.

        The design stays a straight line: ``z`` is the distance along the light, and a mirror
        does not change any distance, focal length or result, except that its edge blocks the
        light that misses its face. Where the folded path is in space is a separate question,
        answered by ``get_position_in_space``. Every position in ``get_design`` (``front_z_mm``,
        ``gap_after_mm``, ``image_z_mm`` ...) is along the path, also behind a mirror.

        ``incidence_deg`` is the angle between the light's direction and the mirror's normal,
        from 5 to 85 (default 45: the light turns by 90 degrees; the path turns by 180 minus
        twice this), or exactly 0: a flat mirror at normal incidence sends the light straight
        back (it is round, centred and cannot scan, and ``turn_deg`` has no effect).
        ``turn_deg`` is the direction the light turns towards, seen along the
        light just in front of the mirror: 0 is +x, 90 is up (+y, the side view's up, the
        default), 180 is -x, 270 is down. After a mirror, x, y and z mean the new direction's
        axes, so a second ``turn_deg`` is measured in those. ``shape`` is "ellipse" (the
        default), "round" or "rectangle"; ``diameter_mm`` sizes a round or elliptical face (of
        an ellipse, its minor diameter, across the tilt; along it the face is sqrt(2) times
        longer) and ``width_mm`` (across the tilt) and ``length_mm`` (along it) a rectangular
        one; each is 0.1 to 3000 mm (defaults 25.4, 25.4 and 36). Settings left out keep their
        defaults. ``label`` names the mirror.

        A flat mirror is not the aperture stop and not the back aperture. Like an aperture it has
        no thickness, so it may go into a locked gap or inside an assembly. The result includes
        ``new_element_index``.

        A curved mirror (#373): give ``radius_mm``, the radius of curvature at the vertex,
        positive for a concave mirror (it focuses the light, focal length radius_mm / 2),
        negative for a convex one, and ``conic`` its conic constant (0 a sphere, the default;
        -1 a paraboloid; below -1 a hyperboloid). It is round and at normal incidence (it sends
        the light straight back: tilted curved mirrors are not supported yet), traced exactly,
        and the design stays straight: z goes on increasing along the light behind it, as if
        the light passed through, so a concave mirror is to the analyses a lens of focal length
        radius_mm / 2 with a mirror's aberrations. It may be the aperture stop (a telescope's
        primary), never the back aperture, and is placed as a lens is (not into a locked gap).

        An off-axis parabola (OAP, #376): give ``off_axis_deg``, its off-axis angle (0.5 to
        150; 90 for the usual OAP), and ``reflected_focal_length_mm`` (RFL, as vendors list it,
        from the face to the focus) or ``radius_mm`` (the parent's vertex radius, twice the
        parent focal length). It turns the path by the off-axis angle towards ``turn_deg``, as a
        fold mirror at half that incidence would, and focuses collimated light at its RFL (its
        focal length in ``get_design``; ``parent_focal_length_mm`` is listed too). It is round
        (``diameter_mm``), conic -1, concave. ``collimates`` true turns it round: light from
        its focus leaves along its parent's axis, collimated (the second OAP of a pair).

        A catalogue off-axis parabola (#481): give ``part_number`` (find them with
        ``search_lenses``, category "Off-axis parabolas"; ``vendor`` only if two vendors use
        the number). Its size, focal length and angle are the part's, so only ``turn_deg``,
        ``label`` and ``collimates`` may go with it; ``get_design`` names the part. Changing its
        shape later with ``set_mirror`` makes it a mirror of no part.
        """
        settings = _given(
            incidence_deg=incidence_deg,
            turn_deg=turn_deg,
            shape=shape,
            diameter_mm=diameter_mm,
            width_mm=width_mm,
            length_mm=length_mm,
            label=label,
            radius_mm=radius_mm,
            conic=conic,
            off_axis_deg=off_axis_deg,
            reflected_focal_length_mm=reflected_focal_length_mm,
            collimates=collimates,
        )
        self.model.add_mirror(part_number, vendor, **settings)
        return {**self.get_design(), "new_element_index": len(self.model.state.elements) - 1}

    def insert_mirror(
        self,
        z_mm: float,
        incidence_deg: float | None = None,
        turn_deg: float | None = None,
        shape: str | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        length_mm: float | None = None,
        label: str | None = None,
        radius_mm: float | None = None,
        conic: float | None = None,
        off_axis_deg: float | None = None,
        reflected_focal_length_mm: float | None = None,
        collimates: bool | None = None,
        part_number: str | None = None,
        vendor: str | None = None,
    ) -> dict:
        """Put a flat fold mirror where the axis meets its face at ``z_mm``, along the light.

        It goes into the free position nearest ``z_mm`` (it may be in front of or between
        lenses, and into a locked gap or an assembly, moving nothing). All the settings are as
        for ``add_mirror``, which see: the design stays straight, positions stay distances
        along the path, and 0 is +x and 90 up for ``turn_deg``. ``part_number`` (and ``vendor``)
        place a catalogue off-axis parabola, as for ``add_mirror``. The result includes
        ``new_element_index``.
        """
        settings = _given(
            incidence_deg=incidence_deg,
            turn_deg=turn_deg,
            shape=shape,
            diameter_mm=diameter_mm,
            width_mm=width_mm,
            length_mm=length_mm,
            label=label,
            radius_mm=radius_mm,
            conic=conic,
            off_axis_deg=off_axis_deg,
            reflected_focal_length_mm=reflected_focal_length_mm,
            collimates=collimates,
        )
        new_mirror = self.model.make_mirror(z_mm, part_number, vendor, **settings)
        return self._place(new_mirror, float(z_mm), "A fold mirror does not fit anywhere")

    def set_mirror(
        self,
        element: int | str,
        incidence_deg: float | None = None,
        turn_deg: float | None = None,
        shape: str | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        length_mm: float | None = None,
        label: str | None = None,
        radius_mm: float | None = None,
        conic: float | None = None,
        off_axis_deg: float | None = None,
        reflected_focal_length_mm: float | None = None,
        collimates: bool | None = None,
    ) -> dict:
        """Change a fold mirror's settings; the ones left out (null) stay as they are.

        ``element`` is the mirror's index or id. The settings, and their limits, are those of
        ``add_mirror``. The sizes of the shapes not in use are kept, so changing the shape back
        restores them. ``label`` "" removes the name. Nothing changes if a setting is refused.

        ``radius_mm`` makes a flat mirror curved (at normal incidence and round, unless the
        request says otherwise, which is refused) or changes a curved one's radius; 0 makes a
        curved mirror flat again (at 45 degrees unless ``incidence_deg`` is given).
        ``off_axis_deg`` above 0 makes the mirror an off-axis parabola keeping its radius (the
        parent's), 0 puts one back on the axis; ``reflected_focal_length_mm`` sets the radius
        for that RFL at its (new) off-axis angle.
        """
        element_index = self._element_index(element)
        settings = _given(
            incidence_deg=incidence_deg,
            turn_deg=turn_deg,
            shape=shape,
            diameter_mm=diameter_mm,
            width_mm=width_mm,
            length_mm=length_mm,
            label=label,
            radius_mm=radius_mm,
            conic=conic,
            off_axis_deg=off_axis_deg,
            reflected_focal_length_mm=reflected_focal_length_mm,
            collimates=collimates,
        )
        if settings.get("radius_mm") == 0.0:
            settings["radius_mm"] = None  # flat
        self.model.set_mirror(element_index, **settings)
        return self.get_design()

    def set_mirror_scan(
        self,
        element: int | str,
        scanning: bool = True,
        max_angle_deg: float | None = None,
        angle_count: int | None = None,
        pivot_depth_mm: float | None = None,
    ) -> dict:
        """Make a flat mirror a scanner (a galvo part way along the path), change its scan, or
        stop it (``scanning`` false).

        The mirror turns about the line in its face across the tilt, so it scans in its own
        plane of incidence: unfolded, the light after it turns towards the mirror's
        ``turn_deg`` direction (90: up). ``max_angle_deg`` is the optical angle each way (twice
        the mirror's turn; 0 to 45, default 5), ``angle_count`` the number of angles from
        -max to +max (1 to 11, default 3), ``pivot_depth_mm`` how far behind the face it turns
        (0 to 50, default 0). Left out: kept (or the default).

        Scan positions are fields: while a mirror scans, the fields are every input beam at
        every scan position at every wavelength, and each field's ``scan_angles_deg`` gives
        every scanner's optical angle (in the order the light meets them; see ``get_design`` for
        the scanners' names; ``fast_scanner`` is the one sweeps turn). Analyses of one field use the
        selected one; those "against field" are against scan angle, the **fast** scanner's
        (``get_design``'s ``fast_scanner``: a resonant scanner, the first mirror of a
        close-coupled pair, a much smaller galvo, else the first on the path), and a
        two-dimensional scan has its angle in y and the first other scanner's in x. Fields
        cannot then be added or removed; a value set on a field (``set_field``) is set at
        every scan position of its beam. At most 100 fields. Not with the scan mirror on the
        source plane or a light guide; a design with one cannot be saved as ZMX yet.
        """
        element_index = self._element_index(element)
        settings = _given(
            max_angle_deg=max_angle_deg, angle_count=angle_count, pivot_depth_mm=pivot_depth_mm
        )
        self.model.set_mirror_scan(element_index, bool(scanning), **settings)
        return self.get_design()

    def set_scan_pattern(self, pattern: str) -> dict:
        """Choose which combinations of two or more scanning mirrors' angles are
        fields: "lines_and_outline" (the default: each mirror swept with the others at 0, and the
        outline of the scan, its whole perimeter for two), "lines_and_corners" (the lines and
        the corners only) or "grid" (every combination). The corners are always there. With
        5 angles each, two mirrors give 21, 13 or 25 positions."""
        self.model.set_scan_pattern(pattern)
        return self.get_design()

    def get_position_in_space(self, z_mm: float, x_mm: float = 0.0, y_mm: float = 0.0) -> dict:
        """Where a point of the straight design is in space once the fold mirrors bend the path.

        Give ``z_mm``, the distance along the light, and ``x_mm`` and ``y_mm``, the point's
        position across the path at that distance, in the axes there (after a mirror these
        are the axes of the new direction, which a mirror turns over: see ``add_mirror``).
        The result's ``x_mm``, ``y_mm`` and ``z_mm`` are in space, where the path starts out
        along +z with y up and the first leg is the same as the design's own. ``leg`` is how
        many mirrors the point is behind: a point exactly at a mirror's ``z`` counts as
        behind it (on the axis the position is the same on both sides). With no mirrors the
        position is the one given.
        """
        for name, value in (("z_mm", z_mm), ("x_mm", x_mm), ("y_mm", y_mm)):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        legs = fold_path.legs(self.model.state)
        x_space, y_space, z_space = fold_path.to_space(legs, x_mm, y_mm, z_mm)
        return {
            "x_mm": _position(x_space),
            "y_mm": _position(y_space),
            "z_mm": _position(z_space),
            "leg": leg_of(self.model.state, z_mm),
        }


def leg_of(state: OpticalState, z_mm: float) -> int:
    """How many fold mirrors a point at ``z_mm`` along the path is behind (see ``to_space``)."""
    return sum(1 for mirror in fold_path.mirrors_of(state) if mirror.z <= z_mm)


def _given(**settings: object) -> dict:
    """The settings that were given: those that are not None (None means "leave as it is")."""
    return {name: value for name, value in settings.items() if value is not None}


def _position(value: float) -> float | None:
    """A coordinate rounded for sending, with no negative zero (from rounding off a tiny one)."""
    number = json_number(float(value))
    return None if number is None else number + 0.0
