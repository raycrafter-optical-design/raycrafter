"""The ``Bench`` methods for editing the fields: the light entering the bench.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. A field
is a beam (an object at infinity: a width, angle, vergence and offset at the source plane)
or, after ``set_finite_object``, a point of a finite object on the source plane (a height
and an NA). ``Bench.fields`` lists them. They are kept apart from ``raycrafter.api`` to keep
that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()
>>> bench.set_field(0, angle_deg=1.0).angle_deg
1.0
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from raycrafter.api import FieldInfo
    from raycrafter.core.state import LightGuide, OpticalState, ScanMirror


class FieldMethods:
    """Adding, removing, selecting and changing fields, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        def _state(self) -> OpticalState: ...

        @property
        def fields(self) -> list[FieldInfo]: ...

        @property
        def selected_field_index(self) -> int: ...

    def set_field(
        self,
        field_index: int,
        diameter_mm: float | None = None,
        angle_deg: float | None = None,
        vergence_dioptres: float | None = None,
        offset_mm: float | None = None,
        wavelength_nm: float | None = None,
        colour: str | None = None,
        height_x_mm: float | None = None,
        height_y_mm: float | None = None,
        numerical_aperture: float | None = None,
        round_across_beam: bool | None = None,
        angle_x_deg: float | None = None,
        offset_x_mm: float | None = None,
    ) -> FieldInfo:
        """Change any of a field's properties; those left out stay as they are.

        Only a field's own kind of property can be set (see ``FieldInfo.kind``): the
        diameter, angle, vergence, offset and ``round_across_beam`` of a beam, or the heights and NA of an object
        point. Both have a wavelength and colour.

        Parameters
        ----------
        field_index : int
            Which field (see ``fields``).
        diameter_mm : float, optional
            Beam diameter at the source plane (see ``source_gap_mm``); must be positive.
        angle_deg : float, optional
            Angle of the beam in y (positive rises); its angle to the axis if ``angle_x_deg`` is 0.
        angle_x_deg : float, optional
            Angle of the beam in x, out of the side view (a tilted galvo's beams from a ZMX file
            have one). The beam's direction is (tan(angle_x_deg), tan(angle_deg), 1), as
            Zemax's field angles are. Many analyses use only its angle to the axis.
        vergence_dioptres : float, optional
            Positive converging, negative diverging, 0 collimated.
        offset_mm : float, optional
            Height of the beam centre above the axis at the source plane.
        offset_x_mm : float, optional
            Its position to the side (x) at the source plane.
        wavelength_nm : float, optional
            Must be positive.
        round_across_beam : bool, optional
            Beam only. True: ``diameter_mm`` is across the beam itself, as for a laser beam
            that a mirror has turned, so a tilted beam fills an ellipse at the source plane,
            ``diameter_mm`` wide and ``diameter_mm`` / cos(angle to the axis) long along the
            projection of its tilt. False (the default): the
            beam is round in the source plane, as when a round iris at right angles to the axis
            cuts it, which is what Zemax does. It has no effect while the fields fill the stop
            or the scan mirror is on. A ZMX file cannot hold it (the export says so).
        colour : str, optional
            A hex colour such as ``"#ff8800"``, or ``"wavelength"`` for the colour of its
            wavelength. Setting one switches ``colour_rule`` to "custom".
        height_x_mm, height_y_mm : float, optional
            Where an object point is on the source plane.
        numerical_aperture : float, optional
            An object point's object-space NA, n sin(theta): above 0 and below the index n
            of the medium the object is in (1 in air).

        Returns
        -------
        FieldInfo
            The field after the change.

        Example
        -------
        >>> bench = Bench()
        >>> bench.set_field(0, angle_deg=2.0, colour="#ff8800").colour
        '#ff8800'
        """
        changes = {
            "diameter_mm": diameter_mm,
            "angle_deg": angle_deg,
            "vergence_dioptres": vergence_dioptres,
            "offset_mm": offset_mm,
            "angle_x_deg": angle_x_deg,
            "offset_x_mm": offset_x_mm,
            "wavelength_nm": wavelength_nm,
            "height_x_mm": height_x_mm,
            "height_y_mm": height_y_mm,
            "numerical_aperture": numerical_aperture,
        }
        arguments: dict[str, float | str | bool] = {
            name: float(value) for name, value in changes.items() if value is not None
        }
        if round_across_beam is not None:
            arguments["round_across_beam"] = bool(round_across_beam)
        if colour is not None:
            arguments["colour"] = colour
        self._call("set_field", field_index=int(field_index), **arguments)
        return self.fields[int(field_index)]

    def set_finite_object(self, finite: bool = True) -> list[FieldInfo]:
        """Make every field a point of a finite object (``finite``), or a beam, and return them.

        A finite object sits on the source plane, which is then the object plane: each field
        is a point at a height there, sending a cone of rays of numerical aperture NA towards
        the first lens. Each field keeps its chief-ray angle, wavelength and colour. If the
        source plane is on the first lens, it is unlocked and moved to the lens's front focal
        plane (or as far forward as there is room).

        Example
        -------
        >>> bench = Bench()
        >>> [field.kind for field in bench.set_finite_object()]
        ['object_point', 'object_point', 'object_point']
        >>> bench.source_z_mm
        0.0
        """
        self._call("set_finite_object", finite=bool(finite))
        return self.fields

    def add_field(self, **changes) -> FieldInfo:
        """Add a field, a copy of the selected one, and select it.

        Starting from a copy means the new field already suits the bench; pass any of the
        ``set_field`` properties to change them at once. A new field is coloured by the
        ``colour_rule``; under "custom" it takes the colour of its wavelength.

        Example
        -------
        >>> bench = Bench()
        >>> new_field = bench.add_field(angle_deg=1.5)
        >>> new_field.index, new_field.angle_deg, new_field.diameter_mm, new_field.selected
        (3, 1.5, 25.0, True)
        """
        previously_selected = self.selected_field_index
        self._call("add_field")
        new_index = len(self.fields) - 1
        if not changes:
            return self.fields[new_index]
        try:
            return self.set_field(new_index, **changes)
        except (ValueError, TypeError):  # a bad value or property name: leave no half-made field
            self.remove_fields([new_index])
            self.select_field(previously_selected)
            raise

    def remove_fields(self, field_indices: list[int]) -> None:
        """Remove fields by index. At least one field always remains (the first, if all
        are listed).

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.add_field(wavelength_nm=486)
        >>> bench.remove_fields([0, 1, 2])
        >>> [field.wavelength_nm for field in bench.fields]
        [486.0]
        """
        self._call("remove_fields", field_indices=[int(index) for index in field_indices])

    def set_field_wavelengths(self, wavelengths_nm: list[float]) -> list[FieldInfo]:
        """Give every angle (or object point) every one of these wavelengths, in nm, and
        return the fields.

        Fields that differ only in wavelength are one position. Each position becomes one field
        per wavelength given, ordered by position and then by wavelength, so every combination
        is traced. A field at a wavelength that is kept keeps its values; a new field is a copy
        of its position's first field. Under a scan mirror its angles take the wavelengths. With
        several angles and several wavelengths the automatic colour rule colours by wavelength.

        Raises
        ------
        ValueError
            If none is given, one is not positive or is repeated, or a black box has no data at
            one; nothing is changed then.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.add_field(angle_deg=2.0)
        >>> [(f.angle_deg, f.wavelength_nm) for f in bench.set_field_wavelengths([486, 656])]
        [(0.0, 486.0), (0.0, 656.0), (2.0, 486.0), (2.0, 656.0)]
        """
        self._call("set_field_wavelengths", wavelengths_nm=[float(w) for w in wavelengths_nm])
        return self.fields

    def select_field(self, field_index: int) -> None:
        """Choose the field that autofocus and the single-field analyses use by default."""
        self._call("select_field", field_index=int(field_index))

    @property
    def colour_rule(self) -> str:
        """How the fields are coloured (see ``set_colour_rule``)."""
        return str(self._state().colour_rule)

    @property
    def colour_rule_automatic(self) -> bool:
        """True while the colour rule follows the fields (see ``set_colour_rule``)."""
        return bool(self._state().colour_rule_automatic)

    def set_colour_rule(self, rule: str) -> list[FieldInfo]:
        """Choose how all the fields are coloured, and return them.

        Parameters
        ----------
        rule : str
            "auto" (the default of a new bench): by angle (or object point position) while
            there is one wavelength and several angles, by wavelength otherwise, until the
            bench has several of both: it then colours by wavelength and stops following
            the fields for good. Choosing any other rule, or giving a field a colour, stops it
            too; "auto" starts it again.
            "wavelength"; "angle", by beam angle or object point position;
            "offset", by beam offset (beams only); or "custom", each field's own colour.
            Switching to "custom" keeps the colours shown; choosing another rule discards
            the fields' own colours.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.add_field(angle_deg=2.0)
        >>> [field.colour for field in bench.set_colour_rule("angle")]
        ['#0b4e9e', '#0b4e9e', '#0b4e9e', '#288009']
        """
        self._call("set_colour_rule", rule=str(rule))
        return self.fields

    @property
    def beam_profile(self) -> str:
        """Whether the beams are "uniform" or "gaussian" (see ``set_beam_profile``)."""
        return str(self._state().beam_profile)

    @property
    def gaussian_fill_factor(self) -> float:
        """How much a Gaussian beam fills its edge (see ``set_beam_profile``)."""
        return float(self._state().gaussian_fill_factor)

    def set_beam_profile(
        self, profile: str | None = None, fill_factor: float | None = None
    ) -> None:
        """Make the beams "uniform" (the default) or "gaussian", and set how much a Gaussian
        beam fills the edge that cuts it; leave out what is not to change.

        A Gaussian beam is cut off at its edge: the beam's width, the stop while the fields
        fill it, or a scan mirror at rest. ``fill_factor`` is its 1/e^2 diameter over the
        edge's diameter, from 0.1 to 10: 1 (the default) cuts it at the 1/e^2 radius, above 1
        overfills the edge, below 1 underfills it. Spot sizes, best focus, the shares of light
        and the diffraction results (MTF, PSF, Strehl ratio, wavefront error) then count each
        ray by its brightness. Object points stay uniform, and the Airy radius is that of an
        evenly lit pupil.

        Raises
        ------
        ValueError
            If there is no such profile, or the fill factor is out of range.

        Example
        -------
        >>> bench = Bench()  # its beams are Gaussian
        >>> gaussian = bench.spots()[0].rms_radius
        >>> bench.set_beam_profile("uniform")
        >>> bench.beam_profile, bool(bench.spots()[0].rms_radius > gaussian)
        ('uniform', True)
        """
        self._call(
            "set_beam_profile",
            profile=None if profile is None else str(profile),
            fill_factor=None if fill_factor is None else float(fill_factor),
        )

    @property
    def scan_mirror(self) -> ScanMirror:
        """A copy of the scan mirror's settings (see ``set_scan_mirror``)."""
        return self._state().scan_mirror

    def set_scan_mirror(
        self,
        enabled: bool = True,
        minor_diameter_mm: float | None = None,
        thickness_mm: float | None = None,
        max_scan_angle_deg: float | None = None,
        angle_count: int | None = None,
        underfilled: bool | None = None,
        laser_diameter_mm: float | None = None,
    ) -> None:
        """Scan the beams with a mirror on the source plane, or stop doing so.

        By default the mirror is overfilled by the laser, so its outline sets each beam (see
        ``underfilled`` for the other case); switching it on
        makes the beam profile Gaussian (see ``set_beam_profile``). While it is on, the
        fields are its scan: ``angle_count`` angles out to ``max_scan_angle_deg`` on each
        side, each at every wavelength. Switching it on takes these and the minor diameter
        from the fields unless they are given, and replaces the fields; switching it off
        leaves them as ordinary beams. The ZMX export leaves the mirror out (and says so).

        Parameters
        ----------
        enabled : bool
            Whether there is a mirror.
        minor_diameter_mm : float, optional
            The short axis of the elliptical face: the beams' width out of the side view.
            The face is the square root of 2 times as long, so a beam at angle a is that
            length times the cosine of 45 + a / 2 degrees wide along the scan.
        thickness_mm : float, optional
            The mirror turns about an axis half of this behind its face (at first 0).
        max_scan_angle_deg : float, optional
            Optical angle of the outermost beams to the axis: twice the mirror's turn, so
            twice a galvo's mechanical angle.
        angle_count : int, optional
            How many angles, evenly spread; an odd number includes 0.
        underfilled : bool, optional
            True: the laser is narrower than the face, ``laser_diameter_mm`` across and round
            across itself at every angle, as a mirror leaves a laser beam; the face clips it
            only where it is too small, and the beams have the laser's diameter. False (at
            first): the laser overfills the face, whose outline sets the beams.
        laser_diameter_mm : float, optional
            The underfilled laser's diameter (at first 4 mm); unused while overfilled.

        Raises
        ------
        ValueError
            If a value is out of range, or the design has object points.

        Example
        -------
        >>> bench = Bench()
        >>> bench.set_scan_mirror(max_scan_angle_deg=6.0, angle_count=5)
        >>> sorted({field.angle_deg for field in bench.fields})  # at each of the 3 wavelengths
        [-6.0, -3.0, 0.0, 3.0, 6.0]
        >>> bench.set_scan_mirror(False)
        >>> len(bench.fields), bench.scan_mirror.enabled
        (15, False)
        """
        settings = {
            "minor_diameter_mm": minor_diameter_mm,
            "thickness_mm": thickness_mm,
            "max_scan_angle_deg": max_scan_angle_deg,
            "angle_count": angle_count,
            "underfilled": None if underfilled is None else bool(underfilled),
            "laser_diameter_mm": laser_diameter_mm,
        }
        arguments = {name: value for name, value in settings.items() if value is not None}
        self._call("set_scan_mirror", enabled=bool(enabled), **arguments)

    @property
    def light_guide(self) -> LightGuide | None:
        """A copy of the light guide's settings, None for none (see ``set_light_guide``)."""
        return self._state().light_guide

    def set_light_guide(
        self,
        enabled: bool = True,
        diameter_mm: float | None = None,
        numerical_aperture: float | None = None,
        rays: str | None = None,
    ) -> None:
        """Put the end of a light guide (an optical fibre, a fibre bundle, a liquid light
        guide) on the source plane, change it, or take it away (``enabled`` false).

        Its core is a disc ``diameter_mm`` across, centred on the axis, and every point of it
        sends out a cone of NA ``numerical_aperture`` (n sin(theta) in the medium there):
        Gaussian across the cone by default, its edge at the fill factor times the 1/e^2
        radius, or uniform (``set_beam_profile``). While it is on, the fields are object points
        at the core's centre and on its rim above and below the axis, at every wavelength;
        their heights and NA cannot be set on their own, and points cannot be added or removed
        (``set_field_wavelengths`` adds wavelengths). Switching it on makes the fields object
        points (moving the source plane in front of the first lens if needed) and the profile
        Gaussian; switching it off puts back the fields it stood in for. The light
        delivered (``light_delivered``) then samples the core and the guide's cone. What is
        left out is kept (a new guide: 0.2 mm, NA 0.22, ``rays`` "points").

        ``rays`` is what is drawn, not the light delivered: "points" (a cone from each of three
        points of the core) or "directions" (three beams, each from across the whole core: one
        straight ahead, two at the cone's edge, up and down). Rays of one beam run parallel, so
        a lens focuses each beam to a point: in Koehler illumination they show where the field
        diaphragm is imaged, the other set of conjugate planes.

        Raises
        ------
        ValueError
            If the diameter (0.001 to 50 mm) or NA is out of range, or the NA is not less
            than the index of the medium at the source plane.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.add_lens("ACT508-200-A")
        >>> bench.set_light_guide(diameter_mm=0.4, numerical_aperture=0.39)
        >>> sorted({field.height_y_mm for field in bench.fields})  # at each wavelength
        [-0.2, 0.0, 0.2]
        """
        arguments = {
            name: value
            for name, value in (
                ("diameter_mm", diameter_mm),
                ("numerical_aperture", numerical_aperture),
                ("rays", rays),
            )
            if value is not None
        }
        self._call("set_light_guide", enabled=bool(enabled), **arguments)

    @property
    def rays_per_field(self) -> int:
        """How many rays are drawn across each field (see ``set_rays_per_field``)."""
        return self._state().rays_per_field

    def set_rays_per_field(self, ray_count: int) -> None:
        """Draw this many rays across every field: an odd number from 3 to 31.

        This changes the ray drawing only (the window's side view and the report's ray
        diagram), not the spot diagram or any analysis.

        Example
        -------
        >>> bench = Bench()
        >>> bench.set_rays_per_field(11)
        >>> bench.rays_per_field
        11
        """
        self._call("set_rays_per_field", ray_count=int(ray_count))
