"""The ``Bench`` methods for mirrors (flat fold mirrors and curved ones, #373), and for asking
where a point is in space.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. A fold mirror
is an element of the bench like a lens, so the methods for moving, deleting, gaps and
assemblies work on it too. The design stays a straight path: ``z`` is the distance along the
light, a mirror changes no distance or result (but its edge blocks light that misses it), and
``position_in_space`` says where a point of that path is once the mirrors have folded it. The
rules and limits are those of ``raycrafter.core.fold_mirrors``.

Light turns towards ``turn_deg`` seen along the light in front of the mirror: 0 is +x, 90 is
+y, 180 is -x and 270 is -y. The angle of incidence is the angle between the light and
the mirror's normal: at 45 degrees the path turns by 90 degrees.

A curved mirror has a ``radius_mm`` (positive concave, so it focuses: focal length radius / 2)
and a ``conic`` constant (0 sphere, -1 paraboloid). It is round and at normal incidence for now:
it sends the light back, and the design goes on straight behind it.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> _ = bench.add_paraxial_lens(100.0)
>>> mirror = bench.add_mirror(incidence_deg=45.0, turn_deg=90.0, z_mm=150.0)
>>> mirror.kind, mirror.index, mirror.front_z_mm
('fold_mirror', 1, 150.0)
>>> bench.position_in_space(200.0)  # 50 mm past the mirror, which has turned the light to +y
(0.0, 50.0, 150.0)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


class FoldMirrorMethods:
    """Adding, setting and locating fold mirrors, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

        def element(self, element: int | str) -> ElementInfo: ...

    def add_mirror(
        self,
        z_mm: float | None = None,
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
    ) -> ElementInfo:
        """Put a mirror on the bench (a flat fold mirror, or a curved one with ``radius_mm``) and
        return its snapshot.

        The design stays straight: ``z`` is the distance along the light, also behind the
        mirror, and no focal length, gap or analysis changes because of the fold (the mirror's
        edge blocks the light that misses its face). A mirror is not the aperture stop or the
        back aperture. Like an aperture it has no thickness, so it may go into a locked gap or
        an assembly.

        Parameters
        ----------
        z_mm : float, optional
            Where the axis meets its face, along the light: it goes into the free position
            nearest this z (use ``insert_mirror`` to say it plainly). Without it, just behind
            the last element.
        incidence_deg : float, optional
            The angle between the light and the mirror's normal, 5 to 85, or exactly 0.
            45 (the default) turns the path by 90 degrees; the path turns by 180 minus twice
            this. At 0 (a "Flat mirror", #421) the light goes straight back: the mirror is
            then round and centred, cannot scan, and ``turn_deg`` has no effect.
        turn_deg : float, optional
            The direction the light turns towards, seen along the light in front of the
            mirror: 0 is +x, 90 is +y (the default), 180 is -x, 270 is -y. After a
            mirror the axes are those of the new direction, so a later mirror's ``turn_deg``
            is measured in those.
        shape : str, optional
            "ellipse" (the default), "round" or "rectangle".
        diameter_mm : float, optional
            Of a round face; of an ellipse the minor diameter, across the tilt (along it the
            face is sqrt(2) times longer). 0.1 to 3000 mm; 25.4 by default.
        width_mm, length_mm : float, optional
            Of a rectangular face: across the tilt and along it (25.4 and 36 by default).
        label : str, optional
            A name for the mirror.
        radius_mm : float, optional
            Makes it a curved mirror (#373): the radius of curvature at the vertex, positive for
            a concave mirror (focal length radius_mm / 2), negative for a convex one. It is
            then round and at normal incidence (``incidence_deg`` 0), sends the light back, and
            is placed as a lens is; it may be the aperture stop.
        conic : float, optional
            A curved mirror's conic constant: 0 a sphere (the default), -1 a paraboloid.
        off_axis_deg : float, optional
            Makes it an off-axis parabola (#376) with this off-axis angle (0.5 to 150; 90 is
            the usual): round, conic -1, concave, turning the path by this angle towards
            ``turn_deg``. Its focal length is the reflected focal length.
        reflected_focal_length_mm : float, optional
            Of an off-axis parabola: its reflected focal length (RFL, from the face to the
            focus, as vendors list it), instead of ``radius_mm`` (the parent's radius,
            RFL (1 + cos angle)).
        collimates : bool, optional
            True turns an off-axis parabola round: light from its focus leaves collimated
            along the parent's axis (the second mirror of a pair).
        part_number : str, optional
            A catalogue off-axis parabola (#481), e.g. "MPD129-P01" (find them with
            ``search_lenses``, category "Off-axis parabolas"). Its size, focal length and angle
            are the part's: only ``turn_deg``, ``label`` and ``collimates`` may go with it.
            The element's ``part_number`` and ``vendor`` then name it. Changing its shape with
            ``set_mirror`` makes it a mirror of no part.
        vendor : str, optional
            Only if two vendors use the part number.

        Raises
        ------
        ValueError
            If a setting is outside its limits, the shape is unknown, or the mirror fits
            nowhere.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> mirror = bench.add_mirror(turn_deg=180.0, shape="rectangle", width_mm=30.0)
        >>> mirror.turn_deg, mirror.shape, mirror.width_mm, mirror.length_mm
        (180.0, 'rectangle', 30.0, 36.0)
        """
        settings = _settings(
            incidence_deg,
            turn_deg,
            shape,
            diameter_mm,
            width_mm,
            length_mm,
            label,
            radius_mm,
            conic,
            off_axis_deg,
            reflected_focal_length_mm,
            collimates,
        )
        settings.update(_part(part_number, vendor))
        if z_mm is None:
            result = self._call("add_mirror", **settings)
        else:
            result = self._call("insert_mirror", z_mm=float(z_mm), **settings)
        return self.elements[result["new_element_index"]]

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
    ) -> ElementInfo:
        """Put a flat fold mirror where the axis meets its face at ``z_mm``, along the light.

        It goes into the free position nearest ``z_mm``, in front of, between or behind the
        lenses; check the returned ``front_z_mm``. The settings are those of ``add_mirror``.

        Example
        -------
        >>> bench = Bench()
        >>> bench.insert_mirror(60.0, incidence_deg=30.0).index  # in front of the lens
        0
        """
        settings = _settings(
            incidence_deg,
            turn_deg,
            shape,
            diameter_mm,
            width_mm,
            length_mm,
            label,
            radius_mm,
            conic,
            off_axis_deg,
            reflected_focal_length_mm,
            collimates,
        )
        settings.update(_part(part_number, vendor))
        result = self._call("insert_mirror", z_mm=float(z_mm), **settings)
        return self.elements[result["new_element_index"]]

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
    ) -> ElementInfo:
        """Change a fold mirror's settings and return its snapshot.

        The settings left out (None) stay as they are; those are described in ``add_mirror``.
        The sizes of the shapes not in use are kept. A label of "" removes the name. A
        ``radius_mm`` makes a flat mirror curved (round, at incidence 0); a radius of 0 makes a
        curved mirror flat again (at 45 degrees unless ``incidence_deg`` is given). An
        ``off_axis_deg`` above 0 makes it an off-axis parabola, keeping its radius (the
        parent's) unless ``reflected_focal_length_mm`` is given; 0 puts one back on the axis.

        Raises
        ------
        ValueError
            If the element is not a mirror, or a setting is outside its limits. Nothing
            changes then.

        Example
        -------
        >>> bench = Bench()
        >>> index = bench.insert_mirror(60.0).index
        >>> bench.set_mirror(index, turn_deg=270.0, label="periscope").turn_deg
        270.0
        """
        settings = _settings(
            incidence_deg,
            turn_deg,
            shape,
            diameter_mm,
            width_mm,
            length_mm,
            label,
            radius_mm,
            conic,
            off_axis_deg,
            reflected_focal_length_mm,
            collimates,
        )
        self._call("set_mirror", element=plain_reference(element), **settings)
        return self.element(element)

    def set_mirror_scan(
        self,
        element: int | str,
        scanning: bool = True,
        max_angle_deg: float | None = None,
        angle_count: int | None = None,
        pivot_depth_mm: float | None = None,
    ) -> ElementInfo:
        """Make a flat mirror scan (a galvo part way along the path, #375), change its scan, or
        stop it (``scanning=False``), and return its snapshot.

        It scans in its own plane of incidence: the light after it turns towards the mirror's
        ``turn_deg``. ``max_angle_deg`` is the optical angle each way (twice the mirror's
        turn), ``angle_count`` the number of angles, ``pivot_depth_mm`` how far behind the
        face it turns; left out, kept. The fields become every input beam at every scan
        position at every wavelength (``FieldInfo.scan_angles_deg``, one angle per scanner in path
        order; sweeps and plots against scan angle turn the fast scanner).

        Raises
        ------
        ValueError
            If the element is not a flat mirror, a setting is out of range, the design has the
            scan mirror on the source plane or a light guide, or there would be more than 100
            fields. Nothing changes then.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> index = bench.add_mirror(z_mm=60.0).index
        >>> bench.set_mirror_scan(index, max_angle_deg=4.0).scan["angle_count"]
        3
        >>> [field.scan_angles_deg for field in bench.fields]
        [(-4.0,), (0.0,), (4.0,)]
        """
        settings = {
            name: value
            for name, value in (
                ("max_angle_deg", max_angle_deg),
                ("angle_count", angle_count),
                ("pivot_depth_mm", pivot_depth_mm),
            )
            if value is not None
        }
        self._call(
            "set_mirror_scan", element=plain_reference(element), scanning=scanning, **settings
        )
        return self.element(element)

    def set_scan_pattern(self, pattern: str) -> None:
        """Choose which combinations of two or more scanning mirrors' angles are
        fields: "lines_and_outline" (the default), "lines_and_corners" or "grid"; the corners are
        always there (see ``set_mirror_scan``)."""
        self._call("set_scan_pattern", pattern=pattern)

    def position_in_space(
        self, z_mm: float, x_mm: float = 0.0, y_mm: float = 0.0
    ) -> tuple[float, float, float]:
        """Where a point of the straight design is in space, once the mirrors fold the path.

        Parameters
        ----------
        z_mm : float
            The distance along the light path (the design's own z).
        x_mm, y_mm : float
            The point's position across the path there, in the axes of that stretch of path
            (after a mirror, the new direction's, which a mirror turns over). 0, 0 is the axis.

        Returns
        -------
        tuple of float
            x, y and z in space (mm). Before the first mirror, and with no mirrors, space is
            the design's own coordinates. A point exactly at a mirror's z counts as behind it
            (on the axis the position is the same on both sides).

        Raises
        ------
        ValueError
            If a number is not finite.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_mirror(z_mm=100.0, turn_deg=90.0)  # folds the light to +y
        >>> bench.position_in_space(130.0)
        (0.0, 30.0, 100.0)
        """
        result = self._call(
            "get_position_in_space", z_mm=float(z_mm), x_mm=float(x_mm), y_mm=float(y_mm)
        )
        return result["x_mm"], result["y_mm"], result["z_mm"]


def _part(part_number: str | None, vendor: str | None) -> dict:
    """The catalogue part's keys, if one was given."""
    if part_number is None:
        return {}
    return {"part_number": str(part_number), **({} if vendor is None else {"vendor": str(vendor)})}


def _settings(
    incidence_deg: float | None,
    turn_deg: float | None,
    shape: str | None,
    diameter_mm: float | None,
    width_mm: float | None,
    length_mm: float | None,
    label: str | None,
    radius_mm: float | None = None,
    conic: float | None = None,
    off_axis_deg: float | None = None,
    reflected_focal_length_mm: float | None = None,
    collimates: bool | None = None,
) -> dict:
    """The mirror settings that were given, in plain Python (None means leave as it is)."""
    numbers = {
        "incidence_deg": incidence_deg,
        "turn_deg": turn_deg,
        "diameter_mm": diameter_mm,
        "width_mm": width_mm,
        "length_mm": length_mm,
        "radius_mm": radius_mm,
        "conic": conic,
        "off_axis_deg": off_axis_deg,
        "reflected_focal_length_mm": reflected_focal_length_mm,
    }
    settings: dict = {name: float(value) for name, value in numbers.items() if value is not None}
    if collimates is not None:
        settings["collimates"] = bool(collimates)
    if shape is not None:
        settings["shape"] = str(shape)
    if label is not None:
        settings["label"] = str(label)
    return settings
