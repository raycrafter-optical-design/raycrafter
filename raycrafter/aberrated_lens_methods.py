"""The ``Bench`` methods for a paraxial lens with aberrations (#323): an ideal thin lens plus
the five Seidel wavefront terms, for teaching.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. The lens is a
paraxial lens (``ElementInfo.is_paraxial``) whose ``ElementInfo.aberrations`` gives its full
field and terms (um); the physics is in ``raycrafter.core.aberrated_lens``. The terms are set
in waves at a wavelength (the selected field's unless given) and kept as lengths.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> lens = bench.add_aberrated_lens(100.0, diameter_mm=20.0, w040_waves=1.0, wavelength_nm=500.0)
>>> lens.part_number, lens.aberrations["w040_um"]
('Aberrated f=+100 mm', 0.5)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


def _numbers(**values: float | None) -> dict:
    """The settings that were given, as plain floats (None means leave as it is)."""
    return {name: float(value) for name, value in values.items() if value is not None}


class AberratedLensMethods:
    """Adding a paraxial lens with aberrations and setting its terms, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

        def element(self, element: int | str) -> ElementInfo: ...

    def add_aberrated_lens(
        self,
        focal_length_mm: float,
        front_z_mm: float | None = None,
        diameter_mm: float | None = None,
        full_field_deg: float | None = None,
        w040_waves: float = 0.0,
        w131_waves: float = 0.0,
        w222_waves: float = 0.0,
        w220_waves: float = 0.0,
        w311_waves: float = 0.0,
        wavelength_nm: float | None = None,
        fill: bool = False,
    ) -> ElementInfo:
        """Put a paraxial lens with aberrations on the bench and return its snapshot.

        It focuses as a paraxial lens of ``focal_length_mm`` does, then adds the wavefront
        W = W040 rho^4 + W131 H rho^3 cos(theta) + W222 H^2 rho^2 cos^2(theta) + W220 H^2 rho^2
        + W311 H^3 rho cos(theta), bending each ray by its gradient. rho is the ray's height over
        the lens's semi-aperture, H the tangent of its field angle over that of
        ``full_field_deg`` (5 degrees unless given), theta the angle from the field's direction.
        The field angle is that of the light, seen from the lens's centre: a collimated beam's
        own angle, or the angle of the point the light comes from or converges on (behind
        another lens, say), so the axial beam has H = 0 however it converges. With every term
        0 it is exactly a plain paraxial lens.

        The Seidel analysis (``Bench.seidel()``, ``Bench.plot("seidel")``) reads the terms back
        exactly when the lens is the stop, the light fills the lens and the largest field is the
        full field. Placing the lens changes nothing else. With ``fill=True`` (as "Fill this
        lens" in the window) the lens is also made the aperture stop and the fields fill it
        (``set_stop``, ``set_fields_fill_stop``; another stop is replaced, also with optics in
        front of the lens), and the full field, if not given, is the largest field's angle at the
        lens (10 degrees if every field is on the axis, as the Seidel analysis takes it). Nothing
        is locked: change the beams afterwards and ``Bench.seidel().lens_notes`` says how the
        terms then read. ``fill`` does nothing while the scan mirror is on. Without it the full
        field is 5 degrees unless given.
        Elsewhere the terms mix: away from the stop spherical aberration brings coma,
        astigmatism and distortion (the stop shift). The terms add, but spot sizes, RMS
        wavefront and Strehl ratios do not (spherical aberration is partly balanced by defocus,
        coma by tilt). Two such lenses in contact with opposite terms cancel.

        Parameters
        ----------
        focal_length_mm : float
            Non-zero; negative for a diverging lens.
        front_z_mm, diameter_mm : float, optional
            As for ``add_paraxial_lens``.
        full_field_deg : float, optional
            The field angle at which H = 1 (above 0, below 90 degrees).
        fill : bool
            Also fit the beams to the lens, as above (default False: only the lens is added).
        w040_waves, w131_waves, w222_waves, w220_waves, w311_waves : float
            Spherical aberration, coma, astigmatism, field curvature (sagittal; its Petzval
            part is W220 - W222 / 2) and distortion, in waves at rho = H = 1. Zemax's signs:
            a positive W040 focuses the rim short, as a simple positive lens does.
        wavelength_nm : float, optional
            The waves' wavelength; the selected field's if left out. The terms are kept as
            lengths (um), so at a longer wavelength they are fewer waves.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> lens = bench.add_aberrated_lens(50.0, w131_waves=0.5, wavelength_nm=500.0)
        >>> lens.aberrations["w131_um"]
        0.25
        """
        arguments = _numbers(
            front_z_mm=front_z_mm,
            diameter_mm=diameter_mm,
            full_field_deg=full_field_deg,
            wavelength_nm=wavelength_nm,
        )
        arguments.update(
            _numbers(
                w040_waves=w040_waves,
                w131_waves=w131_waves,
                w222_waves=w222_waves,
                w220_waves=w220_waves,
                w311_waves=w311_waves,
            )
        )
        result = self._call(
            "add_aberrated_lens",
            focal_length_mm=float(focal_length_mm),
            fill=bool(fill),
            **arguments,
        )
        return self.elements[result["new_element_index"]]

    def set_lens_aberrations(
        self,
        element: int | str,
        full_field_deg: float | None = None,
        w040_waves: float | None = None,
        w131_waves: float | None = None,
        w222_waves: float | None = None,
        w220_waves: float | None = None,
        w311_waves: float | None = None,
        wavelength_nm: float | None = None,
        remove: bool = False,
        fill: bool = False,
    ) -> ElementInfo:
        """Set a paraxial lens's aberrations (None keeps a setting) and return its snapshot.

        The settings are those of ``add_aberrated_lens``. A plain paraxial lens becomes one with
        aberrations; ``remove=True`` makes it a plain paraxial lens again.

        Only the lens changes: the stop, beams and positions stay as they are (as ticking
        aberrations on or off in the window). ``fill=True`` also fits the beams to the lens (see
        ``add_aberrated_lens``), as "Fill this lens" does; a ``full_field_deg`` that is given is
        kept.

        Raises
        ------
        ValueError
            If the element is not a paraxial lens, or the full field is not between 0 and 90
            degrees.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> index = bench.add_paraxial_lens(100.0).index
        >>> bench.set_lens_aberrations(index, w222_waves=2.0).part_number
        'Aberrated f=+100 mm'
        >>> bench.set_lens_aberrations(index, remove=True).aberrations is None
        True
        """
        arguments = _numbers(
            full_field_deg=full_field_deg,
            w040_waves=w040_waves,
            w131_waves=w131_waves,
            w222_waves=w222_waves,
            w220_waves=w220_waves,
            w311_waves=w311_waves,
            wavelength_nm=wavelength_nm,
        )
        if remove:
            arguments["remove"] = True
        if fill:
            arguments["fill"] = True
        self._call("set_lens_aberrations", element=plain_reference(element), **arguments)
        return self.element(element)
