"""The ``Bench`` methods for a datasheet objective (#355): the aplanatic virtual objective.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. The objective
is a paraxial lens (``ElementInfo.is_paraxial``) whose ``ElementInfo.objective`` gives its
datasheet values; the physics is in ``raycrafter.core.objective``, which a script can also call
directly to trace given rays through an objective (``AplanaticObjective.trace``: the pupil
mapping, the exit rays and ``opd_mm``).

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> objective = bench.add_objective(9.0, 0.8)
>>> objective.part_number, objective.provenance
('Objective f=9 mm NA 0.8', 'datasheet-only')
>>> objective.objective["numerical_aperture"], objective.clear_diameter_mm
(0.8, 14.4)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


def _given(**values: object) -> dict:
    """The settings that were given (None means leave as it is, or not stated)."""
    return {name: value for name, value in values.items() if value is not None}


class ObjectiveMethods:
    """Adding a datasheet objective and changing its values, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

        def element(self, element: int | str) -> ElementInfo: ...

    def add_objective(
        self,
        focal_length_mm: float,
        numerical_aperture: float,
        immersion_index: float = 1.0,
        working_distance_mm: float | None = None,
        pupil_diameter_mm: float | None = None,
        pupil_distance_mm: float | None = None,
        field_limit: dict | None = None,
        front_z_mm: float | None = None,
        label: str = "",
        to_sample: bool | None = None,
    ) -> ElementInfo:
        """Put a datasheet objective on the bench and return its snapshot.

        An aplanatic virtual objective made of the datasheet's numbers, with no lenses and the
        provenance "datasheet-only". It maps each ray from the object by the Abbe sine
        condition (height n f sin(theta) at the back aperture, not an ideal lens's f tan(theta)),
        so the back aperture is 2 f NA whatever the immersion, there is no coma linear in the
        field and the wavefront is a perfect objective's: the wavefront, Strehl, PSF and MTF
        analyses work on it. The light leaves collimated, tilted by atan(object height / f).
        It is a paraxial lens of focal length ``focal_length_mm`` at its principal plane, whose
        object focus is n f in front of it.

        With ``to_sample`` (or turned round later, ``flip_lens``) it sends light to a sample behind
        it instead, as in a scanning microscope: parallel light comes to a focus n f behind it, n
        being the index of that gap, with the wavefront error it came with. Its NA and back aperture
        stop what they would in a real one. ``ElementInfo.flipped`` is then True.

        It cannot be the stop, be written
        to a ZMX file or have a Seidel analysis. Refractive only: no dispersion, transmission
        loss, apodisation or polarisation.

        Its object medium is the gap on its front, which you fill with the immersion medium
        (``set_source_medium``, ``set_gap_medium``); ``summary`` warns until the index matches.

        Parameters
        ----------
        focal_length_mm : float
            Positive: the stated focal length (tube lens / magnification, in air).
        numerical_aperture : float
            Above 0 and below ``immersion_index``.
        immersion_index : float
            The index of the object's medium: 1 air, 1.333 water, 1.515 oil.
        working_distance_mm : float, optional
            Object plane to the objective's front; drawn there, and checked (below n f
            cos(theta_max)).
        pupil_diameter_mm : float, optional
            The back aperture's diameter (default 2 f NA).
        pupil_distance_mm : float, optional
            The back aperture's distance from the principal plane, away from the sample (default f, the back focal
            plane, which makes the objective telecentric in object space).
        field_limit : dict, optional
            How much of the NA cone an off-axis object point sends in. Left out:
            ``{"type": "Automatic"}``, a front aperture estimated from f, NA and working
            distance (a field radius of 0.061 f) that follows changes to them;
            ``{"type": "none"}`` for no limit; or
            ``{"type": "FrontAperture", "diameter_mm": ..., "distance_mm": ...}`` or
            ``{"type": "FieldFalloff", "heights_mm": [0, ...], "shares": [1, ...]}``. One fitted
            to a measured fall-off is calibrated, not independent.
        front_z_mm : float, optional
            Where the principal plane goes. Left out: on an empty bench n f past the source
            plane, so that the object plane is the source plane; otherwise just after the last
            element.
        label : str
            A name to show instead of "Objective f=... NA ...".
        to_sample : bool, optional
            True if its light goes to the sample, False if it comes from there. Left out: to the
            sample if the light is beams and a lens or a mirror is in front of it.

        Raises
        ------
        ValueError
            For values an objective cannot have, or no room on the bench.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> bench.add_objective(9.0, 0.95, 1.333, working_distance_mm=2.0).front_z_mm
        11.997
        """
        arguments = _given(
            immersion_index=float(immersion_index),
            working_distance_mm=working_distance_mm,
            pupil_diameter_mm=pupil_diameter_mm,
            pupil_distance_mm=pupil_distance_mm,
            field_limit=field_limit,
            front_z_mm=front_z_mm,
            to_sample=to_sample,
        )
        result = self._call(
            "add_objective",
            focal_length_mm=float(focal_length_mm),
            numerical_aperture=float(numerical_aperture),
            label=label,
            **arguments,
        )
        return self.elements[result["new_element_index"]]

    def set_objective(
        self,
        element: int | str,
        focal_length_mm: float | None = None,
        numerical_aperture: float | None = None,
        immersion_index: float | None = None,
        working_distance_mm: float | None = None,
        pupil_diameter_mm: float | None = None,
        pupil_distance_mm: float | None = None,
        field_limit: dict | None = None,
        remove_field_limit: bool = False,
        reset_pupil: bool = False,
    ) -> ElementInfo:
        """Change a datasheet objective's values (None keeps one) and return its snapshot.

        The values are those of ``add_objective``. The principal plane stays where it is.
        ``remove_field_limit`` turns the field limit off, ``reset_pupil`` goes back to the
        default back aperture (2 f NA across, at the back focal plane).

        Raises
        ------
        ValueError
            If the element is not a datasheet objective, or a value is not valid. Nothing is
            changed then.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> index = bench.add_objective(9.0, 0.8).index
        >>> bench.set_objective(index, numerical_aperture=0.5).part_number
        'Objective f=9 mm NA 0.5'
        """
        arguments = _given(
            focal_length_mm=focal_length_mm,
            numerical_aperture=numerical_aperture,
            immersion_index=immersion_index,
            working_distance_mm=working_distance_mm,
            pupil_diameter_mm=pupil_diameter_mm,
            pupil_distance_mm=pupil_distance_mm,
            field_limit=field_limit,
        )
        self._call(
            "set_objective",
            element=plain_reference(element),
            remove_field_limit=bool(remove_field_limit),
            reset_pupil=bool(reset_pupil),
            **arguments,
        )
        return self.element(element)
