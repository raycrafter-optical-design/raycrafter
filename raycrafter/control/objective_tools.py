"""The agent tools for a datasheet objective (#355).

``DesignTools`` (``raycrafter.control.tools``) inherits these. The objective is the aplanatic
virtual objective of ``raycrafter.core.objective``, made of datasheet values, with no lenses. A
refused request raises the core's ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from raycrafter.control.medium_tools import says_where_medium_ends
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.objective_field_limit import field_limit_from_dict
from raycrafter.core.placement import light_goes_to_sample_at
from raycrafter.core.state import PlacedLens


class ObjectiveTools:
    """Adding a datasheet objective and changing its values, for ``DesignTools``."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

        def _place(self, new_element, front_z_mm: float, no_room_message: str) -> dict: ...

        def _append(self, new_element) -> dict: ...

    @says_where_medium_ends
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
    ) -> dict:
        """Place a datasheet objective (#355): an aplanatic virtual objective made of the
        datasheet's numbers, with no lenses and the provenance "datasheet-only". It collects light
        from a sample in front of it or, turned round (``to_sample``, or ``flip_lens`` later; then
        ``flipped`` is true), sends light to a sample behind it, as in a scanning microscope.

        It maps each ray from the object by the Abbe sine condition (height n f sin(theta), not
        an ideal lens's f tan(theta)), so its back aperture is 2 f NA whatever the immersion,
        has no coma linear in the field, a perfect focus on the axis and the wavefront of a
        perfect objective: the wavefront, Strehl, PSF and MTF analyses work on it. Collected light
        leaves collimated, tilted by atan(object height / f); light that arrives (nearly) parallel
        goes to its focus with the wavefront error it came with, less what the NA and the back
        aperture stop. It is a paraxial lens of focal
        length ``focal_length_mm`` (the tube lens's over the magnification, in air) at its
        principal plane ``front_z_mm``, whose object focus is n f in front of it (behind it with
        ``to_sample``); it is not an aberrated lens, cannot be the stop, be exported to ZMX or have a
        Seidel analysis. Refractive only: no dispersion, transmission loss, apodisation or
        polarisation. Its true object medium is the gap on its front: fill it with the
        immersion medium (``set_source_medium`` or ``set_gap_medium``; ``get_summary`` warns
        until then).

        Parameters
        ----------
        focal_length_mm : float
            Positive: the stated focal length (tube lens / magnification).
        numerical_aperture : float
            Above 0 and below ``immersion_index``.
        immersion_index : float
            The index of the object's medium: 1 air, 1.333 water, 1.515 oil.
        working_distance_mm : float, optional
            From the object plane to the objective's front (drawn there, and checked: it must be
            under n f cos(theta_max)).
        pupil_diameter_mm : float, optional
            The back aperture's diameter; 2 f NA if left out.
        pupil_distance_mm : float, optional
            Where the back aperture is, from the principal plane away from the sample; f (the back focal plane, so
            telecentric in object space) if left out.
        field_limit : dict, optional
            How much of the NA cone an off-axis object point sends in. Left out:
            ``{"type": "Automatic"}``, a front aperture estimated from f, NA and working
            distance (a field radius of 0.061 f, field number 22 at a 180 mm tube lens) that
            follows changes to them. ``{"type": "none"}`` for no limit, or a front aperture or
            tabulated fall-off, as
            ``{"type": "FrontAperture", "diameter_mm": ..., "distance_mm": ...}`` or
            ``{"type": "FieldFalloff", "heights_mm": [0, ...], "shares": [1, ...]}``. A fitted
            one is calibrated, not independent.
        front_z_mm : float, optional
            Where the principal plane goes. With none: on an empty bench, n f in front of the
            source plane so that the object plane is the source plane; otherwise just after the
            last element, as ``add_paraxial_lens``.
        label : str
            The name to show instead of "Objective f=... NA ...".
        to_sample : bool, optional
            True if its light goes to the sample, false if it comes from there. Left out: to the
            sample if the light is beams and a lens or a mirror is in front of it.

        The result includes ``new_element_index``.
        """
        objective = self._objective(
            focal_length_mm,
            numerical_aperture,
            immersion_index,
            working_distance_mm,
            pupil_diameter_mm,
            pupil_distance_mm,
            {"type": "Automatic"} if field_limit is None else field_limit,
        )
        state = self.model.state
        if to_sample is None:
            to_sample = light_goes_to_sample_at(
                state, math.inf if front_z_mm is None else float(front_z_mm)
            )
        new_lens = self.model.make_objective(objective, label=label.strip(), to_sample=to_sample)
        if front_z_mm is None:
            if state.elements:  # just after the last one; refused by a locked image gap
                return self._append(new_lens)
            front_z_mm = state.source_z + objective.object_sphere_radius_mm
        return self._place(new_lens, front_z_mm, "An objective does not fit anywhere")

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
    ) -> dict:
        """Change a datasheet objective's values; null keeps a value (see ``add_objective``). It faces
        the way it did (``flip_lens`` turns it round).

        The principal plane stays where it is (the object focus moves if the focal length or
        index changes). ``remove_field_limit`` turns the field limit off, ``reset_pupil`` goes
        back to the defaults of the back aperture's diameter and distance. Refused for any
        other element, and for values the objective cannot have (nothing is changed then).
        """
        element_index = self._element_index(element)
        lens = self.model.state.elements[element_index]
        if not isinstance(lens, PlacedLens) or lens.objective is None:
            raise ValueError(f"{lens.name} is not a datasheet objective")
        current = lens.objective
        values = dict(
            focal_length_mm=focal_length_mm,
            numerical_aperture=numerical_aperture,
            object_index=immersion_index,
            working_distance_mm=working_distance_mm,
            pupil_diameter_mm=pupil_diameter_mm,
            pupil_distance_mm=pupil_distance_mm,
        )
        changes: dict[str, Any] = {
            name: float(value) for name, value in values.items() if value is not None
        }
        if reset_pupil:
            changes.update(pupil_diameter_mm=None, pupil_distance_mm=None)
        if remove_field_limit:
            changes["field_limit"] = None
        elif field_limit is not None:
            changes["field_limit"] = field_limit_from_dict(field_limit)
        self.model.set_objective(element_index, replace(current, **changes))
        return self.get_design()

    @staticmethod
    def _objective(
        focal_length_mm: float,
        numerical_aperture: float,
        immersion_index: float,
        working_distance_mm: float | None,
        pupil_diameter_mm: float | None,
        pupil_distance_mm: float | None,
        field_limit: dict | None,
    ) -> AplanaticObjective:
        """The objective of these settings (``ValueError`` for values it cannot have)."""

        def plain(value: float | None) -> float | None:
            return None if value is None else float(value)

        return AplanaticObjective(
            focal_length_mm=float(focal_length_mm),
            numerical_aperture=float(numerical_aperture),
            object_index=float(immersion_index),
            working_distance_mm=plain(working_distance_mm),
            pupil_diameter_mm=plain(pupil_diameter_mm),
            pupil_distance_mm=plain(pupil_distance_mm),
            field_limit=field_limit_from_dict(field_limit),
        )
