"""A remote focusing microscope built from catalogue parts (#603), for tests of a double pass
through real parts, with a focus less than 1 mm behind the last lens.

A polarising cube, a quarter-wave plate, an asphere (354240-B, f 8 mm) and a mirror at its focus;
then, at the cube's side, a 1:1 relay of two AC254-100-B and a second, equal asphere. Linear light
goes straight through the cube, comes back through the plate at right angles to how it went in,
and leaves by the side.
"""

from __future__ import annotations

from raycrafter.core import (
    assemblies,
    beam_splitter_cube,
    focusing,
    fold_mirrors,
    key_planes,
    media,
    placement,
    polarisation,
    polarisation_plates,
    return_pass,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import AnyElement, BeamField, BeamProfile, OpticalState
from raycrafter.lenscatalog import vendors

WAVELENGTH_NM = 920.0
BEAM_MM = 6.0  # NA 0.37 with the asphere
CUBE_Z_MM = 30.0
CUBE_MM = 12.7
COATING = "Thorlabs B"
GAP_MM = 5.0  # between the cube, the wave plate and the first asphere


def asphere_model() -> OpticalModel:
    """A model with the bench of ``asphere_bench`` on it, and nothing to undo."""
    model = OpticalModel()
    model.state = asphere_bench()
    model.mark_saved()
    model.clear_undo_history()
    return model


def asphere_bench() -> OpticalState:
    """The microscope, with the image plane where the light focuses.

    The relay images the front focal plane of the first asphere on that of the second: there each
    ray keeps its height as the mirror moves, so the numerical aperture hardly changes. The mirror
    is moved by changing the gap in front of it.
    """
    catalog = vendors.load_catalog()
    state = OpticalState(
        fields=[BeamField(diameter_mm=BEAM_MM, wavelength_nm=WAVELENGTH_NM)],
        beam_profile=BeamProfile.GAUSSIAN,
        source_z=CUBE_Z_MM,
    )
    polarisation.set_source(state, "linear", 90.0)  # straight through a cube that turns to +y
    cube = beam_splitter_cube.make_cube(
        CUBE_MM,
        coating=COATING,
        kind="polarising",
        p_transmitted=1.0,
        s_turned=1.0,
        z=CUBE_Z_MM,
    )
    plate = polarisation_plates.make_plate(
        "quarter_wave_plate",
        45.0,
        WAVELENGTH_NM,
        diameter_mm=CUBE_MM,
        coating=COATING,
        z=cube.back_z + GAP_MM,
    )
    placement.insert_elements(state, [cube, plate])

    remote_lens, name = placement.make_catalogue_elements(catalog.find("354240-B"))
    placement.place_run(state, remote_lens, plate.back_z + GAP_MM, name)
    front_focus, back_focus = key_planes.own_focal_planes(
        state, state.elements.index(remote_lens[0])
    )
    mirror = fold_mirrors.make_mirror(back_focus.z_mm, incidence_deg=0.0, diameter_mm=CUBE_MM)
    placement.insert_elements(state, [mirror])
    return_pass.send_light_back(state, state.elements.index(mirror), 0)

    # The first asphere's front focal plane as the light coming back sees it from behind the glass
    # of the plate and the cube, which brings it nearer.
    pupil_z = 2.0 * mirror.z - front_focus.z_mm
    for glass in (plate, cube):
        index = media.medium_index(glass.surfaces[0].material_after, WAVELENGTH_NM)
        pupil_z += (glass.back_z - glass.z) * (1.0 - 1.0 / index)

    # The first relay lens focuses the parallel light, so it stands as catalogued; the second
    # sends it out parallel: flipped.
    for flipped in (False, True):
        relay_lens = placement.make_lens(catalog.find("AC254-100-B", "Thorlabs"), 0.0)
        if flipped:
            assemblies.flip_lens(OpticalState(elements=[relay_lens]), 0)
        pupil_z = _place_front_focus_at(state, [relay_lens], None, pupil_z)

    sample_lens, name = placement.make_catalogue_elements(catalog.find("354240-B"))
    state.image_z = _place_front_focus_at(state, sample_lens, name, pupil_z)
    focusing.autofocus(state)
    return state


def _place_front_focus_at(
    state: OpticalState, new_elements: list[AnyElement], assembly_name: str | None, focus_z: float
) -> float:
    """Put a lens (with its window, if it has one) behind everything else, its front focal point at
    ``focus_z``. Returns the z of its back focal point."""
    placement.place_run(state, new_elements, None, assembly_name)
    index = state.elements.index(new_elements[0])
    front_focus, back_focus = key_planes.own_focal_planes(state, index)
    shift_mm = focus_z - front_focus.z_mm
    for element in new_elements:
        element.z += shift_mm
    return back_focus.z_mm + shift_mm
