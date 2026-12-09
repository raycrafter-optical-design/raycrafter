"""Upgrading an older project file to the current format, one version at a time.

A project file (``raycrafter.core.project_file``) holds a ``format_version``. Each step here
turns the data of one version into the layout of the next (``UPGRADES``), adding what the older
version lacked with the meaning it had then. The steps work on the JSON data before it is
checked, so anything malformed is left for ``project_file``'s checks to name. User parts
(``raycrafter.core.user_parts``) use ``add_missing_surface_keys``. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

from raycrafter.core.state import DEFAULT_RAYS_PER_FIELD, BeamProfile, ColourRule, ScanMirror


def designs_in(data: dict) -> list[dict]:
    """The designs a project holds: its own, the imported bench if there is one, and the
    named designs.

    For the upgrades, which must change them all. Anything malformed is left out.
    """
    designs = [data]
    source = data.get("imported_from")
    if isinstance(source, dict) and isinstance(source.get("imported_design"), dict):
        designs.append(source["imported_design"])
    named = data.get("named_designs")
    if isinstance(named, list):
        designs += [
            entry["design"]
            for entry in named
            if isinstance(entry, dict) and isinstance(entry.get("design"), dict)
        ]
    return designs


def _upgrade_from_version_1(data: dict) -> dict:
    """Version 1 had beams only, without a "kind": mark each one as a beam.

    Anything malformed is left as it is, for the checks that follow to name.
    """
    for design in designs_in(data):
        if isinstance(design.get("fields"), list):
            for field_data in design["fields"]:
                if isinstance(field_data, dict):
                    field_data.setdefault("kind", "beam")
    return data


def _upgrade_from_version_2(data: dict) -> dict:
    """Version 2 always drew five rays per field."""
    for design in designs_in(data):
        design.setdefault("rays_per_field", DEFAULT_RAYS_PER_FIELD)
    return data


def _upgrade_from_version_3(data: dict) -> dict:
    """Version 3 drew a field in its own colour if it had one, with no design-wide rule."""
    for design in designs_in(data):
        fields = design.get("fields")
        has_own_colour = isinstance(fields, list) and any(
            isinstance(field_data, dict) and field_data.get("colour") is not None
            for field_data in fields
        )
        design.setdefault(
            "colour_rule", str(ColourRule.CUSTOM if has_own_colour else ColourRule.WAVELENGTH)
        )
    return data


def _upgrade_from_version_4(data: dict) -> dict:
    """Version 4 had lenses only, listed as "lenses"."""
    for design in designs_in(data):
        if "lenses" in design:
            design["elements"] = design.pop("lenses")
    return data


def _upgrade_from_version_5(data: dict) -> dict:
    """Version 5 had no detector."""
    for design in designs_in(data):
        design.setdefault("detector", None)
    return data


def _upgrade_from_version_6(data: dict) -> dict:
    """Version 6 had no aperture stop."""
    for design in designs_in(data):
        design.setdefault("fields_fill_stop", False)
        if isinstance(design.get("elements"), list):
            for element in design["elements"]:
                if isinstance(element, dict):
                    element.setdefault("is_stop", False)
    return data


def _upgrade_from_version_7(data: dict) -> dict:
    """Version 7 had no back aperture."""
    for design in designs_in(data):
        if isinstance(design.get("elements"), list):
            for element in design["elements"]:
                if isinstance(element, dict):
                    element.setdefault("is_back_aperture", False)
    return data


def _upgrade_from_version_8(data: dict) -> dict:
    """Version 8 had no named designs."""
    data.setdefault("named_designs", [])
    return data


def _upgrade_from_version_9(data: dict) -> dict:
    """Version 9 had no scan mirror."""
    for design in designs_in(data):
        design.setdefault("scan_mirror", asdict(ScanMirror()))
    return data


def _upgrade_from_version_10(data: dict) -> dict:
    """Version 10 had no beam profile: every beam was uniform."""
    for design in designs_in(data):
        design.setdefault("beam_profile", str(BeamProfile.UNIFORM))
    return data


def _upgrade_from_version_11(data: dict) -> dict:
    """Version 11 had spherical and flat surfaces only."""
    return upgrade_surfaces(data)


def _upgrade_from_version_12(data: dict) -> dict:
    """Version 12 gave every surface of a lens the lens's clear aperture."""
    return upgrade_surfaces(data)


def _upgrade_from_version_13(data: dict) -> dict:
    """Version 13 had no stop of a lens's own: a lens that is the stop had it at the front."""
    return upgrade_surfaces(data)


def _upgrade_from_version_14(data: dict) -> dict:
    """Version 14 had no fold mirrors, which an older RayCrafter could not read."""
    return data


def _upgrade_from_version_15(data: dict) -> dict:
    """Version 15 had no model glasses, which an older RayCrafter could not build."""
    return data


def _upgrade_from_version_16(data: dict) -> dict:
    """Version 16 had no windows and no model glasses at the e line, which an older
    RayCrafter could not read."""
    return data


def _upgrade_from_version_17(data: dict) -> dict:
    """Version 17 had air in every gap."""
    for design in designs_in(data):
        design.setdefault("source_medium", "air")
        add_missing_element_keys(design.get("elements"))
    return data


def upgrade_surfaces(data: dict) -> dict:
    """Add whatever a design's surfaces lack (``add_missing_surface_keys``)."""
    for design in designs_in(data):
        add_missing_surface_keys(design.get("elements"))
    return data


def add_missing_surface_keys(elements: object) -> None:
    """Give each surface of these element dictionaries what older files may lack: no conic
    constant or aspheric terms (#2), no clear aperture and no stop of its own (#146). Also
    used for user parts.

    Every key is added at each step, as development versions of RayCrafter used the numbers
    12 and 13 for files with either kind. Anything malformed is left for the checks that
    follow to name.
    """
    if not isinstance(elements, list):
        return
    for element in elements:
        if isinstance(element, dict) and isinstance(element.get("surfaces"), list):
            for surface in element["surfaces"]:
                if isinstance(surface, dict):
                    surface.setdefault("conic", 0.0)
                    surface.setdefault("aspheric_coefficients", [])
                    surface.setdefault("semi_aperture_mm", None)
                    surface.setdefault("is_own_stop", False)


def add_missing_element_keys(elements: object) -> None:
    """Give these element dictionaries, and their surfaces, what older files may lack: the
    surface keys (``add_missing_surface_keys``), air behind each element (#186), no name
    of the user's (#109) and a black box facing forwards (#299). Also used for user parts."""
    add_missing_surface_keys(elements)
    if isinstance(elements, list):
        for element in elements:
            if isinstance(element, dict):
                element.setdefault("medium_after", "air")
                element.setdefault("label", "")
                if element.get("type") == "black_box":
                    element.setdefault("flipped", False)  # not turned round (#299)


def _upgrade_from_version_18(data: dict) -> dict:
    """Version 18 had a flat image."""
    for design in designs_in(data):
        design.setdefault("image_radius_mm", None)
    return data


def _upgrade_from_version_19(data: dict) -> dict:
    """Version 19 had one image radius: a sphere."""
    for design in designs_in(data):
        radius = design.pop("image_radius_mm")
        design["image_tangential_radius_mm"] = design["image_sagittal_radius_mm"] = radius
    return data


def _upgrade_from_version_20(data: dict) -> dict:
    """Version 20 named only fold mirrors (#109)."""
    for design in designs_in(data):
        add_missing_element_keys(design.get("elements"))
    return data


def _upgrade_from_version_21(data: dict) -> dict:
    """Version 21 cut every Gaussian beam at its 1/e^2 radius: a fill factor of 1 (#141)."""
    for design in designs_in(data):
        design.setdefault("gaussian_fill_factor", 1.0)
    return data


def _upgrade_from_version_22(data: dict) -> dict:
    """Version 22 had beams round in the source plane only, and a scan mirror that the laser
    overfilled (#208), and fields that filled the whole stop (#204)."""
    for design in designs_in(data):
        design.setdefault("stop_fill_fraction", 1.0)
        mirror = design.get("scan_mirror")
        if isinstance(mirror, dict):
            default = ScanMirror()
            mirror.setdefault("underfilled", default.underfilled)
            mirror.setdefault("laser_diameter_mm", default.laser_diameter_mm)
        fields = design.get("fields")
        if isinstance(fields, list):
            for field_data in fields:
                if isinstance(field_data, dict) and field_data.get("kind") == "beam":
                    field_data.setdefault("round_across_beam", False)
    return data


def _upgrade_from_version_23(data: dict) -> dict:
    """Version 23 had beams tilted in y only: no x angle or offset (#210)."""
    for design in designs_in(data):
        fields = design.get("fields")
        if isinstance(fields, list):
            for field_data in fields:
                if isinstance(field_data, dict) and field_data.get("kind") == "beam":
                    field_data.setdefault("angle_x_deg", 0.0)
                    field_data.setdefault("offset_x_mm", 0.0)
    return data


def _upgrade_from_version_24(data: dict) -> dict:
    """Version 24 had no vignetting factors, pivot or image-surface aperture (#222, #224, #225)."""
    for design in designs_in(data):
        design.setdefault("image_semi_aperture_mm", None)
        fields = design.get("fields")
        if isinstance(fields, list):
            for field_data in fields:
                if isinstance(field_data, dict) and field_data.get("kind") == "beam":
                    field_data.setdefault(
                        "vignetting",
                        {
                            "decenter_x": 0.0,
                            "decenter_y": 0.0,
                            "compress_x": 0.0,
                            "compress_y": 0.0,
                            "angle_deg": 0.0,
                        },
                    )
                    field_data.setdefault("pivot_z_mm", None)
    return data


def _upgrade_from_version_25(data: dict) -> dict:
    """Version 25 had no evaluation plane: older files evaluate at the image plane (#245)."""
    for design in designs_in(data):
        design.setdefault("evaluation_plane_separate", False)
        design.setdefault("evaluation_z_mm", None)
    return data


def _upgrade_from_version_26(data: dict) -> dict:
    """Version 26 had no tolerance set: older designs take the defaults (null, #252)."""
    for design in designs_in(data):
        design.setdefault("tolerances", None)
    return data


def _upgrade_from_version_27(data: dict) -> dict:
    """Version 28 added an element type, "black_box" (#266): older files have none."""
    return data


def _upgrade_from_version_28(data: dict) -> dict:
    """Version 28 had no automatic colour rule: older designs keep the rule they were saved
    with, so that opening one changes nothing (#284)."""
    for design in designs_in(data):
        design.setdefault("colour_rule_automatic", False)
    return data


def _upgrade_from_version_29(data: dict) -> dict:
    """Version 29 had no black box turned round: older ones face forwards (#299)."""
    for design in designs_in(data):
        add_missing_element_keys(design.get("elements"))
    return data


def _upgrade_from_version_30(data: dict) -> dict:
    """Version 31 added an element type, "aberrated_paraxial" (#323): older files have none."""
    return data


def _upgrade_from_version_31(data: dict) -> dict:
    """Version 31 had no tissue phantom: older designs have none, and the default emitter
    (2p_tissue_phantom #13)."""
    for design in designs_in(data):
        design.setdefault("tissue_phantom", None)
        design.setdefault("emitter", None)
        design.setdefault("source_medium_before_phantom", None)
        design.setdefault("source_gap_tissue", None)
    return data


def _upgrade_from_version_32(data: dict) -> dict:
    """Version 32 had no light guide (#330): older designs have none."""
    for design in designs_in(data):
        design.setdefault("light_guide", None)
    return data


def _upgrade_from_version_33(data: dict) -> dict:
    """Version 33's detectors took light at any angle: no acceptance NA."""
    for design in designs_in(data):
        if design.get("detector") is not None:
            design["detector"].setdefault("acceptance_na", None)
    return data


def _upgrade_from_version_34(data: dict) -> dict:
    """Version 34's light guides kept none of the user's light aside: switched off, they leave
    their centre points (``light_guide.clear_light_guide``)."""
    for design in designs_in(data):
        if design.get("light_guide") is not None:
            design["light_guide"].setdefault("light_before", None)
    return data


# Format version -> function that turns a file of that version into the next version's layout.
UPGRADES: dict[int, Callable[[dict], dict]] = {
    1: _upgrade_from_version_1,
    2: _upgrade_from_version_2,
    3: _upgrade_from_version_3,
    4: _upgrade_from_version_4,
    5: _upgrade_from_version_5,
    6: _upgrade_from_version_6,
    7: _upgrade_from_version_7,
    8: _upgrade_from_version_8,
    9: _upgrade_from_version_9,
    10: _upgrade_from_version_10,
    11: _upgrade_from_version_11,
    12: _upgrade_from_version_12,
    13: _upgrade_from_version_13,
    14: _upgrade_from_version_14,
    15: _upgrade_from_version_15,
    16: _upgrade_from_version_16,
    17: _upgrade_from_version_17,
    18: _upgrade_from_version_18,
    19: _upgrade_from_version_19,
    20: _upgrade_from_version_20,
    21: _upgrade_from_version_21,
    22: _upgrade_from_version_22,
    23: _upgrade_from_version_23,
    24: _upgrade_from_version_24,
    25: _upgrade_from_version_25,
    26: _upgrade_from_version_26,
    27: _upgrade_from_version_27,
    28: _upgrade_from_version_28,
    29: _upgrade_from_version_29,
    30: _upgrade_from_version_30,
    31: _upgrade_from_version_31,
    32: _upgrade_from_version_32,
    33: _upgrade_from_version_33,
    34: _upgrade_from_version_34,
}
