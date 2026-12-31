"""Example designs to start from, such as a beam expander or a basic microscope.

Each example is a function that returns a new ``OpticalState``: just parts on the bench, with
no teaching text (the lessons are ``raycrafter.lessons``). The GUI offers them under
Help, in submenus (``EXAMPLE_MENUS``); scripts and agents can call them
directly. Where a design needs a collimated output, the gap is found by ``gap_optimisation``
and left locked.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet, ReverseTelephoto

from raycrafter import palette
from raycrafter.core import (
    all_fields,
    apertures,
    assemblies,
    beam_splitter_cube,
    correction_collar,
    focusing,
    gap_optimisation,
    gaps,
    instruments,
    key_planes,
    light_guide,
    media,
    optiland_json,
    phantom_settings,
    placement,
    plossl,
    polarisation,
    polarisation_plates,
    scanner_parts,
    scanners,
    tunable_lens,
    windows,
)
from raycrafter.core import parabolic_scan_engine as pse
from raycrafter.core.back_aperture import set_back_aperture
from raycrafter.core.opening_view import SCAN_FOOTPRINT_VIEW, OpeningView
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.placement import make_ideal_relay_lens, make_lens, make_paraxial_lens
from raycrafter.core.state import (
    AnyElement,
    AnyField,
    BeamField,
    BeamProfile,
    ColourRule,
    ObjectPoint,
    OpticalState,
    PlacedLens,
    ScanPattern,
)
from raycrafter.lenscatalog import cousa, vendors
from raycrafter.lenscatalog import scanners as scanner_catalogue
from raycrafter.lenscatalog.catalog import LensCatalog

OBJECT_Z_MM = 20.0  # where an example's object sits, leaving room in front of it
FIRST_LENS_Z_MM = 60.0  # front of an example's first lens, leaving room to see the beams arrive
HENE_NM = 632.8
LASER_DIAMETER_MM = 2.5
TELESCOPE_FIELD_ANGLE_DEG = 1.5  # of the tilted beam into either telescope
LENS_SIZE_MARGIN = 1.05  # an Optiland sample's lens is this much wider than its light
REVERSE_TELEPHOTO_FOCAL_LENGTH_MM = 50.0  # Optiland's is 2 mm
COOKE_TRIPLET_SCALE = 2.0  # Optiland's, of 50 mm focal length, is tiny on the bench
TWO_PHOTON_NM = 920.0
COUSA_SCAN_FOCUS_Z_MM = 8.15  # the scan lens's front focus, on the scale of these positions
COUSA_SCAN_DEG = 7.5  # optical, each way
COUSA_BEAM_MM = 5.0
COUSA_SCAN_LENS_Z_MM = 61.075  # of one lens; its Plossl pair is about the same centre
COUSA_TUBE_LENS_Z_MM = 314.246
COUSA_OBJECTIVE_Z_MM = 526.865
COUSA_TO_COVER_GLASS_MM = 20.004  # where the light focuses 0.35 mm behind the glass
COVER_GLASS_SIZE_MM = 12.0
POWER_BEAM_MM = 3.0  # of the example that sets a laser's power
POWER_PLATE_Z_MM = 40.0
POWER_CUBE_Z_MM = 70.0
POWER_CARD_Z_MM = 150.0
POWER_COATING = "Thorlabs A"  # for the red laser
# The light-sheet microscope with a tunable lens (Fahrbach et al. 2013). From the paper: the 10x/0.3
# water objective, the 100 mm relay lenses, the ETL's focal lengths of about 40 to 140 mm and its
# offset lens of -75 mm. The ETL's inside is that of the public datasheet of a 10 mm ETL.
ETL_OBJECTIVE_FOCAL_LENGTH_MM = 20.0  # 10x with a tube lens of 200 mm, as Leica's are
ETL_TUBE_FOCAL_LENGTH_MM = 200.0
ETL_OBJECTIVE_NA = 0.3
ETL_RELAY_FOCAL_LENGTH_MM = 100.0
ETL_RELAY_PART, ETL_OFFSET_PART = "AC254-100-A", "LC1582-A"
ETL_WATER_INDEX = 1.3355  # at 520 nm, 20 °C
ETL_OFFSET_FOCAL_LENGTH_MM = 75.0  # diverging
OFFSET_LENS_TO_ETL_MM = 5.0  # not in the paper
ETL_FIELD_MM = 0.3  # in the sample
ETL_MAGNIFICATION = 8.8  # of the whole, from the sample to the camera
ETL_START_POWER_DPT = 11.87
ETL_NM = 520.0  # about where the green light of GFP is
ETL_LIQUID_MM, ETL_AIR_MM, ETL_WINDOW_MM = 2.65, 5.0, 0.5
ETL_LENS = {
    "min_power_dpt": 7.0,
    "max_power_dpt": 25.0,
    "diameter_mm": 10.0,
    "liquid_index": 1.3,
    "liquid_abbe": 100.0,
    "liquid_mm": ETL_LIQUID_MM,
    "air_mm": ETL_AIR_MM,
    "window_mm": ETL_WINDOW_MM,
    "window_glass": "N-BK7",
    "facing": tunable_lens.MEMBRANE_FIRST,
    "wavelength_nm": ETL_NM,
}
SAME_SURFACE_MM = 1e-6  # vertices this close, in RayCrafter's bench and Optiland's, are one surface


def basic_microscope(
    objective_focal_length_mm: float = 10.0,
    tube_focal_length_mm: float = 200.0,
    lens_gap_mm: float = 100.0,
    numerical_aperture: float = 0.25,
    field_height_mm: float = 0.5,
) -> OpticalState:
    """An infinity-corrected microscope made of two paraxial lenses.

    The object (the sample) is one focal length in front of the objective, so each of its
    points leaves the objective as a collimated beam. The tube lens focuses those beams on
    the image plane, one focal length behind it. The gap between the two lenses does not
    change where the image is or how big it is: the magnification is
    -tube_focal_length / objective_focal_length (-20 by default).

    Parameters
    ----------
    objective_focal_length_mm, tube_focal_length_mm : float
        Focal lengths of the two lenses (both positive).
    lens_gap_mm : float
        Distance from the objective to the tube lens (the collimated space).
    numerical_aperture : float
        Object-space NA of every object point.
    field_height_mm : float
        Height of the second object point; the first is on the axis.

    Returns
    -------
    OpticalState
        The design, with two object points (on axis and at ``field_height_mm``) and the
        source plane, which is the object plane, unlocked from the objective.
    """
    objective_z = OBJECT_Z_MM + objective_focal_length_mm
    tube_z = objective_z + lens_gap_mm
    points: list[AnyField] = [
        ObjectPoint(height_y_mm=height_mm, numerical_aperture=numerical_aperture)
        for height_mm in (0.0, field_height_mm)
    ]
    return OpticalState(
        elements=[
            make_paraxial_lens(objective_focal_length_mm, z=objective_z),
            make_paraxial_lens(tube_focal_length_mm, z=tube_z),
        ],
        fields=points,
        image_z=tube_z + tube_focal_length_mm,
        source_z=OBJECT_Z_MM,
        source_gap_locked=False,
        colour_rule=ColourRule.ANGLE,  # tells the two points apart
    )


def galilean_beam_expander() -> OpticalState:
    """A 4x Galilean beam expander for a 2.5 mm HeNe beam.

    A plano-concave lens of -50 mm (LC1715) and a plano-convex lens of 200 mm (LA1708), both
    1 inch, with their curved faces outwards, which keeps spherical aberration small. The gap
    between them is the one that collimates the output, and is locked.
    """
    negative = _catalogue_lens("LC1715")  # as catalogued, its curved face is towards the laser
    positive = _catalogue_lens("LA1708", flipped=True)
    positive.z = negative.back_z + 150.0  # the thin-lens separation, refined below
    state = OpticalState(
        elements=[negative, positive],
        source_z=negative.z,  # the beam is defined at the first lens
        fields=[BeamField(diameter_mm=LASER_DIAMETER_MM, wavelength_nm=HENE_NM)],
        beam_profile=BeamProfile.GAUSSIAN,  # a laser
        image_z=positive.back_z + 200.0,
        rays_per_field=7,
    )
    _collimate_and_lock(state, 0)
    state.image_z = state.last_back_z() + 200.0  # far enough on to see the output beam
    return state


def galilean_telescope() -> OpticalState:
    """A 10x Galilean telescope looked through by an eye.

    A 2 inch achromat of 300 mm (ACT508-300-A) as the objective and a 1 inch plano-concave
    lens of -30 mm (LC2679) as the eyepiece, with the gap that collimates the output locked.
    The eye is an ideal lens of 17 mm, wide enough to catch both beams, with the image plane
    as its retina. Beams fill the objective on the axis (red) and at 1.5 degrees (blue), which
    both pass the 1 inch eyepiece whole.
    """
    eye_focal_length_mm = 17.0
    eye_relief_mm = 10.0  # from the eyepiece to the eye
    objective = _catalogue_lens("ACT508-300-A")
    # Curved face to the objective: a smaller tilted spot, though a larger one on the axis.
    eyepiece = _catalogue_lens("LC2679")
    eyepiece.z = objective.back_z + 260.0
    eye = make_paraxial_lens(eye_focal_length_mm, diameter_mm=40.0)
    eye.z = eyepiece.back_z + eye_relief_mm
    state = OpticalState(
        elements=[objective, eyepiece, eye],
        source_z=objective.z,  # so that both beams are centred on the objective
        fields=[
            BeamField(diameter_mm=50.0, angle_deg=0.0, colour=palette.field_colour(2)),
            BeamField(
                diameter_mm=50.0,
                angle_deg=TELESCOPE_FIELD_ANGLE_DEG,
                colour=palette.field_colour(0),
            ),
        ],
        image_z=eye.z + eye_focal_length_mm,
        rays_per_field=7,
        colour_rule=ColourRule.CUSTOM,
        colour_rule_automatic=False,  # the colours are the example's own
    )
    _collimate_and_lock(state, 0, measure_after_element_index=1)  # between eyepiece and eye
    gaps.set_gap_locked(state, 1, True)  # the eye stays at the eyepiece
    gaps.set_gap_locked(state, 2, True)  # and the retina in the eye
    return state


def keplerian_telescope() -> OpticalState:
    """A 10x Keplerian telescope looked through by an eye, to compare with the Galilean one.

    The same objective, eye and beams as ``galilean_telescope``, with a positive eyepiece: a
    1 inch achromat of 30 mm (AC254-030-A). The eye stands at the exit pupil, the image of
    the objective, and the image plane is its retina.
    """
    eye_focal_length_mm = 17.0
    state = galilean_telescope()
    objective = state.elements[0]
    # Curved face to the objective: a smaller tilted spot, though a larger one on the axis.
    eyepiece = _catalogue_lens("AC254-030-A")
    eyepiece.z = objective.back_z + 320.0
    objective.locked_to_next = False
    state.elements = [objective, eyepiece]
    state.image_gap_locked = False
    state.image_z = eyepiece.back_z + 100.0
    _collimate_and_lock(state, 0)

    exit_pupil = compute_annotations(state).plane("exit_pupil")
    assert exit_pupil is not None  # a positive eyepiece images the objective behind itself
    eye = make_paraxial_lens(eye_focal_length_mm, diameter_mm=40.0)
    eye.z = exit_pupil.z_mm
    state.elements.append(eye)
    state.image_z = eye.z + eye_focal_length_mm
    gaps.set_gap_locked(state, 1, True)  # the eye stays at the exit pupil
    gaps.set_gap_locked(state, 2, True)  # and the retina in the eye
    return state


def scan_relay() -> OpticalState:
    """A 4f scanning relay: a scanner, a Plossl scan lens and a tube lens.

    The scan lens is two 100 mm achromats (AC254-100-A) as a Plossl pair, and the tube lens a
    2 inch 250 mm achromat (ACT508-250-A). A 4 mm beam, drawn at 0, 2.5 and 5 degrees, turns
    about the source plane, in the pair's front focal plane, where a scanner would be (the
    example has no scanning mirror). The gap between the
    scan and tube lenses collimates the output and is locked. An open aperture, marked as the
    back aperture, and the image plane are where the scanned beams cross again: where an
    objective's back aperture would go.
    """
    scanner_z_mm = 40.0
    scan_lens = _catalogue_lens("AC254-100-A")
    scan_lens.z = 100.0  # room in front of it for the pair and the scanner
    state = OpticalState(
        elements=[scan_lens],
        fields=[BeamField(diameter_mm=4.0, angle_deg=angle_deg) for angle_deg in (0.0, 2.5, 5.0)],
        image_z=scan_lens.back_z + 100.0,
        colour_rule=ColourRule.ANGLE,
        source_gap_locked=False,  # the scanner is placed below, once the pair is made
    )
    plossl.make_plossl(state, 0)

    # The scanner goes in the pair's front focal plane.
    shift_mm = scanner_z_mm + _front_focal_distance_mm(state) - state.elements[0].z
    for element in state.elements:
        element.z += shift_mm
    state.source_z = scanner_z_mm
    state.source_gap_locked = True

    tube_lens = _catalogue_lens("ACT508-250-A", flipped=True)  # curved face to the collimated side
    tube_lens.z = state.elements[-1].back_z + 280.0
    state.elements.append(tube_lens)
    state.image_z = tube_lens.back_z + 250.0
    _collimate_and_lock(state, 1)

    pupil_z = focusing.source_image_z(state)  # where the tube lens images the scanner
    assert pupil_z is not None  # a collimating relay always images the scanner
    state.elements.append(apertures.make_aperture(pupil_z))
    set_back_aperture(state, len(state.elements) - 1)
    state.image_z = pupil_z + gaps.MIN_IMAGE_GAP_MM
    return state


def _relay_4f(source_medium: str = "air") -> OpticalState:
    """A 4f relay of two ideal 50 mm lenses (magnification -1): the object on the front focal
    plane of the objective, an aperture 20 mm across on its back focal plane (marked as the
    back aperture), and the image 200 mm from the object. Object points on the axis and 2 mm
    up, NA 0.1; the source gap holds ``source_medium``."""
    focal_length_mm = 50.0
    objective = make_paraxial_lens(focal_length_mm, z=focal_length_mm, diameter_mm=40.0)
    back_aperture = apertures.make_aperture(2 * focal_length_mm, diameter_mm=20.0)
    tube_lens = make_paraxial_lens(focal_length_mm, z=3 * focal_length_mm, diameter_mm=40.0)
    state = OpticalState(
        elements=[objective, back_aperture, tube_lens],
        fields=[
            ObjectPoint(numerical_aperture=0.1),
            ObjectPoint(height_y_mm=2.0, numerical_aperture=0.1),
        ],
        source_z=0.0,
        image_z=4 * focal_length_mm,
        source_medium=source_medium,
        colour_rule=ColourRule.ANGLE,  # tells the two points apart, as the automatic rule does
    )
    set_back_aperture(state, 1)
    return state


def phantom_relay() -> OpticalState:
    """The 4f relay of ``_relay_4f`` collecting the light of a tissue phantom under water: the
    Zinter et al. (2011) phantom with a scattering length of about 100 um, and an emitter
    300 um deep in it (``phantom_settings``)."""
    state = _relay_4f(source_medium="WATER")
    phantom_settings.set_tissue_phantom(state, "ZINTER_2011_LS100")
    phantom_settings.set_emitter(state, depth_um=300.0)
    focusing.autofocus(state)  # the water moves the image away from the relay's 200 mm
    return state


def light_guide_relay() -> OpticalState:
    """The 4f relay of ``_relay_4f`` imaging the end of a light guide (an optical fibre) with
    a 0.2 mm core and an NA of 0.22 (``light_guide``): its widest rays are cut by the back
    aperture."""
    state = _relay_4f()
    light_guide.set_light_guide(state, 0.2, 0.22)
    return state


def paraxial_kohler_illumination() -> OpticalState:
    """Köhler illumination with four ideal lenses: the lamp is the end of a light guide, 5 mm
    across with an NA of 0.5 (``light_guide``).

    The collector (20 mm) and the 60 mm field lens image the source on the aperture diaphragm, in the
    front focal plane of the condenser (10 mm), so each point of the source lights the sample
    plane (z = 180 mm) with a collimated beam. The field diaphragm is imaged on that plane. A
    12.5 mm lens images the sample plane on the image plane. Both diaphragms start open.
    """
    collector = make_paraxial_lens(20.0, z=20.0)
    collector.label = "Collector"
    field_diaphragm = apertures.make_aperture(40.0)
    field_diaphragm.label = "Field diaphragm"
    aperture_diaphragm = apertures.make_aperture(160.0)
    aperture_diaphragm.label = "Aperture diaphragm"
    field_lens = make_paraxial_lens(60.0, z=100.0)
    field_lens.label = "Field lens"
    condenser = make_paraxial_lens(10.0, z=170.0)
    condenser.label = "Condenser"
    state = OpticalState(
        elements=[
            collector,
            field_diaphragm,
            field_lens,
            aperture_diaphragm,
            condenser,
            make_paraxial_lens(12.5, z=192.5, diameter_mm=30.6),
        ],
        # The light left on the bench if the user removes the light guide.
        fields=[ObjectPoint(numerical_aperture=0.1, wavelength_nm=555.0)],
        source_z=0.0,
        image_z=205.0,
        rays_per_field=7,
        colour_rule=ColourRule.ANGLE,  # tells the points of the source apart
    )
    light_guide.set_light_guide(state, 5.0, 0.5)
    state.source_gap_locked = False
    return state


PSE_ENTRANCE_DIAMETER_MM = 20.0  # of ``parabolic_scan_engine``: its aperture, for the scan lens
PSE_ENTRANCE_GAP_MM = 15.0  # behind the second scanner
# The engine of ``parabolic_scan_engine_catalogue``; the paper's is ``core.parabolic_scan_engine``.
PSE_GALVOS = ("QS7X-AG", "QS7Y-AG")  # first (x) and second (y) galvo, 7 mm beams
# Its scan lens: Edmund 49390, f 100 mm, 50 mm across, its flatter face to the
# scanner (flipped), as Rob placed it (261222): 0.91 waves rms at the scan's corners against 1.08
# the other way round, 0.005 against 0.010 on axis.
PSE_SCAN_LENS = "49390"


def parabolic_scan_engine() -> OpticalState:
    """The parabolic scan engine (PSE) of Holdsworth, Sharafutdinova, Sanderson and van
    Helden, "Off-axis parabolic optical relays: almost perfect imaging", Proc. SPIE 8011,
    80112D (2011), doi:10.1117/12.903430, built by hand from two catalogue OAPs and two plain
    scanning mirrors.

    Two Thorlabs MPD249-P01 off-axis parabolas (90 degrees, RFL 101.6 mm, the catalogue's
    nearest to the paper's 100 mm, 2 in. across) relay a 5 mm beam at 790 nm (f/20) from the
    first scanner to the second, laid out in a U with each scanner at its OAP's parent focus.
    The first scans across the OAPs' plane (x), the second in it (y), each 10 degrees each way
    (optical; the mirrors turn 5), 5 angles, every combination: 25 scan points. The scanners
    are plain 7 mm mirrors (pivot on the face). The beam pivots on the first scanner, where
    the paper has its stop (a flat mirror cannot be the stop here: the beam's width sets the
    light instead); the source plane is 40 mm in front of it. An aperture 20 mm across, 15 mm
    behind the second scanner, marked as the back aperture, stands for the scan lens's
    entrance (the paper's image aperture). ``parabolic_scan_engine_catalogue`` has catalogue
    galvos in place of the plain mirrors. The mirrors are those of the instrument
    (``raycrafter.core.parabolic_scan_engine``), whose second scanner sends the light to -y and
    which has an ideal scan lens in place of the aperture; this one stays as evaluation's Zemax
    run has it.
    """
    state = _pse_light()
    state.elements = pse.make_mirrors(front_z=FIRST_LENS_Z_MM, last_turn_deg=90.0)
    entrance = apertures.make_aperture(
        state.last_back_z() + PSE_ENTRANCE_GAP_MM, PSE_ENTRANCE_DIAMETER_MM
    )
    entrance.is_back_aperture = True
    state.elements.append(entrance)
    scanners.set_scan_pattern(state, ScanPattern.GRID.value)
    state.image_z = state.last_back_z() + gaps.MIN_IMAGE_GAP_MM
    return state


def parabolic_scan_engine_catalogue() -> OpticalState:
    """The parabolic scan engine of ``parabolic_scan_engine`` with a QS7X-AG and a QS7Y-AG
    galvo in place of the plain scanning mirrors and a scan lens behind them, as a user would
    build it from catalogue parts.

    The light and the scan (10 degrees optical each way, 5 angles, the grid of 25 points) are
    those of ``parabolic_scan_engine``; the second galvo sends the light on to -y, back the way
    OAP 2 turned it, not +y. In place of its aperture, a scan lens (Edmund 49390, an
    achromat of f 100 mm, flipped) has its front focal point on the second galvo and is the back
    aperture; the image plane is at its focus. The galvos are real parts: their
    mirrors turn about an axis 0.5 mm behind the face. Each face is where the plain mirror
    is, on its parabola's parent focus: the beam meets the face where the axis through the
    pivot does, so the pivot's depth moves the chief rays by under 5 um over the whole scan
    (``tests/test_unit/test_hand_built_oap_relays.py``).
    """
    state = _pse_light()
    rfl_mm = pse.parabola_focal_length_mm()
    # Scanner, OAP 1, OAP 2, scanner: 1, 2 and 1 RFL apart (the OAPs' foci are the scanners).
    first_galvo, second_galvo = map(scanner_catalogue.find_scanner, PSE_GALVOS)
    first_z = FIRST_LENS_Z_MM
    scanner_parts.insert_scanner(state, first_galvo, first_z, 0.0)  # scans across the OAPs' plane
    for z, collimates in ((first_z + rfl_mm, True), (first_z + 3.0 * rfl_mm, False)):
        placement.insert_elements(state, [pse.make_parabola(z, collimates)])
    # Scans in the plane, and sends its light on to -y (Rob, 261222).
    scanner_parts.insert_scanner(state, second_galvo, first_z + 4.0 * rfl_mm, 270.0)
    scan = {"max_angle_deg": pse.SCAN_DEG, "angle_count": pse.SCAN_ANGLE_COUNT}
    for index in (0, 3):
        scanners.change_scan(state, index, True, scan)
    scanners.set_scan_pattern(state, ScanPattern.GRID.value)
    # Placing a galvo made the beam as wide as the galvo is rated for; the paper's is 5 mm.
    all_fields.set_all_fields(state, "diameter_mm", pse.BEAM_DIAMETER_MM)
    _put_lens_on_plane(state, PSE_SCAN_LENS, "its F", f"the {PSE_GALVOS[1]}", True, "Edmund Optics")
    set_back_aperture(state, len(state.elements) - 1)
    state.image_z = state.elements[-1].back_z + gaps.MIN_IMAGE_GAP_MM
    state.image_z = focusing.autofocus(state)
    return state


def _pse_light() -> OpticalState:
    """An empty bench with the parabolic scan engine's beam, its source plane in front of where the
    first scanner goes."""
    return OpticalState(
        fields=[BeamField(diameter_mm=pse.BEAM_DIAMETER_MM, wavelength_nm=pse.WAVELENGTH_NM)],
        source_z=FIRST_LENS_Z_MM - pse.SOURCE_GAP_MM,
        source_gap_locked=False,  # the source plane stays in front of the first scanner
        colour_rule=ColourRule.ANGLE,  # the scan points, as the automatic rule does (scanners)
    )


# The lens relays built from catalogue parts: a close-coupled galvo pair with a scan lens and a
# tube lens (``galvo_pair_scan_tube_catalogue``), and a 4f relay between two single galvos
# (``relay_4f_galvos_catalogue``), both checked by
# ``tests/test_unit/test_hand_built_lens_relays.py``.
PAIR_PART = "GVS002"  # Thorlabs close-coupled pair, 10 mm mirrors, 5.7 mm beam at 5 degrees
# 2 in. lenses: the scan's corner (f tan 5 degrees = 8.7 mm on both axes) and the beam
# (5.7 mm, 17 mm behind the tube lens) cut the rim of a 1 in. one.
PAIR_SCAN_LENS = "AC508-100-A"  # f 100 mm
PAIR_TUBE_LENS = "ACT508-300-A"  # f 300 mm: magnifies the beam 3 times
PAIR_BACK_APERTURE_MM = 25.0  # an objective's back aperture, holding the 17 mm beam and its walk

RELAY_SCANNERS = ("QS7X-AG", "QS10Y-AG")  # first (x) and second (y) single galvo
RELAY_LENSES = ("AC254-075-A", "AC508-150-A")  # f 75 and 150 mm: a 4f relay magnifying 2 times
RELAY_BEAM_MM = 3.5  # on the first galvo; 7 mm on the second, which the 10 mm QS10Y-AG passes
RELAY_SCAN_DEG = 5.0
RELAY_BACK_APERTURE_GAP_MM = 15.0  # behind the second galvo
RELAY_BACK_APERTURE_MM = 15.0


def _front_z_with(
    state: OpticalState, new_element: AnyElement, anchor_name: str, plane_label_start: str
) -> float:
    """The front z (mm) that puts an anchor of an element not yet on the bench ("its F",
    "itself") on the key plane of the bench whose label starts with ``plane_label_start``: what
    dropping the element near that plane snaps to (``key_planes.snap``)."""
    (anchor,) = [
        each
        for each in key_planes.new_element_anchors(state, new_element)
        if each.name == anchor_name
    ]
    (plane,) = [
        each for each in key_planes.targets(state) if each.label.startswith(plane_label_start)
    ]
    return plane.z_mm - anchor.offset_mm


def _put_lens_on_plane(
    state: OpticalState,
    part_number: str,
    anchor_name: str,
    plane_label_start: str,
    flipped: bool = False,
    vendor: str = "Thorlabs",
) -> None:
    """Put a catalogue lens on the bench with its focal point on a key plane. ``flipped``
    turns it round (before the planes are looked up: its focal points move a little)."""
    lens = _catalogue_lens(part_number, flipped, vendor)
    lens.z = _front_z_with(state, lens, anchor_name, plane_label_start)
    placement.insert_elements(state, [lens])


def galvo_pair_scan_tube_catalogue() -> OpticalState:
    """A Thorlabs GVS002 close-coupled galvo pair, a scan lens and a tube lens, as a laser
    scanning microscope has them, built by hand from catalogue parts.

    The pair scans the default 5 degrees (3 x 3 scan points) a 5.7 mm beam of 555 nm. The scan
    lens (AC508-100-A, f 100 mm) has its front focal point on the pair's midpoint, the tube lens
    (ACT508-300-A, f 300 mm) its front focal point on the scan lens's back one (a 4f relay
    magnifying 3 times), and the back aperture, 25 mm across, stands on the tube lens's back
    focal plane: where the pair's midpoint is imaged, as an objective's back aperture is. The
    mirrors, 9.8 mm apart, cannot both be imaged there, so each walks the beam on it by half
    the gap times tan(angle) times the magnification: 1.3 mm at 5 degrees
    (``tests/test_unit/test_hand_built_lens_relays.py``).
    """
    state = OpticalState(fields=[BeamField()], colour_rule=ColourRule.ANGLE)
    scanner_parts.insert_scanner(state, scanner_catalogue.find_scanner(PAIR_PART), FIRST_LENS_Z_MM)
    scanners.set_scan_pattern(state, ScanPattern.GRID.value)
    _put_lens_on_plane(state, PAIR_SCAN_LENS, "its F", "the midpoint of")
    # The tube lens takes the light from the focus and sends it out collimated: curved face to
    # the collimated side, so flipped.
    _put_lens_on_plane(state, PAIR_TUBE_LENS, "its F", f"F′ of {PAIR_SCAN_LENS}", flipped=True)
    aperture = apertures.make_aperture(0.0, PAIR_BACK_APERTURE_MM)
    aperture.z = _front_z_with(state, aperture, "itself", f"F′ of {PAIR_TUBE_LENS}")
    placement.insert_elements(state, [aperture])
    set_back_aperture(state, len(state.elements) - 1)
    state.image_z = aperture.z + gaps.MIN_IMAGE_GAP_MM
    return state


def relay_4f_galvos_catalogue() -> OpticalState:
    """A 4f relay of two catalogue achromats between two single galvos, built by hand.

    A QS7X-AG scans 5 degrees across the plane, a QS10Y-AG in it, a 3.5 mm beam of 555 nm. The
    relay is an AC254-075-A and an AC508-150-A (f 75 and 150 mm): the first galvo's face on
    the first lens's front focal point, the second lens's front focal point on the first's back
    one, the second galvo's face on the second lens's back focal point. So the first galvo's
    face is imaged onto the second's and the beam does not walk on it, to within the lenses'
    aberration and the galvos' pivot depth; the beam is 7 mm there and the scan angle half as
    large (``tests/test_unit/test_hand_built_lens_relays.py``). A back aperture 15 mm behind
    the second galvo stands for what follows.
    """
    state = OpticalState(fields=[BeamField()], colour_rule=ColourRule.ANGLE)
    first_entry, second_entry = (scanner_catalogue.find_scanner(each) for each in RELAY_SCANNERS)
    scanner_parts.insert_scanner(state, first_entry, FIRST_LENS_Z_MM, rotation_deg=0.0)
    _put_lens_on_plane(state, RELAY_LENSES[0], "its F", f"the {RELAY_SCANNERS[0]}")
    # The second lens takes the light from the focus and sends it out collimated: flipped.
    _put_lens_on_plane(state, RELAY_LENSES[1], "its F", f"F′ of {RELAY_LENSES[0]}", flipped=True)
    last_mirror = scanner_parts.make_scanner(second_entry, 0.0, 90.0, mirrors_before=1)[0]
    last_mirror.z = _front_z_with(state, last_mirror, "itself", f"F′ of {RELAY_LENSES[1]}")
    placement.insert_elements(state, [last_mirror])
    for index in (0, len(state.elements) - 1):
        scanners.change_scan(
            state, index, True, {"max_angle_deg": RELAY_SCAN_DEG, "angle_count": 3}
        )
    scanners.set_scan_pattern(state, ScanPattern.GRID.value)
    # Placing a scanner made the beam as wide as it is rated for.
    all_fields.set_all_fields(state, "diameter_mm", RELAY_BEAM_MM)
    aperture = apertures.make_aperture(
        last_mirror.z + RELAY_BACK_APERTURE_GAP_MM, RELAY_BACK_APERTURE_MM
    )
    placement.insert_elements(state, [aperture])
    set_back_aperture(state, len(state.elements) - 1)
    state.image_z = aperture.z + gaps.MIN_IMAGE_GAP_MM
    return state


def two_photon_cousa() -> OpticalState:
    """A two-photon microscope's scan engine with the Cousa from its published lenses
    (``lenscatalog.cousa``), its sample under 0.17 mm of cover glass and 0.35 mm of sea water.

    A GVS002 close-coupled galvo pair turns a 5 mm Gaussian beam of 920 nm through 7.5 degrees
    either way on each axis (3 x 3 scan points), its midpoint where the scan lens's focus is. The
    objective's input face is the back aperture. The scan lens is a Plossl pair of two
    AC508-100-B (f 50 mm), the tube lens an ACT508-200-B, and together they make the beam 20 mm
    wide at the objective, whose input stop is 20 mm across. The objective's correction collar is
    at its mark for 0.17 mm. (With a thicker glass its best setting is not quite the glass's mark:
    ``correction_collar``.) The distances are those that ``optimise_gap`` gave for the lenses,
    and the sample is where the light focuses.
    """
    state = OpticalState(fields=[BeamField()], colour_rule=ColourRule.ANGLE)
    scanner_parts.insert_scanner(state, scanner_catalogue.find_scanner(PAIR_PART), FIRST_LENS_Z_MM)
    scanners.set_scan_pattern(state, ScanPattern.GRID.value)
    for index in range(len(state.elements)):
        scanners.change_scan(
            state, index, True, {"max_angle_deg": COUSA_SCAN_DEG, "angle_count": 3}
        )
    all_fields.set_all_fields(state, "diameter_mm", COUSA_BEAM_MM)
    all_fields.set_all_fields(state, "wavelength_nm", TWO_PHOTON_NM)
    state.beam_profile = BeamProfile.GAUSSIAN
    state.selected_field_index = len(state.fields) // 2  # the centre of the scan
    # The distances from the scan lens's focus on are those of the lenses; put it midway
    # between the mirrors.
    offset_mm = 0.5 * (state.elements[0].z + state.elements[-1].z) - COUSA_SCAN_FOCUS_Z_MM
    scan_lens = make_lens(
        vendors.load_catalog().find("AC508-100-B", "Thorlabs"), COUSA_SCAN_LENS_Z_MM + offset_mm
    )
    placement.insert_elements(state, [scan_lens])
    plossl.make_plossl(state, len(state.elements) - 1)
    tube_lens = _catalogue_lens("ACT508-200-B", flipped=True)
    tube_lens.z = COUSA_TUBE_LENS_Z_MM + offset_mm
    objective = _catalogue_lens(cousa.PART_NUMBER, vendor="Other")
    objective.z = COUSA_OBJECTIVE_Z_MM + offset_mm
    correction_collar.set_cover_glass_of(objective, cousa.USUAL_COVER_GLASS_MM)
    glass = windows.make_window(
        COVER_GLASS_SIZE_MM,
        cousa.USUAL_COVER_GLASS_MM,
        "N-BK7",
        z=objective.back_z + COUSA_TO_COVER_GLASS_MM,
    )
    state.elements += [tube_lens, objective, glass]
    set_back_aperture(state, len(state.elements) - 2)
    state.image_z = glass.back_z + cousa.WATER_BEHIND_GLASS_MM
    media.set_gap_medium(state, len(state.elements) - 1, "SEAWATER")
    return state


def light_sheet_tunable_lens() -> OpticalState:
    """The detection path of a light-sheet microscope focused by a tunable lens (ETL), after Fahrbach
    et al., "Rapid 3D light-sheet microscopy with a tunable lens", Opt. Express 21, 21010 (2013),
    **traced backwards**: from the camera (the source plane) to the sample (the image plane).

    In the microscope the light goes from the sample to a camera that stays still, and the ETL sets
    which plane of the sample the camera sees sharply. Light goes the same way back, so that plane
    is where light from the camera comes to a focus: tune the ETL with "Lock focus" on, and the image
    plane is the plane that the camera sees.

    From the camera: a 4f relay of two 100 mm achromats, to the image that the tube lens makes; the
    tube lens; and a 10x/0.3 objective in water (both ideal). The ETL is half way along the relay,
    where the objective's back focal plane is imaged, with an offset lens of -75 mm behind it, so that
    the pair can converge or diverge the light. The magnification hardly changes with its power. The
    ETL starts where the camera sees the plane at the objective's own focus.

    "Light delivered" says little here: it is the share of what the first achromat would take from
    the camera, were that a lamp, of which the objective's back aperture passes little.

    The paper does not give the distances, the tube lens, which part the offset lens is or which side
    of the ETL it is on; those here are ours. The distances are those of a 4f system. The offset
    lens is on the sample's side, as the paper's magnification is 9.0, below the objective's 10: the
    other way round it would be above.
    """
    camera_z = OBJECT_Z_MM
    state = OpticalState(
        fields=[
            ObjectPoint(
                height_y_mm=height_mm,
                numerical_aperture=ETL_OBJECTIVE_NA / ETL_MAGNIFICATION,
                wavelength_nm=ETL_NM,
            )
            for height_mm in (0.0, ETL_FIELD_MM * ETL_MAGNIFICATION)
        ],
        source_z=camera_z,
        source_gap_locked=False,
        colour_rule=ColourRule.ANGLE,
    )
    # The first achromat makes the light parallel, so its more curved face is behind.
    focus_z = camera_z
    for flipped in (True, False):
        relay_lens = _catalogue_lens(ETL_RELAY_PART, flipped=flipped)
        before_mm, behind_mm = _focal_distances_mm(relay_lens, ETL_NM)
        relay_lens.z = focus_z + before_mm
        state.elements.append(relay_lens)
        # Of the first: where the ETL goes, and the second's front focus; of the second: the image
        focus_z = relay_lens.back_z + behind_mm
        if flipped:
            membrane_z = focus_z
    tube_z = focus_z + ETL_TUBE_FOCAL_LENGTH_MM
    objective_z = tube_z + ETL_TUBE_FOCAL_LENGTH_MM + ETL_OBJECTIVE_FOCAL_LENGTH_MM
    state.elements += [
        make_ideal_relay_lens(ETL_TUBE_FOCAL_LENGTH_MM, tube_z, 30.0),
        make_ideal_relay_lens(ETL_OBJECTIVE_FOCAL_LENGTH_MM, objective_z, 16.0),
    ]
    state.elements[-2].label, state.elements[-1].label = "Tube lens", "Objective"
    # The objective's back aperture limits the light, on its back focal plane. Filled from every
    # point of the camera, as the light of the microscope passes it.
    back_aperture = apertures.make_aperture(
        objective_z - ETL_OBJECTIVE_FOCAL_LENGTH_MM,
        2.0 * ETL_OBJECTIVE_FOCAL_LENGTH_MM * ETL_OBJECTIVE_NA,
    )
    back_aperture.label = "Objective's back aperture"
    back_aperture.is_stop = True
    state.fields_fill_stop = True
    placement.insert_elements(state, [back_aperture])
    state.image_z = objective_z + ETL_OBJECTIVE_FOCAL_LENGTH_MM * ETL_WATER_INDEX
    media.set_gap_medium(state, len(state.elements) - 1, "WATER")

    # The membrane is in front of the liquid, on the side where the light is nearly parallel. The
    # offset lens moves the image of the objective's back focal plane a little (1/a - 1/b = 1/75).
    offset_lens = _catalogue_lens(ETL_OFFSET_PART, flipped=True)
    to_offset_mm = ETL_LIQUID_MM + ETL_WINDOW_MM + OFFSET_LENS_TO_ETL_MM + offset_lens.thickness
    membrane_z -= to_offset_mm**2 / ETL_OFFSET_FOCAL_LENGTH_MM
    offset_lens.z = membrane_z + to_offset_mm - offset_lens.thickness
    offset_lens.label = "Offset lens"
    placement.insert_elements(state, [offset_lens])
    etl_id = instruments.add_instrument(
        state,
        tunable_lens.KIND_NAME,
        {**ETL_LENS, "power_dpt": ETL_START_POWER_DPT},
        membrane_z - ETL_AIR_MM - ETL_WINDOW_MM,
    )
    state.assembly_names[etl_id] = "ETL"
    return state


def _focal_distances_mm(lens: PlacedLens, wavelength_nm: float) -> tuple[float, float]:
    """From a lens's front focus to its front, and from its back to its back focus (mm)."""
    alone = OpticalState(elements=[lens], fields=[BeamField(wavelength_nm=wavelength_nm)])
    distances_mm = {
        plane.kind: plane.distance_mm for plane in key_planes.own_focal_planes(alone, 0)
    }
    before_mm = distances_mm[key_planes.FRONT_FOCAL]
    behind_mm = distances_mm[key_planes.REAR_FOCAL]
    assert before_mm is not None and behind_mm is not None  # a lens's focal points have one
    return before_mm, behind_mm


def laser_power_control() -> OpticalState:
    """Setting a laser's power with a half-wave plate and a polarising cube (#592).

    A red laser, linearly polarised so that all of it would go straight through the cube to the
    card (the image plane). The plate turns the polarisation by twice the angle it is itself
    turned, and the cube sends the part at right angles out of its side. The plate starts at 22.5
    degrees from the laser's polarisation, where about half goes each way: turned by 22.5 degrees
    one way nearly all the light reaches the card, the other way nearly none.
    """
    state = OpticalState(
        fields=[BeamField(diameter_mm=POWER_BEAM_MM, wavelength_nm=HENE_NM)],
        beam_profile=BeamProfile.GAUSSIAN,  # a laser
        source_z=POWER_PLATE_Z_MM,
        image_z=POWER_CARD_Z_MM,
    )
    polarisation.set_source(state, "linear", 90.0)  # straight through a cube that turns to +y
    plate = polarisation_plates.make_plate(
        "half_wave_plate", 67.5, HENE_NM, coating=POWER_COATING, z=POWER_PLATE_Z_MM
    )
    cube = beam_splitter_cube.make_cube(
        coating=POWER_COATING, kind="polarising", turns=False, z=POWER_CUBE_Z_MM
    )
    placement.insert_elements(state, [plate, cube])
    return state


def cooke_triplet() -> OpticalState:
    """Optiland's Cooke triplet (``optiland.samples.objectives.CookeTriplet``), as in its
    through-focus spot diagram example.

    Three glass lenses (SK16, F2, SK16) at f/5, with the stop on the back of the middle one,
    scaled up COOKE_TRIPLET_SCALE times, to 100 mm focal length. Beams 20 mm across at 0, 14 and
    20 degrees, at 550 nm, and on the axis at 480 and 650 nm. Each lens is sized to the light,
    as in ``_optiland_sample``.
    """
    optic = CookeTriplet()
    optic.updater.scale_system(COOKE_TRIPLET_SCALE)
    return _optiland_sample(optic, "Cooke triplet lens")


def reverse_telephoto() -> OpticalState:
    """Optiland's reverse telephoto lens (``optiland.samples.objectives.ReverseTelephoto``),
    as in its image simulation example: a wide-angle lens with much distortion.

    Six glass lenses at f/6.7. Optiland's lens has a focal length of 2 mm, too small to see on
    the bench, so the whole design is scaled up to REVERSE_TELEPHOTO_FOCAL_LENGTH_MM (by about
    25: 130 mm from the first lens to the image). Distortion and the f-number are unchanged;
    lengths and blur are larger by that factor. Beams 7.5 mm across at 0, 21 and 30 degrees,
    at 588 nm, and on the axis at 486 and 656 nm. Its stop, a plain plane in air between the
    fourth and fifth lenses, blocks no light, and so is not put on the bench (as on importing
    the design).
    """
    optic = ReverseTelephoto()
    optic.updater.scale_system(REVERSE_TELEPHOTO_FOCAL_LENGTH_MM / optic.paraxial.f2())
    return _optiland_sample(optic, "Reverse telephoto lens")


def _optiland_sample(optic: Optic, lens_name: str) -> OpticalState:
    """One of Optiland's sample lenses on the bench, imported as an Optiland file is
    (``optiland_json.import_optic``).

    The lenses are called ``lens_name`` and their number. Optiland gives the surfaces no size,
    and works them out from the rays, as Zemax does for a size left automatic: each lens is
    made LENS_SIZE_MARGIN wider than the light on its widest surface
    (``optiland_json.ray_semi_apertures_mm``).
    """
    ray_reach_mm = optiland_json.ray_semi_apertures_mm(optic)
    state = optiland_json.import_optic(optic, LensCatalog([])).state
    state.imported_from = None  # a temporary file, of which the user knows nothing
    first_surface_z = state.elements[0].z
    for number, lens in enumerate(state.lenses, start=1):
        lens.part_number = f"{lens_name} {number}"
        thicknesses_mm = [surface.thickness_after for surface in lens.surfaces[:-1]]
        surface_z = lens.z + np.cumsum([0.0, *thicknesses_mm])
        reach_mm = [
            height_mm
            for z_mm in surface_z
            for vertex_z_mm, height_mm in ray_reach_mm
            if abs(first_surface_z + vertex_z_mm - z_mm) < SAME_SURFACE_MM
        ]
        assert len(reach_mm) == len(lens.surfaces)  # every lens surface is one of Optiland's
        lens.semi_aperture = LENS_SIZE_MARGIN * max(reach_mm)
    return state


def _catalogue_lens(
    part_number: str, flipped: bool = False, vendor: str = "Thorlabs"
) -> PlacedLens:
    """A catalogue lens at FIRST_LENS_Z_MM, turned round if ``flipped``."""
    lens = make_lens(vendors.load_catalog().find(part_number, vendor), FIRST_LENS_Z_MM)
    if flipped:
        bench = OpticalState(elements=[lens])
        assemblies.flip_lens(bench, 0)
    return lens


def _front_focal_distance_mm(state: OpticalState) -> float:
    """From the front focal point of the lenses to the first lens's front vertex (mm)."""
    ffd = compute_annotations(state).length("ffd")
    assert ffd is not None  # lenses with a focal length have a front focal point
    return ffd.end_z_mm - ffd.start_z_mm


def _collimate_and_lock(
    state: OpticalState, element_index: int, measure_after_element_index: int | None = None
) -> None:
    """Set the gap behind an element so that the light leaving the lenses is parallel, and
    lock it."""
    result = gap_optimisation.optimise_gap(
        state,
        element_index,
        gap_optimisation.COLLIMATE,
        consider_flips=False,
        measure_after_element_index=measure_after_element_index,
    )
    gap_optimisation.apply_optimisation(state, result, lock=True)


_TELESCOPE_VIEW = OpeningView(plots=("spot", "distortion", "wavefront_map"))

# The examples offered in the GUI: the submenus, and in each the names and designs.
EXAMPLE_MENUS: dict[str, dict[str, tuple[Callable[[], OpticalState], OpeningView]]] = {
    "Examples: basic": {
        "Galilean beam expander": (
            galilean_beam_expander,
            OpeningView(plots=("spot", "alignment_card", "zernike")),
        ),
        "Galilean telescope": (galilean_telescope, _TELESCOPE_VIEW),
        "Keplerian telescope": (keplerian_telescope, _TELESCOPE_VIEW),
        "Basic microscope": (basic_microscope, OpeningView()),
        "Laser power control, half-wave plate and cube": (
            laser_power_control,
            # The plate is selected, to be turned at once
            OpeningView("Field", ("alignment_card",), view_3d=True, selected_element=0),
        ),
        "Relay imaging an optical fibre": (
            light_guide_relay,
            OpeningView(plots=("spot", "footprint_diagram")),
        ),
        "Paraxial Kohler illumination": (
            paraxial_kohler_illumination,
            OpeningView(plots=("spot", "footprint_diagram"), footprints_on_image=True),
        ),
    },
    "Examples: custom optics": {
        "Reverse telephoto (Optiland)": (
            reverse_telephoto,
            OpeningView(plots=("spot", "distortion", "mtf")),
        ),
        "Cooke triplet (Optiland)": (cooke_triplet, OpeningView()),
        "Light-sheet detection with an ETL, camera to sample": (
            light_sheet_tunable_lens,
            # The ETL is selected, and the image plane follows the plane that the camera sees
            OpeningView(plots=("spot", "wavefront_map"), selected_element=1, lock_focus=True),
        ),
    },
    "Examples: scanning": {
        "Parabolic scan engine from catalogue parts": (
            parabolic_scan_engine_catalogue,
            OpeningView(plots=("spot",), view_3d=True),
        ),
        "Galvo pair, scan and tube lens": (galvo_pair_scan_tube_catalogue, SCAN_FOOTPRINT_VIEW),
        "4f relay between two galvos": (relay_4f_galvos_catalogue, SCAN_FOOTPRINT_VIEW),
        "Two-photon microscope, Cousa objective": (
            two_photon_cousa,
            OpeningView(
                "Field", ("footprint_diagram", "field_curvature", "quality"), quality="Strehl"
            ),
        ),
    },
}
# In no menu, but scripts and agents that ask for them by name still get them
UNLISTED_EXAMPLES: dict[str, Callable[[], OpticalState]] = {
    "4f scan system": scan_relay,
    "Relay imaging a tissue phantom": phantom_relay,
}
# Every example by its name
EXAMPLES: dict[str, Callable[[], OpticalState]] = {
    name: build for menu in EXAMPLE_MENUS.values() for name, (build, _view) in menu.items()
} | UNLISTED_EXAMPLES
EXAMPLE_VIEWS: dict[str, OpeningView] = {
    name: view for menu in EXAMPLE_MENUS.values() for name, (_build, view) in menu.items()
}
