"""Scripting RayCrafter from Python: ``Bench``, a lens bench you drive with method calls.

A ``Bench`` can do everything the GUI (except undo) and the AI agent tools can: search the lens
catalogue, place, move, flip and delete lenses, set and lock the gaps between them, group
lenses into assemblies (such as Plossl pairs) and save them as user parts, add glass windows and
fill gaps with immersion media (water, oil, custom), edit the fields
(beams), move the image plane, autofocus, run the analyses, draw the plots, write the HTML
report, save and open project files, and import and export Zemax .zmx files. It does not
import Qt.

There are two kinds of bench:

- ``Bench()`` is *headless*: the design lives in your Python process and nothing is shown.
- ``Bench.connect()`` drives the RayCrafter window that is open on this computer. Every edit
  happens in the window, which redraws as it would for a drag, so you can watch a script
  work, and the script sees changes made by hand in the window. This uses the same local link
  as the AI agent server (``raycrafter.control.link``).

Both kinds behave the same. Edits go through the same code as the agent tools
(``raycrafter.control.tools.DesignTools``), so the rules are those of the GUI: lenses never
overlap, a dragged lens swaps places with a neighbour it is pushed past the middle of, and so
on. A request that makes no sense (an unknown part number, an index with no lens) raises
``ValueError`` with an explanation. Analyses always run in your process, on a copy of the
design, and return full-resolution NumPy results.

Conventions
-----------
- Distances are in mm, measured along the optical axis (z) from the start of the axis, where
  the beams start. Light travels towards larger z. With fold mirrors the design stays a
  straight line: z is the distance along the light path, behind a mirror too. For where a
  point is in space, use ``Bench.position_in_space``.
- Angles are in degrees, vergence in dioptres (1/m, positive converging), wavelengths in nm.
- Elements (lenses, apertures and fold mirrors) are numbered from 0 in order along the axis; fields from
  0 in the order they were added. An element's index changes if it is moved past a
  neighbour or something is added in front of it, so to hold on to one keep its id
  (``ElementInfo.id``): every method that takes an ``element`` accepts its index or its id.
  The id stays with the element through moves, flips and undo, and passes to a lens that
  replaces it. Ids are not saved in files: opening or importing a design, or choosing a
  named design saved in a file, gives new ones.
- ``bench.elements`` and ``bench.fields`` return snapshots (``ElementInfo``, ``FieldInfo``):
  plain records that do not change when the design does. To change the design, call a
  ``Bench`` method.
- One field is *selected*. Autofocus works on it, and so do the single-field analyses
  (through-focus, MTF, ray fan, field curvature, distortion) unless you pass
  ``field_index``.

Example
-------
>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> first = bench.add_lens("AC254-100-A")  # placed at z = 100 mm
>>> second = bench.add_lens("AC254-050-A", front_z_mm=150)
>>> second
ElementInfo(index=1, id='e...', kind='lens', part_number='AC254-050-A', front_z_mm=150.0, ...)
>>> bench.set_field(0, diameter_mm=8, wavelength_nm=633)
FieldInfo(index=0, kind='beam', diameter_mm=8.0, angle_deg=0.0, ...)
>>> round(bench.autofocus(), 1)  # image plane to the best focus
180.7
>>> summary = bench.summary()
>>> round(summary.effective_focal_length_mm, 1), round(summary.f_number, 2)
(48.5, 6.06)
>>> figure = bench.plot("spot_diagram")  # a matplotlib Figure
>>> figure.savefig("spot.png")  # doctest: +SKIP

Driving the window instead (RayCrafter must be running, with its agent link on):

>>> bench = Bench.connect()  # doctest: +SKIP
>>> bench.move_element(0, front_z_mm=120)  # doctest: +SKIP
"""

from __future__ import annotations

import copy
import webbrowser
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

from raycrafter.aberrated_lens_methods import AberratedLensMethods
from raycrafter.analysis_methods import AnalysisMethods
from raycrafter.aperture_methods import ApertureMethods
from raycrafter.assembly_methods import AssemblyMethods
from raycrafter.beam_expander_methods import BeamExpanderMethods
from raycrafter.collar_methods import CollarMethods
from raycrafter.collection_search_methods import CollectionSearchMethods
from raycrafter.collimation_methods import CollimationMethods
from raycrafter.control.collar_tools import collar_properties
from raycrafter.control.cube_tools import cube_properties
from raycrafter.control.link import LinkClient, LinkUnavailable
from raycrafter.control.polarisation_tools import plate_properties
from raycrafter.control.tools import DesignTools
from raycrafter.core import cage_cubes, gaps, lens_coating, return_pass
from raycrafter.core.back_aperture import clear_rectangle_half_sides_mm
from raycrafter.core.element_drawing import black_box_facing
from raycrafter.core.evaluation_plane import evaluated_state
from raycrafter.core.field_colours import field_colours
from raycrafter.core.materials import material_label
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_apertures import input_stop_diameter_mm
from raycrafter.core.state import (
    BeamField,
    ColourRule,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedMirror,
    PlacedObstruction,
    plain_reference,
    state_from_dict,
)
from raycrafter.cube_methods import CubeMethods
from raycrafter.cylinder_methods import CylinderMethods
from raycrafter.design_files import DesignFileMethods
from raycrafter.detector_methods import DetectorMethods
from raycrafter.field_methods import FieldMethods
from raycrafter.finite_source_methods import FiniteSourceMethods
from raycrafter.fold_mirror_methods import FoldMirrorMethods
from raycrafter.gap_methods import GapMethods
from raycrafter.gap_search_methods import GapSearchMethods
from raycrafter.glass_methods import GlassMethods
from raycrafter.image_methods import ImageMethods
from raycrafter.instrument_methods import InstrumentMethods
from raycrafter.label_methods import LabelMethods
from raycrafter.lens_coating_methods import LensCoatingMethods
from raycrafter.lens_swap_methods import LensSwapMethods
from raycrafter.lenscatalog import vendors
from raycrafter.lenscatalog.catalog import CatalogEntry, LensCatalog
from raycrafter.lenscatalog.selection import search_catalog
from raycrafter.medium_methods import MediumMethods
from raycrafter.named_design_methods import NamedDesignMethods
from raycrafter.objective_methods import ObjectiveMethods
from raycrafter.obstruction_methods import ObstructionMethods
from raycrafter.parts_list_methods import PartsListMethods
from raycrafter.phantom_methods import PhantomMethods
from raycrafter.plane_methods import PlaneMethods
from raycrafter.plate_tilt_methods import PlateTiltMethods
from raycrafter.polarisation_methods import PolarisationMethods
from raycrafter.polarisation_part_methods import PolarisationPartMethods
from raycrafter.polychromatic_methods import PolychromaticMethods
from raycrafter.report import build_report_html, figures
from raycrafter.report.html_report import report_title
from raycrafter.return_pass_methods import ReturnPassMethods
from raycrafter.scan_lens_methods import ScanLensMethods
from raycrafter.scan_relay_methods import ScanRelayMethods
from raycrafter.scanner_methods import ScannerMethods
from raycrafter.search_results_methods import SearchResultsMethods
from raycrafter.stop_methods import StopMethods
from raycrafter.sweep_methods import SweepMethods
from raycrafter.tolerance_methods import ToleranceMethods
from raycrafter.tube_lens_methods import TubeLensMethods
from raycrafter.wavefront_methods import WavefrontMethods
from raycrafter.window_methods import WindowMethods

PLOT_KINDS = figures.PLOT_KINDS


# ----------------------------------------------------------------------------- snapshots


@dataclass(frozen=True)
class ElementInfo:
    """A snapshot of one element on the bench, as returned by ``Bench.elements``.

    An element is a lens (``kind`` "lens"), a variable aperture, an iris (``kind``
    "aperture"), a flat fold mirror (``kind`` "fold_mirror"), a curved mirror (``kind``
    "curved_mirror", #373), an obstruction with spider vanes (``kind`` "obstruction", #374)
    or a section of a cage cube (``kind`` "cube_section", #450: the openings either side of
    its optic; the cube is a live instrument, ``Bench.instruments``).
    The properties only a lens has are None (or False) for the others, and the mirror's own
    properties (``incidence_deg`` to ``length_mm``, ``radius_mm`` and
    ``conic``) are None for the others. Every z is a distance along the light path, which a
    fold mirror bends in space but not in the design (see ``Bench.position_in_space``).

    Attributes
    ----------
    index : int
        Position in the row of elements, from 0 at the left (smallest z). It changes as
        elements are added, removed or moved past each other.
    id : str
        Names this element wherever it is moved to (see ``Bench.element``).
    kind : str
        "lens", "aperture", "fold_mirror", "curved_mirror", "obstruction" or "cube_section".
    part_number : str or None
        Catalogue part number, e.g. ``"AC254-100-A"``. A paraxial lens is called e.g.
        ``"Paraxial f=+100 mm"``; a lens loaded from a ZMX file that matched no catalogue
        part is called e.g. ``"Imported lens 1"``. None for an aperture or a mirror, except a
        catalogue mirror (#481, #534), whose ``vendor`` and ``part_number`` name it.
    front_z_mm, back_z_mm : float
        z of the front and back vertices (the same for an aperture or a mirror: for a mirror, where
        the axis meets its face).
    thickness_mm : float
        Front-to-back vertex thickness (0 for a paraxial lens, an aperture or a mirror).
    clear_diameter_mm : float or None
        The diameter that lets light through; rays outside it are blocked. For an aperture
        it is the diameter it is set to (see ``Bench.set_aperture``), None while it is open or
        rectangular (see ``shape``). Of a rectangular lens or window it is the height.
        None for a mirror: see its own sizes.
    focal_length_mm : float or None
        Effective focal length (negative for a diverging lens), from the catalogue or the
        paraxial lens; None for an imported lens that is not in the catalogue. Of a curved
        mirror, ``radius_mm / 2`` (of an off-axis parabola, its reflected focal length).
    flipped : bool
        True if the lens is turned round relative to the catalogue. For a datasheet objective:
        its light goes to a sample behind it, and does not come from one in front (#648).
    assembly : int or None
        Elements that share a number form an assembly (such as a Plossl pair), which moves
        and flips as one.
    assembly_name : str or None
        The name of that assembly, e.g. ``"Plossl pair"``.
    is_paraxial : bool
        True for an ideal, aberration-free thin lens.
    gap_after_mm : float
        Air gap from the back vertex to the next element's front vertex, or to the image
        plane for the last one (see ``Bench.set_gap``).
    gap_after_locked : bool
        True if that gap is locked (see ``Bench.lock_gap``).
    vendor : str or None
        Who makes the lens, e.g. ``"Thorlabs"``; None for an imported or paraxial lens.
    mount_type : str or None
        ``"Mounted"`` or ``"Unmounted"``; None if unknown, as for most catalogue lenses.
    surface_range : tuple of (int, int) or None
        Numbers of the element's first and last surface, the object being surface 0; None for
        an open aperture, which has none. An exported ZMX file may number them higher (a
        surface for the stop at the source plane or a virtual stop, fold mirrors' breaks; see
        ``core.zmx_export``).
    is_stop : bool
        True if the element is the aperture stop (see ``Bench.set_stop``).
    is_back_aperture : bool
        True if the beams are looked at on this element (see ``set_back_aperture``).
    incidence_deg : float or None
        Of a mirror: the angle between the light's direction and the face's normal (the path
        turns by 180 minus twice this).
    tilt_deg : float or None
        Of a flat mirror at incidence 0: how far it is turned from square to the axis, towards
        ``turn_deg``. The light leaves by twice this, and the axis goes straight back.
    turn_deg : float or None
        Of a mirror: the direction the light turns towards, seen along the light in front of
        the mirror: 0 is +x, 90 is +y, 180 is -x, 270 is -y.
    shape : str or None
        Of a mirror or an obstruction: "round", "ellipse" or "rectangle". "rectangle" of a
        rectangular aperture, lens or window (#23), and None of any other of these.
    diameter_mm, width_mm, length_mm : float or None
        Of a mirror: the diameter of a round face (of an ellipse, its minor diameter, across
        the tilt) and the width (across the tilt) and length (along it) of a rectangular one.
        All three are given whatever the shape; the shape says which counts. Of an
        obstruction: the diameter of a round body, the width (along x) of an ellipse or a
        rectangle (``length_mm`` None). Of a rectangular aperture, lens or window (#23): the
        width along x, as it stands on the bench (the height is ``height_mm``).
    radius_mm : float or None
        Of a curved mirror: its radius of curvature at the vertex, positive for a concave
        (focusing) mirror; None for a flat one and for anything else.
    conic : float or None
        Of a mirror: its conic constant (0 a sphere, -1 a paraboloid; 0 for a flat one).
    off_axis_deg : float or None
        Of a mirror: its off-axis angle if it is an off-axis parabola (#376), else 0. Its
        ``focal_length_mm`` is then the reflected focal length and ``radius_mm`` the parent's.
    collimates : bool
        True for an off-axis parabola turned to collimate light from its focus (#376).
    label : str or None
        The name the user gave the element (#109), "" if none; it is then called by its usual
        name (a lens's part number). None only for an ``ElementInfo`` made by hand.
    is_window : bool
        True for a flat glass window (#185), which is a lens (``kind`` "lens") with two flat
        faces: its size is ``clear_diameter_mm`` and ``thickness_mm`` (see
        ``Bench.add_window``).
    window_material : str or None
        Of a window: its material, as ``Bench.window_materials`` names it (a custom glass has
        a name such as ``"MODEL nd=1.45 Vd=60"``).
    window_coating : str or None
        Of a window: the coating on both faces, "Uncoated" if none.
    is_black_box : bool
        True for a vendor's black-box lens (a Whitebox part, #266), traced by a surrogate fitted
        to the vendor's data rather than from a prescription. False for everything else.
    reversed : bool
        True for a black box turned round (``flip_lens``, #299): its output side (the sample, for
        an objective; the focus, for a scan lens) faces the light, and rays are traced backwards
        through it. False for everything else.
    facing : str or None
        Of a black box: which side faces the light, in words, e.g. "back aperture side faces
        the light" or, reversed, "sample side faces the light". None for any other element.
    input_stop_diameter_mm : float or None
        Of a black box whose vendor file has a stop on its input plane (the Cousa's, #294): that
        stop's diameter. Rays beyond it are stopped, whatever ``clear_diameter_mm`` (the drawn
        size of the box) says. None for any other element.
    is_objective : bool
        True for a datasheet objective (#355, ``Bench.add_objective``): an aplanatic virtual
        objective with no lenses. It is also a paraxial lens (``is_paraxial``) of its focal length.
    objective : dict or None
        Of a datasheet objective: its values (``focal_length_mm``, ``numerical_aperture``,
        ``object_index``, ``working_distance_mm``, ``pupil_diameter_mm``, ``pupil_distance_mm``,
        ``field_limit``; None where not stated). None for every other element.
    sine_condition : bool
        True for an ideal lens that sends light to the sample as an objective does: the one that a
        relay found by ``find_scan_relay`` has at the back aperture. It is a paraxial lens too.
    provenance : str or None
        How far the part can be trusted: "datasheet-only" for a datasheet objective, else None.
    discontinued : bool
        True for a catalogue lens its maker no longer sells.
    scan : dict or None
        Of a scanning mirror (#375, ``Bench.set_mirror_scan``): ``max_angle_deg``,
        ``angle_count`` and ``pivot_depth_mm``; None for anything else.
    medium_after : str
        What fills the gap behind the element (#186): "air", or a medium's name (see
        ``Bench.available_media``). Behind the last element it is what the image is in.
    medium_after_label : str
        That medium as a person reads it, e.g. "Water".
    aberrations : dict or None
        Of a paraxial lens with aberrations (#323, ``Bench.add_aberrated_lens``): its
        ``full_field_deg`` and the terms ``w040_um``, ``w131_um``, ``w222_um``, ``w220_um`` and
        ``w311_um`` (lengths; in waves they depend on the wavelength). None for every other
        element, a plain paraxial lens included.
    height_mm, centre_x_mm, centre_y_mm : float or None
        Of an obstruction (#374, ``Bench.add_obstruction``): the height (along y) of an
        elliptical or rectangular body, and where the body's centre is. The height is also that
        of a rectangular aperture, lens or window. None for the others.
    vane_count, vane_width_mm, vane_angle_deg : int, float, float or None
        Of an obstruction: its spider vanes, how wide they are and the first one's direction
        (from +x towards +y). None for the others.
    tilt_x_deg, tilt_y_deg : float
        Of a flat plate tilted by ``Bench.set_plate_tilt`` (#425): its tilt about x or about
        y, about its centre (one of them is 0). 0 for everything else.
    coating : str or None
        Of a lens of real glass: how its faces are coated, from the catalogue or as set by
        ``Bench.set_lens_coating`` (#316); "Unknown" if neither says, when it is taken as
        uncoated. None for everything else (a window's is ``window_coating``).
    can_set_coating : bool
        True if ``Bench.set_lens_coating`` can set it: the catalogue does not state it.
    return_of : str or None
        Of an element met again on the way back from a mirror (#588, ``Bench.send_light_back``):
        the id of the same part on the first pass, which an edit of either changes. None for
        every other element.
    beam_splitter_cube : dict or None
        Of a beam splitter cube (#592, ``Bench.add_beam_splitter_cube``), which is also a square
        window: its ``size_mm``, ``side_deg``, ``turns`` and ``turns_back``, and how it shares the light
        (``kind``, ``turned_share``, ``p_transmitted``, ``s_turned``). None for every other element.
    correction_collar : dict or None
        Of an objective with a correction collar (``Bench.set_correction_collar``): the
        ``cover_glass_mm`` at its mark, the ``gap_mm`` that is, and the range of each.
    polarisation_plate : dict or None
        Of a wave plate or polariser (#592, ``Bench.add_polarisation_plate``), which is also a round
        window: its ``kind``, ``axis_deg``, ``design_wavelength_nm`` and ``extinction_ratio``. None
        for every other element.
    outside_diameter_mm : float or None
        Of a lens: the outside diameter of its glass (#145), by which it is drawn, spaced and
        exported to CAD; ``clear_diameter_mm`` where no other is known. Of a rectangular one it
        is the height. None for an element that is not a lens.
    """

    index: int
    id: str
    kind: str
    part_number: str | None
    front_z_mm: float
    back_z_mm: float
    thickness_mm: float
    clear_diameter_mm: float | None
    focal_length_mm: float | None
    flipped: bool
    assembly: int | None
    assembly_name: str | None
    is_paraxial: bool
    gap_after_mm: float
    gap_after_locked: bool
    vendor: str | None
    mount_type: str | None
    surface_range: tuple[int, int] | None
    is_stop: bool
    is_back_aperture: bool
    incidence_deg: float | None = None
    tilt_deg: float | None = None
    turn_deg: float | None = None
    shape: str | None = None
    diameter_mm: float | None = None
    width_mm: float | None = None
    length_mm: float | None = None
    radius_mm: float | None = None
    conic: float | None = None
    off_axis_deg: float | None = None
    collimates: bool = False
    label: str | None = None
    is_window: bool = False
    window_material: str | None = None
    window_coating: str | None = None
    is_black_box: bool = False
    reversed: bool = False
    facing: str | None = None
    input_stop_diameter_mm: float | None = None
    medium_after: str = "air"
    medium_after_label: str = "Air"
    aberrations: dict | None = None
    is_objective: bool = False
    objective: dict | None = None
    sine_condition: bool = False
    provenance: str | None = None
    discontinued: bool = False
    scan: dict | None = None
    height_mm: float | None = None
    centre_x_mm: float | None = None
    centre_y_mm: float | None = None
    vane_count: int | None = None
    vane_width_mm: float | None = None
    vane_angle_deg: float | None = None
    tilt_x_deg: float = 0.0
    tilt_y_deg: float = 0.0
    coating: str | None = None
    can_set_coating: bool = False
    return_of: str | None = None
    beam_splitter_cube: dict | None = None
    polarisation_plate: dict | None = None
    correction_collar: dict | None = None
    outside_diameter_mm: float | None = None


@dataclass(frozen=True)
class FieldInfo:
    """A snapshot of one field, as in ``Bench.fields``.

    A field is a beam entering from the left (``kind`` "beam"), or a point of a finite
    object on the source plane (``kind`` "object_point", see ``Bench.set_finite_object``).
    The properties of the other kind are None. A beam's diameter, offset, angle and
    vergence are those at the source plane (``Bench.source_z_mm``), which is at the first
    lens unless its gap has been changed.

    Attributes
    ----------
    index : int
        The field's number, from 0.
    kind : str
        "beam" or "object_point"; every field of a design is of the same kind.
    diameter_mm : float or None
        Beam diameter.
    angle_deg : float or None
        Angle of the beam's central ray in y (positive rises): its angle to the axis unless
        ``angle_x_deg`` is not 0.
    angle_x_deg : float or None
        Its angle in x (out of the side view); 0 except for the beams of a tilted galvo imported
        from a ZMX file. The direction is (tan(angle_x_deg), tan(angle_deg), 1).
    vergence_dioptres : float or None
        Positive is converging, negative diverging, 0 collimated.
    offset_mm : float or None
        Height of the beam centre above the axis.
    offset_x_mm : float or None
        Position of the beam centre to the side (x).
    round_across_beam : bool or None
        A beam: True if its diameter is measured across the beam (a laser beam), so a tilted
        beam fills an ellipse ``diameter_mm`` / cos(angle to the axis) long at the source plane; False if it is round
        in the source plane. No effect while the fields fill the stop.
    height_x_mm, height_y_mm : float or None
        Where an object point is on the source plane.
    numerical_aperture : float or None
        An object point's object-space NA: n times the sine of the half-angle of its cone of rays
        on axis (its marginal ray's angle; as Zemax's Object Space NA).
    wavelength_nm : float
        The wavelength it is traced at.
    colour : str
        The hex colour it is drawn in, e.g. ``"#3b7dd8"``.
    colour_follows_wavelength : bool
        True if ``colour`` follows the wavelength, rather than being chosen for the field or
        set by another colour rule (see ``Bench.colour_rule``).
    selected : bool
        True for the field that autofocus and the single-field analyses use.
    scan_angles_deg : tuple of float
        The optical angle of each scanning mirror part way along the path, in the order the
        light meets them (#375, ``Bench.set_mirror_scan``); empty without one.
    """

    index: int
    kind: str
    diameter_mm: float | None
    angle_deg: float | None
    angle_x_deg: float | None
    vergence_dioptres: float | None
    offset_mm: float | None
    offset_x_mm: float | None
    round_across_beam: bool | None
    height_x_mm: float | None
    height_y_mm: float | None
    numerical_aperture: float | None
    wavelength_nm: float
    colour: str
    colour_follows_wavelength: bool
    selected: bool
    scan_angles_deg: tuple[float, ...] = ()


class Bench(
    AberratedLensMethods,
    ObjectiveMethods,
    AnalysisMethods,
    NamedDesignMethods,
    DesignFileMethods,
    ApertureMethods,
    AssemblyMethods,
    InstrumentMethods,
    ReturnPassMethods,
    CollarMethods,
    CollimationMethods,
    DetectorMethods,
    FoldMirrorMethods,
    ScannerMethods,
    ObstructionMethods,
    GapMethods,
    GapSearchMethods,
    CollectionSearchMethods,
    LensSwapMethods,
    TubeLensMethods,
    FiniteSourceMethods,
    ScanLensMethods,
    ScanRelayMethods,
    SearchResultsMethods,
    BeamExpanderMethods,
    GlassMethods,
    FieldMethods,
    PlaneMethods,
    StopMethods,
    SweepMethods,
    WavefrontMethods,
    PolychromaticMethods,
    ImageMethods,
    LabelMethods,
    LensCoatingMethods,
    WindowMethods,
    CubeMethods,
    PolarisationMethods,
    PolarisationPartMethods,
    MediumMethods,
    ToleranceMethods,
    PhantomMethods,
    CylinderMethods,
    PlateTiltMethods,
    PartsListMethods,
):
    """A lens bench: a row of lenses on an optical axis, beams of light and an image plane.

    ``Bench()`` makes a headless bench in this process. To drive the open RayCrafter window
    instead, use ``Bench.connect()``; to start from a file, ``Bench.from_project(path)`` or
    ``Bench.from_zmx(path)``. Saving, opening, importing and exporting are described in
    ``raycrafter.design_files``; assemblies (such as Plossl pairs) and user parts in
    ``raycrafter.assembly_methods``; live instruments (e.g. a 4f relay built from its focal
    lengths) in ``raycrafter.instrument_methods``; light sent back through the same lenses in
    ``raycrafter.return_pass_methods``; the gaps, and the source plane where the
    beams are defined, in ``raycrafter.gap_methods``; editing the fields in ``raycrafter.field_methods``;
    footprints, the back aperture and spot size across the field in ``raycrafter.sweep_methods``; transmission and pulse
    dispersion in ``raycrafter.glass_methods``; the PSF and Strehl ratio in
    ``raycrafter.wavefront_methods``; the analyses at all wavelengths together in
    ``raycrafter.polychromatic_methods``; image simulation in ``raycrafter.image_methods``;
    fold mirrors, and where a point of the folded path is in space, in
    ``raycrafter.fold_mirror_methods``; the paraxial lens with aberrations, for teaching, in
    ``raycrafter.aberrated_lens_methods``; what to buy for the design in
    ``raycrafter.parts_list_methods``; glass windows in ``raycrafter.window_methods``;
    an objective's correction collar in ``raycrafter.collar_methods``;
    the coating of a lens the catalogue does not know in ``raycrafter.lens_coating_methods``;
    immersion media in the gaps in ``raycrafter.medium_methods``; the evaluation plane, where
    the spot, MTF, PSF and the other image-plane analyses are worked out when it is not the
    image plane, in ``raycrafter.plane_methods``.

    Parameters
    ----------
    empty : bool
        If False (the default) the bench starts with the packaged default design,
        ``core/default_design.raycrafter`` (the design the app's first window opens): an
        ACT508-200-A achromat at z = 71 mm, three 25 mm collimated Gaussian beams (488, 546 and
        647 nm) and the image plane at its focus. If True it starts with no lenses and one
        default field.

    Example
    -------
    >>> bench = Bench()
    >>> [lens.part_number for lens in bench.elements]
    ['ACT508-200-A']
    >>> Bench(empty=True).elements
    []
    """

    def __init__(self, empty: bool = False) -> None:
        model = OpticalModel(empty=empty)
        self._tools: DesignTools | None = DesignTools(model)
        self._link: LinkClient | None = None
        self._catalog = model.catalog

    @classmethod
    def connect(cls, endpoint_path: str | Path | None = None) -> Bench:
        """A bench that drives the RayCrafter window open on this computer.

        Every edit is carried out by the window, which redraws so you can watch. Reading the
        design or running an analysis copies the window's current design, including any
        change made by hand, and works on the copy in this process.

        Parameters
        ----------
        endpoint_path : str or Path, optional
            The window's link file. Leave it out to use the usual one
            (``~/.raycrafter/agent_link.json``, or ``$RAYCRAFTER_LINK_FILE``).

        Raises
        ------
        ConnectionError
            If no RayCrafter window answers. Start one with ``raycrafter``; the link is on
            unless it was started with ``--no-agent-link``.

        Example
        -------
        >>> bench = Bench.connect()  # doctest: +SKIP
        >>> bench.is_connected  # doctest: +SKIP
        True
        """
        bench = cls.__new__(cls)
        bench._tools = None
        bench._link = LinkClient(None if endpoint_path is None else Path(endpoint_path))
        bench._catalog = vendors.load_catalog()  # the same packaged catalogue the window has
        bench._call("get_design")  # fails here, with a clear message, if there is no window
        return bench

    @classmethod
    def from_project(cls, file_path: str | Path) -> Bench:
        """A headless bench holding the design in a RayCrafter project (.raycrafter) file.

        Example
        -------
        >>> bench = Bench.from_project("my_design.raycrafter")  # doctest: +SKIP
        """
        bench = cls(empty=True)
        bench.load_project(file_path)
        return bench

    @classmethod
    def from_zmx(cls, file_path: str | Path, configuration: int | None = None) -> Bench:
        """A headless bench holding the design in a Zemax .zmx file.

        Lenses that match a catalogue part become that part; others keep their prescription
        as "Imported lens N". See ``load_zmx`` for the notes on anything simplified, and for
        ``configuration`` (which of the file's configurations; default the saved one).

        Example
        -------
        >>> bench = Bench.from_zmx("my_design.zmx")  # doctest: +SKIP
        """
        bench = cls(empty=True)
        bench.load_zmx(file_path, configuration=configuration)
        return bench

    @property
    def is_connected(self) -> bool:
        """True if this bench drives a RayCrafter window, False if it is headless."""
        return self._link is not None

    def __repr__(self) -> str:
        """A short description, e.g. ``<Bench (headless): 1 lens, 1 field, image at 310 mm>``."""
        state = self._state()
        kind = "connected to the RayCrafter window" if self.is_connected else "headless"
        lens_count, field_count = len(state.lenses), len(state.fields)
        aperture_count = sum(isinstance(element, PlacedAperture) for element in state.elements)
        mirror_count = sum(isinstance(element, PlacedMirror) for element in state.elements)
        apertures = ""
        if aperture_count:
            apertures = f"{aperture_count} aperture{'s' if aperture_count != 1 else ''}, "
        if mirror_count:
            apertures += f"{mirror_count} mirror{'s' if mirror_count != 1 else ''}, "
        return (
            f"<Bench ({kind}): {lens_count} lens{'es' if lens_count != 1 else ''}, {apertures}"
            f"{field_count} field{'s' if field_count != 1 else ''}, "
            f"image at {state.image_z:.1f} mm>"
        )

    # ------------------------------------------------------------------ the catalogue

    @property
    def catalog(self) -> LensCatalog:
        """Every lens that can be placed: part number -> ``CatalogEntry``.

        Example
        -------
        >>> entry = Bench(empty=True).catalog["LA1509-A"]
        >>> entry.focal_length, entry.clear_diameter_mm
        (100.0, 25.4)
        """
        return self._catalog

    def search_lenses(
        self,
        query: str = "",
        min_focal_length_mm: float | None = None,
        max_focal_length_mm: float | None = None,
        min_diameter_mm: float | None = None,
        category: str | None = None,
    ) -> list[CatalogEntry]:
        """Catalogue lenses that pass every given filter, shortest |focal length| first.

        Discontinued parts (``entry.discontinued``), which can still be used, come after all
        the others, unless ``query`` is the start of their part number.

        Parameters
        ----------
        query : str
            Text that must appear in the part number, product family, coating, vendor or
            description (case does not matter), e.g. ``"AC254"``, ``"plano-convex"`` or
            ``"B:"`` for B coating.
        min_focal_length_mm, max_focal_length_mm : float, optional
            Limits on the signed focal length: diverging lenses have negative ones.
        min_diameter_mm : float, optional
            Smallest acceptable outside diameter: 25.4 finds the 1 inch lenses. Where no
            outside size is known, the lens's one size; of a rectangular lens, its height
            (``entry.glass_diameter_mm``). Light gets through ``entry.clear_diameter_mm``,
            which is less for most of Edmund's; Thorlabs states a smaller clear aperture than
            it passes light through (``entry.stated_clear_mm``, #145).
        category : str, optional
            One of ``"Spherical lenses"``, ``"Achromats"``, ``"Air-spaced doublets"``,
            ``"Achromatic triplets"``, ``"Matched achromatic pairs"``, ``"Aspheres"``,
            ``"Cylindrical lenses"`` (power in y only, until turned with
            ``set_lens_rotation``; a rectangular one has ``rectangle_mm``), or for complete
            designs ``"Microscope objectives"``, ``"Eyepieces"``, ``"Coma correctors"``,
            ``"Camera lenses"``; or for mirrors ``"Mirrors"`` (concave and convex, used on
            axis, #534) or ``"Off-axis parabolas"`` (#481: ``focal_length`` is the reflected
            focal length). A mirror's ``entry.is_mirror`` is true; place one with
            ``add_mirror(part_number=...)``, not ``add_lens``.

        Returns
        -------
        list of CatalogEntry
            Each has ``part_number``, ``focal_length``, ``clear_diameter_mm``,
            ``glass_diameter_mm``, ``stated_clear_mm``, ``category``, ``family`` and
            ``coating``; an off-axis parabola also ``off_axis`` (its parent focal length, angle
            and sources), another mirror ``on_axis`` (its radius, conic constant and sources).

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> found = bench.search_lenses("AC254", min_focal_length_mm=49, max_focal_length_mm=51)
        >>> sorted(entry.part_number for entry in found)
        ['AC254-050-A', 'AC254-050-AB', 'AC254-050-B', 'AC254-050-C', 'AC254-050-E', 'AC254-050-E3']
        """
        return search_catalog(
            self._catalog.values(),
            query,
            min_focal_length_mm,
            max_focal_length_mm,
            min_diameter_mm,
            category,
        )

    # ------------------------------------------------------------------ reading the design

    @property
    def elements(self) -> list[ElementInfo]:
        """Snapshots of what is on the bench, left to right along the axis.

        Example
        -------
        >>> lens = Bench().elements[0]
        >>> lens.part_number, round(lens.front_z_mm, 1)
        ('ACT508-200-A', 71.0)
        """
        state = self._state()
        return [self._element_info(state, index) for index in range(len(state.elements))]

    @property
    def fields(self) -> list[FieldInfo]:
        """Snapshots of the fields (beams), in order. There is always at least one.

        Example
        -------
        >>> field = Bench().fields[0]
        >>> field.diameter_mm, field.wavelength_nm, field.selected
        (25.0, 488.0, False)
        """
        state = self._state()
        return [self._field_info(state, index) for index in range(len(state.fields))]

    def element(self, element: int | str) -> ElementInfo:
        """A snapshot of one element as it is now, given its index or its id.

        Parameters
        ----------
        element : int or str
            Its index along the axis, or its id (``ElementInfo.id``).

        Raises
        ------
        ValueError
            If there is no such element.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> doublet = bench.add_lens("AC254-100-A")
        >>> _ = bench.add_lens("LA1509-A", front_z_mm=40)  # goes in front of it
        >>> bench.element(doublet.id).index
        1
        """
        state = self._state()
        return self._element_info(state, state.element_index(element))

    @property
    def image_z_mm(self) -> float:
        """z of the image plane. Change it with ``set_image_z`` or ``autofocus``."""
        return float(self._state().image_z)

    @property
    def image_tangential_radius_mm(self) -> float:
        """Radius of the image surface in the y-z plane (inf: flat). Change it with
        ``set_image_radius``."""
        return float(self._state().image_tangential_radius_mm)

    @property
    def image_sagittal_radius_mm(self) -> float:
        """Radius of the image surface in the x-z plane (inf: flat). Change it with
        ``set_image_radius``."""
        return float(self._state().image_sagittal_radius_mm)

    @property
    def image_conic(self) -> float:
        """Conic constant of the image surface (0: a sphere). Change it with
        ``set_image_radius``."""
        return self._state().image_conic

    @property
    def image_aspheric_coefficients(self) -> tuple[float, ...]:
        """Aspheric terms of the image surface, those of r^2, r^4, ... (empty: none). Change
        them with ``set_image_radius``."""
        return self._state().image_aspheric_coefficients

    @property
    def image_semi_aperture_mm(self) -> float | None:
        """Radius of the round clear opening in the image surface (None: none). Change it with
        ``set_image_semi_aperture``."""
        return self._state().image_semi_aperture_mm

    @property
    def selected_field_index(self) -> int:
        """The field that autofocus and the single-field analyses use (see ``select_field``)."""
        return self._state().selected_field_index

    def state(self) -> OpticalState:
        """A copy of the complete design as RayCrafter stores it, every surface included.

        For advanced use, e.g. with the functions in ``raycrafter.core.analysis``. Changing
        the copy does not change the bench.
        """
        return copy.deepcopy(self._state())

    # ------------------------------------------------------------------ editing lenses

    def add_lens(
        self, part_number: str, front_z_mm: float | None = None, vendor: str | None = None
    ) -> ElementInfo:
        """Put a catalogue lens on the bench and return its snapshot.

        Parameters
        ----------
        part_number : str
            A key of ``catalog``, e.g. ``"AC254-100-A"`` (see ``search_lenses``).
        front_z_mm : float, optional
            Where its front vertex should go. Lenses never overlap, so it goes to the
            nearest place with room, which may be in another gap. Left out, the lens goes
            10 mm after the last lens (or at z = 100 mm on an empty bench).
        vendor : str, optional
            Who makes it, e.g. ``"Thorlabs"``; needed only if two vendors use the number.

        If the lens ends up behind the image plane, the image plane is moved back.

        Raises
        ------
        ValueError
            If the part number is unknown or the lens fits nowhere.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> bench.add_lens("LA1509-A").front_z_mm
        100.0
        >>> bench.add_lens("LA1509-A", front_z_mm=40).index  # goes in front of the first
        0
        """
        if front_z_mm is None:
            result = self._call("add_lens", part_number=part_number, vendor=vendor)
        else:
            result = self._call(
                "insert_lens",
                part_number=part_number,
                front_z_mm=float(front_z_mm),
                vendor=vendor,
            )
        return self.elements[result["new_element_index"]]

    def add_paraxial_lens(
        self,
        focal_length_mm: float,
        front_z_mm: float | None = None,
        diameter_mm: float | None = None,
    ) -> ElementInfo:
        """Put an ideal thin lens on the bench and return its snapshot.

        A paraxial lens focuses perfectly (no aberrations) and has zero thickness. It is
        useful for sketching a design before choosing parts.

        Parameters
        ----------
        focal_length_mm : float
            Non-zero; negative for a diverging lens.
        front_z_mm : float, optional
            As for ``add_lens``.
        diameter_mm : float, optional
            Its clear diameter; 50.8 mm (2 inches) if left out.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> bench.add_paraxial_lens(150.0).part_number
        'Paraxial f=+150 mm'
        """
        arguments = {"focal_length_mm": float(focal_length_mm)}
        if front_z_mm is not None:
            arguments["front_z_mm"] = float(front_z_mm)
        if diameter_mm is not None:
            arguments["diameter_mm"] = float(diameter_mm)
        result = self._call("add_paraxial_lens", **arguments)
        return self.elements[result["new_element_index"]]

    def move_element(self, element: int | str, front_z_mm: float) -> ElementInfo:
        """Move a lens towards ``front_z_mm``, as dragging it in the window would.

        Lenses joined by locked gaps (such as a Plossl pair) move together. The lens stops
        when it meets a neighbour or the image plane, so check the returned ``front_z_mm``
        to see where it went. If the request takes the lens past the middle of a neighbour,
        the two swap places, and the returned snapshot has the lens's new index. A move that
        would leave a black box (a Whitebox part) beside an immersion medium is not made at all.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_lens("LA1509-A")
        >>> bench.move_element(0, front_z_mm=150).front_z_mm
        150.0
        """
        result = self._call(
            "move_element", element=plain_reference(element), front_z_mm=float(front_z_mm)
        )
        return self.elements[result["moved_element_index"]]

    def flip_lens(self, element: int | str) -> ElementInfo:
        """Turn a lens round and return its snapshot.

        Paraxial lenses (the same both ways) and lenses in an assembly are left as they are
        (see ``flip_assembly``). A black box turned round faces the light with its output side
        (a Cousa objective collecting from a sample): rays are traced backwards through the
        fitted surrogate. A datasheet objective turned round sends light to a sample behind it, and
        turned again collects it from one in front. Raises ValueError if the turned lens would overlap a neighbour.

        Example
        -------
        >>> Bench().flip_lens(0).flipped
        True
        """
        self._call("flip_lens", element=plain_reference(element))
        return self.element(element)

    def delete_element(self, element: int | str) -> None:
        """Take a lens, aperture or fold mirror off the bench. A lens's assembly, if any, is
        dissolved; removing an aperture or mirror leaves the lenses around it locked and assembled as they were.
        Any element of a cage cube removes the whole cube.
        Raises ValueError if that would leave a black box beside an immersion medium.

        Example
        -------
        >>> bench = Bench()
        >>> bench.delete_element(0)
        >>> bench.elements
        []
        """
        self._call("delete_element", element=plain_reference(element))

    def replace_lens(
        self,
        element: int | str,
        part_number: str | None = None,
        paraxial_focal_length_mm: float | None = None,
        plossl_pair: str | None = None,
        vendor: str | None = None,
    ) -> ElementInfo:
        """Swap a lens for a catalogue lens or a paraxial one, in place; return its snapshot.

        The new lens goes where the old lens's rear principal plane was, so a collimated
        beam focuses in about the same place; a locked gap in front keeps the front vertex,
        and one behind keeps the back vertex. It takes over the old lens's assembly and,
        catalogue lens for catalogue lens, whether it is flipped.

        Parameters
        ----------
        element : int or str
            The lens to replace, by index or id; the new lens takes over its id.
        part_number : str, optional
            The catalogue lens to put in its place.
        paraxial_focal_length_mm : float, optional
            Or the focal length of an ideal thin lens to put in its place.
        plossl_pair : str, optional
            Needed for a lens of a Plossl pair: "replace_both" replaces both lenses with
            ``part_number`` (it stays a Plossl pair), "split" splits the pair first.
        vendor : str, optional
            Who makes ``part_number``; needed only if two vendors use the number.

        Raises
        ------
        ValueError
            If not exactly one of ``part_number`` and ``paraxial_focal_length_mm`` is given,
            the lens is in a Plossl pair and ``plossl_pair`` is not given, or the new lens
            would overlap a neighbour.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_paraxial_lens(200.0)
        >>> bench.replace_lens(0, "AC254-200-A").part_number
        'AC254-200-A'
        """
        arguments: dict[str, object] = {
            "element": plain_reference(element),
            "plossl_pair": plossl_pair,
        }
        if part_number is not None:
            arguments["part_number"] = part_number
            arguments["vendor"] = vendor
        if paraxial_focal_length_mm is not None:
            arguments["paraxial_focal_length_mm"] = float(paraxial_focal_length_mm)
        self._call("replace_lens", **arguments)
        return self.element(element)

    # ------------------------------------------------------------------ the image plane

    def set_image_z(self, image_z_mm: float) -> None:
        """Put the image plane at ``image_z_mm``, which must be behind the last lens.

        Refused if the gap to the image plane is locked (see ``lock_gap``).

        Example
        -------
        >>> bench = Bench()
        >>> bench.set_image_z(320.0)
        >>> bench.image_z_mm
        320.0
        """
        self._call("set_image_z", image_z_mm=float(image_z_mm))

    def autofocus(self, criterion: str = "spot") -> float:
        """Move the image plane to focus the selected field.

        It goes where the rays come together (see ``criterion``). A collimated output
        has no focus. Then, with beams at one angle, it goes just behind the last element,
        and the source plane to the first lens if its gap is unlocked and every beam is
        collimated along the axis. With beams at two or more angles it goes to the image of
        the source plane, where they cross (in a 4f system, the tube lens's back focal
        plane).

        Parameters
        ----------
        criterion : str
            What is best at a focus: ``"spot"``, the smallest RMS spot, or ``"wavefront"``,
            the smallest RMS wavefront error. They differ where there is spherical
            aberration; "wavefront" then often gives more contrast.

        Returns
        -------
        float
            The new image plane z, in mm.

        Raises
        ------
        ValueError
            If there is no such criterion, the gap to the image plane is locked (see ``lock_gap``), or there is
            nowhere to focus: the light diverges, or the beams of a collimated output cross
            nowhere behind the lenses. Nothing is moved then.

        Example
        -------
        >>> bench = Bench()
        >>> round(bench.autofocus())  # near the back focal plane of the ACT508-200-A
        278
        """
        self._call("autofocus", criterion=criterion)
        return self.image_z_mm

    # ------------------------------------------------------------------ report

    def write_report(self, file_path: str | Path, open_in_browser: bool = False) -> Path:
        """Write the HTML report (every plot, with explanations) and return where it went.

        Example
        -------
        >>> Bench().write_report("design.html", open_in_browser=True)  # doctest: +SKIP
        """
        model = OpticalModel(catalog=self._catalog, empty=True)
        model.state = self._state()
        report_path = Path(file_path).expanduser().resolve()
        designs = self.designs
        title = report_title(
            "" if self.project_path is None else self.project_path.stem,
            next((design.name for design in designs if design.is_current), None),
            len(designs),
        )
        report_path.write_text(build_report_html(model, title), encoding="utf-8")
        if open_in_browser:
            webbrowser.open(report_path.as_uri())
        return report_path

    # ------------------------------------------------------------------ internals

    def _call(self, tool_name: str, **arguments) -> dict:
        """Run one ``DesignTools`` call here (headless) or in the window (connected).

        Every call ``Bench`` makes returns a dictionary (only ``get_plot`` does not, and
        ``Bench`` draws its plots itself).
        """
        if self._tools is not None:
            return getattr(self._tools, tool_name)(**arguments)
        assert self._link is not None  # one or the other is always set
        try:
            return cast(dict, self._link.call(tool_name, arguments))
        except LinkUnavailable as error:
            raise ConnectionError(
                "No RayCrafter window is answering. Start RayCrafter (without "
                f"--no-agent-link), then call Bench.connect() again. ({error})"
            ) from error

    def _state(self, field_index: int | None = None) -> OpticalState:
        """The current design, with ``field_index`` selected if given.

        Headless, this is the model's own state, so callers must not change it. Connected,
        it is a fresh copy of the window's design. With ``field_index`` it is a shallow copy
        (the lenses and fields are shared) that differs only in the selected field.
        """
        if self._tools is not None:
            state = self._tools.model.state
        else:
            state = state_from_dict(self._call("get_state"))
        if field_index is None:
            return state
        if not 0 <= field_index < len(state.fields):
            raise ValueError(
                f"There is no field {field_index}; there are {len(state.fields)} field(s)"
            )
        return replace(state, selected_field_index=int(field_index))

    def _evaluated(self, field_index: int | None = None) -> OpticalState:
        """``_state``, cut off at the evaluation plane while it is separate: what the analyses
        that follow it are given (``raycrafter.core.evaluation_plane.evaluated_state``)."""
        return evaluated_state(self._state(field_index))

    def _element_info(self, state: OpticalState, index: int) -> ElementInfo:
        """The snapshot of element ``index`` in ``state``."""
        element = state.elements[index]
        gap = gaps.air_gaps(state)[index]
        common: dict[str, Any] = dict(
            index=index,
            id=element.element_id,
            front_z_mm=float(element.z),
            back_z_mm=float(element.back_z),
            thickness_mm=float(element.thickness),
            assembly=element.assembly_id,
            assembly_name=None
            if element.assembly_id is None
            else state.assembly_names[element.assembly_id],
            gap_after_mm=float(gap.width_mm),
            gap_after_locked=gap.locked,
            surface_range=state.surface_range(index) if element.surface_count else None,
            is_stop=element.is_stop,
            is_back_aperture=element.is_back_aperture,
            label=element.label,
            medium_after=element.medium_after,
            medium_after_label=material_label(element.medium_after),
            return_of=return_pass.return_of(state, index),
        )
        # Of a rectangular aperture, lens or window; None for any other element.
        half_sides_mm = clear_rectangle_half_sides_mm(element)
        outline: dict[str, Any] = {}
        if half_sides_mm is not None:
            width_mm, height_mm = (2.0 * float(half) for half in half_sides_mm)
            outline = {"shape": "rectangle", "width_mm": width_mm, "height_mm": height_mm}
        if isinstance(element, PlacedAperture):
            diameter_mm = element.diameter_mm
            return ElementInfo(
                kind="aperture",
                part_number=None,
                clear_diameter_mm=None if diameter_mm is None else float(diameter_mm),
                focal_length_mm=None,
                flipped=False,
                is_paraxial=False,
                vendor=None,
                mount_type=None,
                **outline,
                **common,
            )
        if isinstance(element, PlacedCubeSection):
            return ElementInfo(
                kind="cube_section",
                part_number=element.part_number,
                clear_diameter_mm=float(cage_cubes.section_clear_diameter_mm(element)),
                focal_length_mm=None,
                flipped=False,
                is_paraxial=False,
                vendor=None,
                mount_type=None,
                **common,
            )
        if isinstance(element, PlacedObstruction):
            return ElementInfo(
                kind="obstruction",
                part_number=None,
                clear_diameter_mm=None,
                focal_length_mm=None,
                flipped=False,
                is_paraxial=False,
                vendor=None,
                mount_type=None,
                shape=str(element.shape),
                diameter_mm=float(element.diameter_mm),
                width_mm=float(element.width_mm),
                height_mm=float(element.height_mm),
                centre_x_mm=float(element.centre_x_mm),
                centre_y_mm=float(element.centre_y_mm),
                vane_count=int(element.vane_count),
                vane_width_mm=float(element.vane_width_mm),
                vane_angle_deg=float(element.vane_angle_deg),
                **common,
            )
        if isinstance(element, PlacedMirror):
            return ElementInfo(
                kind="curved_mirror" if element.is_curved else "fold_mirror",
                part_number=None if element.oap_part is None else element.oap_part.part_number,
                clear_diameter_mm=None,
                focal_length_mm=element.focal_length_mm if element.is_curved else None,
                flipped=False,
                is_paraxial=False,
                vendor=None if element.oap_part is None else element.oap_part.vendor,
                mount_type=None,
                incidence_deg=float(element.incidence_deg),
                tilt_deg=float(element.tilt_deg),
                turn_deg=float(element.turn_deg),
                shape=str(element.shape),
                diameter_mm=float(element.diameter_mm),
                width_mm=float(element.width_mm),
                length_mm=float(element.length_mm),
                radius_mm=element.radius_mm,
                conic=float(element.conic),
                off_axis_deg=float(element.off_axis_deg),
                collimates=element.collimates,
                scan=None if element.scan is None else asdict(element.scan),
                **common,
            )
        if element.is_paraxial:
            focal_length = element.paraxial_focal_length_mm
        else:
            entry = self._catalog.get(element.part_number, element.vendor)
            # None for a lens imported with its own prescription
            focal_length = None if entry is None else entry.focal_length
        return ElementInfo(
            kind="lens",
            part_number=element.part_number,
            clear_diameter_mm=float(2.0 * element.semi_aperture),
            outside_diameter_mm=float(2.0 * element.outside_semi_diameter_mm),
            focal_length_mm=None if focal_length is None else float(focal_length),
            flipped=element.flipped,
            is_paraxial=element.is_paraxial,
            vendor=element.vendor,
            mount_type=element.mount_type,
            is_window=element.window is not None,
            beam_splitter_cube=cube_properties(element),
            polarisation_plate=plate_properties(element),
            correction_collar=collar_properties(element),
            window_material=None if element.window is None else element.window.material,
            window_coating=None if element.window is None else element.window.coating,
            is_black_box=element.is_black_box,
            reversed=element.is_black_box and element.flipped,
            facing=black_box_facing(element),
            input_stop_diameter_mm=input_stop_diameter_mm(element),
            aberrations=None if element.aberrations is None else asdict(element.aberrations),
            is_objective=element.objective is not None,
            objective=None if element.objective is None else element.objective.to_dict(),
            sine_condition=element.sine_condition,
            provenance=element.provenance or None,
            discontinued=vendors.is_discontinued(element.part_number, element.vendor),
            tilt_x_deg=float(element.tilt_x_deg),
            tilt_y_deg=float(element.tilt_y_deg),
            coating=lens_coating.coating_text(element, self._catalog),
            can_set_coating=lens_coating.coating_problem(element, self._catalog) is None,
            **outline,
            **common,
        )

    @staticmethod
    def _field_info(state: OpticalState, index: int) -> FieldInfo:
        """The snapshot of field ``index`` in ``state``."""
        light = state.fields[index]
        beam = light if isinstance(light, BeamField) else None
        point = light if isinstance(light, ObjectPoint) else None

        def plain(value) -> float | None:  # None stays None
            return None if value is None else float(value)

        return FieldInfo(
            index=index,
            kind="beam" if beam is not None else "object_point",
            diameter_mm=plain(beam and beam.diameter_mm),
            angle_deg=plain(beam and beam.angle_deg),
            angle_x_deg=plain(beam and beam.angle_x_deg),
            vergence_dioptres=plain(beam and beam.vergence_dioptres),
            offset_mm=plain(beam and beam.offset_mm),
            offset_x_mm=plain(beam and beam.offset_x_mm),
            round_across_beam=None if beam is None else bool(beam.round_across_beam),
            height_x_mm=plain(point and point.height_x_mm),
            height_y_mm=plain(point and point.height_y_mm),
            numerical_aperture=plain(point and point.numerical_aperture),
            wavelength_nm=float(light.wavelength_nm),
            colour=field_colours(state)[index],
            colour_follows_wavelength=state.colour_rule == ColourRule.WAVELENGTH
            or (state.colour_rule == ColourRule.CUSTOM and light.colour is None),
            selected=index == state.selected_field_index,
            scan_angles_deg=tuple(light.scan_angles_deg),
        )
