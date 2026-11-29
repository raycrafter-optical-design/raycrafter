"""Scripting RayCrafter from Python: ``Bench``, a lens bench you drive with method calls.

A ``Bench`` can do everything the GUI (except undo) and the AI agent tools can: search the lens
catalogue, place, move, flip and delete lenses, set and lock the gaps between them, group
lenses into assemblies (such as Plossl pairs) and save them as user parts, edit the fields
(beams), move the image plane, autofocus, run the analyses, draw the plots, write the HTML
report, save and open project files, and import and export Zemax .zmx files. It does not
import Qt.

There are two kinds of bench:

- ``Bench()`` is *headless*: the design lives in your Python process and nothing is shown.
- ``Bench.connect()`` drives the RayCrafter window that is open on this computer. Every edit
  happens in the window, which redraws as it would for a drag, so you can watch a script
  work, and the script sees changes made by hand in the window. This uses the same local link
  as the AI agent server (``raycrafter.mcp_server.link``).

Both kinds behave the same. Edits go through the same code as the agent tools
(``raycrafter.mcp_server.tools.DesignTools``), so the rules are those of the GUI: lenses never
overlap, a dragged lens swaps places with a neighbour it is pushed past the middle of, and so
on. A request that makes no sense (an unknown part number, an index with no lens) raises
``ValueError`` with an explanation. Analyses always run in your process, on a copy of the
design, and return full-resolution NumPy results.

Conventions
-----------
- Distances are in mm, measured along the optical axis (z) from the start of the axis, where
  the beams start. Light travels towards larger z.
- Angles are in degrees, vergence in dioptres (1/m, positive converging), wavelengths in nm.
- Lenses are numbered from 0 in order along the axis; fields from 0 in the order they were
  added. A lens's index changes if it is moved past a neighbour or a lens is added in front
  of it, so read ``bench.elements`` again after an edit rather than keeping indices.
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
ElementInfo(index=1, kind='lens', part_number='AC254-050-A', front_z_mm=150.0, back_z_mm=161.5, ...)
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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from matplotlib.figure import Figure

from raycrafter.aperture_methods import ApertureMethods
from raycrafter.assembly_methods import AssemblyMethods
from raycrafter.collimation_methods import CollimationMethods
from raycrafter.core import analysis, gaps
from raycrafter.core.distortion import GRID_POINTS, DistortionResult, compute_distortion
from raycrafter.core.field_colours import field_colours
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import (
    BeamField,
    ColourRule,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    state_from_dict,
)
from raycrafter.design_files import DesignFileMethods
from raycrafter.detector_methods import DetectorMethods
from raycrafter.field_methods import FieldMethods
from raycrafter.gap_methods import GapMethods
from raycrafter.lenscatalog import thorlabs
from raycrafter.lenscatalog.catalog import CatalogEntry
from raycrafter.lenscatalog.selection import search_catalog
from raycrafter.mcp_server.link import LinkClient, LinkUnavailable
from raycrafter.mcp_server.tools import DesignTools
from raycrafter.plane_methods import PlaneMethods
from raycrafter.report import build_report_html, figures
from raycrafter.stop_methods import StopMethods
from raycrafter.sweep_methods import SweepMethods

PLOT_KINDS = figures.PLOT_KINDS


# ----------------------------------------------------------------------------- snapshots


@dataclass(frozen=True)
class ElementInfo:
    """A snapshot of one element on the bench, as returned by ``Bench.elements``.

    An element is a lens (``kind`` "lens") or a variable aperture, an iris (``kind``
    "aperture"). The properties only a lens has are None (or False) for an aperture.

    Attributes
    ----------
    index : int
        Position in the row of elements, from 0 at the left (smallest z).
    kind : str
        "lens" or "aperture".
    part_number : str or None
        Catalogue part number, e.g. ``"AC254-100-A"``. A paraxial lens is called e.g.
        ``"Paraxial f=+100 mm"``; a lens loaded from a ZMX file that matched no catalogue
        part is called e.g. ``"Imported lens 1"``. None for an aperture.
    front_z_mm, back_z_mm : float
        z of the front and back vertices (the same for an aperture).
    thickness_mm : float
        Front-to-back vertex thickness (0 for a paraxial lens or an aperture).
    clear_diameter_mm : float or None
        The diameter that lets light through; rays outside it are blocked. For an aperture
        it is the diameter it is set to (see ``Bench.set_aperture``), None while it is open.
    focal_length_mm : float or None
        Effective focal length (negative for a diverging lens), from the catalogue or the
        paraxial lens; None for an imported lens that is not in the catalogue.
    flipped : bool
        True if the lens is turned round relative to the catalogue.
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
        Numbers of the element's first and last surface, counted as in the exported ZMX file
        (the object is surface 0); None for an open aperture, which has none.
    is_stop : bool
        True if the element is the aperture stop (see ``Bench.set_stop``).
    is_back_aperture : bool
        True if the beams are looked at on this element (see ``set_back_aperture``).
    """

    index: int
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
        Angle of the beam's central ray to the axis (positive rises).
    vergence_dioptres : float or None
        Positive is converging, negative diverging, 0 collimated.
    offset_mm : float or None
        Height of the beam centre above the axis.
    height_x_mm, height_y_mm : float or None
        Where an object point is on the source plane.
    numerical_aperture : float or None
        An object point's object-space NA: the sine of the half-angle of its cone of rays.
    wavelength_nm : float
        The wavelength it is traced at.
    colour : str
        The hex colour it is drawn in, e.g. ``"#3b7dd8"``.
    colour_follows_wavelength : bool
        True if ``colour`` follows the wavelength, rather than being chosen for the field or
        set by another colour rule (see ``Bench.colour_rule``).
    selected : bool
        True for the field that autofocus and the single-field analyses use.
    """

    index: int
    kind: str
    diameter_mm: float | None
    angle_deg: float | None
    vergence_dioptres: float | None
    offset_mm: float | None
    height_x_mm: float | None
    height_y_mm: float | None
    numerical_aperture: float | None
    wavelength_nm: float
    colour: str
    colour_follows_wavelength: bool
    selected: bool


@dataclass(frozen=True)
class DesignSummary:
    """First-order properties and spot sizes of the design, as returned by ``Bench.summary``.

    A value is NaN when it cannot be computed because no light gets through, and the
    first-order values are None when there are no lenses.

    Attributes
    ----------
    effective_focal_length_mm, back_focal_length_mm : float or None
        Of the whole lens train; the back focal length is measured from the last vertex.
    magnification : float or None
        Paraxial magnification from the object plane to the image plane, for a finite
        object; None for beams (an object at infinity).
    f_number : float or None
        From the part of the beam that gets through every lens, for the selected field;
        None for a finite object.
    transmitted_beam_diameter_mm : float or None
        How much of the selected field's beam gets through every lens.
    beam_is_clipped : bool or None
        True if a lens rim cuts the selected field's beam.
    image_z_mm : float
        Where the image plane is.
    rms_spot_radius_um : list of float
        RMS spot radius at the image plane, one per field.
    airy_radius_um : list of float or None
        Airy disc radius, one per field; None for a field that is not focused (parallel
        light reaching the image plane).
    chief_ray_image_mm : list of tuple of float
        Where each field's chief ray meets the image plane, (x, y): the real image height.
        NaN if the chief ray is blocked.
    """

    effective_focal_length_mm: float | None
    back_focal_length_mm: float | None
    magnification: float | None
    f_number: float | None
    transmitted_beam_diameter_mm: float | None
    beam_is_clipped: bool | None
    image_z_mm: float
    rms_spot_radius_um: list[float]
    airy_radius_um: list[float | None]
    chief_ray_image_mm: list[tuple[float, float]]


# ----------------------------------------------------------------------------- the bench


class Bench(
    DesignFileMethods,
    ApertureMethods,
    AssemblyMethods,
    CollimationMethods,
    DetectorMethods,
    GapMethods,
    FieldMethods,
    PlaneMethods,
    StopMethods,
    SweepMethods,
):
    """A lens bench: a row of lenses on an optical axis, beams of light and an image plane.

    ``Bench()`` makes a headless bench in this process. To drive the open RayCrafter window
    instead, use ``Bench.connect()``; to start from a file, ``Bench.from_project(path)`` or
    ``Bench.from_zmx(path)``. Saving, opening, importing and exporting are described in
    ``raycrafter.design_files``; assemblies (such as Plossl pairs) and user parts in
    ``raycrafter.assembly_methods``; the gaps, and the source plane where the beams are
    defined, in ``raycrafter.gap_methods``; editing the fields in ``raycrafter.field_methods``;
    footprints, the back aperture and spot size across the field in ``raycrafter.sweep_methods``.

    Parameters
    ----------
    empty : bool
        If False (the default) the bench starts as a new RayCrafter window does: one
        ACT508-200-A achromat at z = 100 mm and one 10 mm collimated field at 555 nm. If
        True it starts with no lenses.

    Example
    -------
    >>> bench = Bench()
    >>> [lens.part_number for lens in bench.elements]
    ['ACT508-200-A']
    >>> Bench(empty=True).elements
    []
    """

    def __init__(self, empty: bool = False) -> None:
        model = OpticalModel(add_default_lens=not empty)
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
        bench._catalog = thorlabs.load_lenses()  # the same packaged catalogue the window has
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
    def from_zmx(cls, file_path: str | Path) -> Bench:
        """A headless bench holding the design in a Zemax .zmx file.

        Lenses that match a catalogue part become that part; others keep their prescription
        as "Imported lens N". See ``load_zmx`` for the notes on anything simplified.

        Example
        -------
        >>> bench = Bench.from_zmx("my_design.zmx")  # doctest: +SKIP
        """
        bench = cls(empty=True)
        bench.load_zmx(file_path)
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
        aperture_count = len(state.elements) - lens_count
        apertures = ""
        if aperture_count:
            apertures = f"{aperture_count} aperture{'s' if aperture_count != 1 else ''}, "
        return (
            f"<Bench ({kind}): {lens_count} lens{'es' if lens_count != 1 else ''}, {apertures}"
            f"{field_count} field{'s' if field_count != 1 else ''}, "
            f"image at {state.image_z:.1f} mm>"
        )

    # ------------------------------------------------------------------ the catalogue

    @property
    def catalog(self) -> dict[str, CatalogEntry]:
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

        Parameters
        ----------
        query : str
            Text that must appear in the part number, product family or coating (case does
            not matter), e.g. ``"AC254"``, ``"plano-convex"`` or ``"B:"`` for B coating.
        min_focal_length_mm, max_focal_length_mm : float, optional
            Limits on the signed focal length: diverging lenses have negative ones.
        min_diameter_mm : float, optional
            Smallest acceptable clear diameter.
        category : str, optional
            One of ``"Spherical lenses"``, ``"Achromats"``, ``"Air-spaced doublets"``,
            ``"Achromatic triplets"``, ``"Matched achromatic pairs"``.

        Returns
        -------
        list of CatalogEntry
            Each has ``part_number``, ``focal_length``, ``clear_diameter_mm``, ``category``,
            ``family`` and ``coating``.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> found = bench.search_lenses("AC254", min_focal_length_mm=49, max_focal_length_mm=51)
        >>> sorted(entry.part_number for entry in found)
        ['AC254-050-A', 'AC254-050-AB', 'AC254-050-B', 'AC254-050-C']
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
        >>> lens.part_number, lens.front_z_mm
        ('ACT508-200-A', 100.0)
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
        (10.0, 555.0, True)
        """
        state = self._state()
        return [self._field_info(state, index) for index in range(len(state.fields))]

    @property
    def image_z_mm(self) -> float:
        """z of the image plane. Change it with ``set_image_z`` or ``autofocus``."""
        return float(self._state().image_z)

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

    def add_lens(self, part_number: str, front_z_mm: float | None = None) -> ElementInfo:
        """Put a catalogue lens on the bench and return its snapshot.

        Parameters
        ----------
        part_number : str
            A key of ``catalog``, e.g. ``"AC254-100-A"`` (see ``search_lenses``).
        front_z_mm : float, optional
            Where its front vertex should go. Lenses never overlap, so it goes to the
            nearest place with room, which may be in another gap. Left out, the lens goes
            10 mm after the last lens (or at z = 100 mm on an empty bench).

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
            result = self._call("add_lens", part_number=part_number)
        else:
            result = self._call(
                "insert_lens", part_number=part_number, front_z_mm=float(front_z_mm)
            )
        return self.elements[result["new_element_index"]]

    def add_paraxial_lens(
        self, focal_length_mm: float, front_z_mm: float | None = None
    ) -> ElementInfo:
        """Put an ideal thin lens on the bench and return its snapshot.

        A paraxial lens focuses perfectly (no aberrations), has zero thickness and a 50.8 mm
        (2 inch) clear diameter. It is useful for sketching a design before choosing parts.

        Parameters
        ----------
        focal_length_mm : float
            Non-zero; negative for a diverging lens.
        front_z_mm : float, optional
            As for ``add_lens``.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> bench.add_paraxial_lens(150.0).part_number
        'Paraxial f=+150 mm'
        """
        arguments = {"focal_length_mm": float(focal_length_mm)}
        if front_z_mm is not None:
            arguments["front_z_mm"] = float(front_z_mm)
        result = self._call("add_paraxial_lens", **arguments)
        return self.elements[result["new_element_index"]]

    def move_element(self, element_index: int, front_z_mm: float) -> ElementInfo:
        """Move a lens towards ``front_z_mm``, as dragging it in the window would.

        Lenses joined by locked gaps (such as a Plossl pair) move together. The lens stops
        when it meets a neighbour or the image plane, so check the returned ``front_z_mm``
        to see where it went. If the request takes the lens past the middle of a neighbour,
        the two swap places, and the returned snapshot has the lens's new index.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_lens("LA1509-A")
        >>> bench.move_element(0, front_z_mm=150).front_z_mm
        150.0
        """
        result = self._call(
            "move_element", element_index=int(element_index), front_z_mm=float(front_z_mm)
        )
        return self.elements[result["moved_element_index"]]

    def flip_lens(self, element_index: int) -> ElementInfo:
        """Turn a lens round and return its snapshot.

        Paraxial lenses (the same both ways) and lenses in an assembly are left as they are
        (see ``flip_assembly``).

        Example
        -------
        >>> Bench().flip_lens(0).flipped
        True
        """
        self._call("flip_lens", element_index=int(element_index))
        return self.elements[int(element_index)]

    def delete_element(self, element_index: int) -> None:
        """Take a lens or aperture off the bench. A lens's assembly, if any, is dissolved;
        removing an aperture leaves the lenses around it locked and assembled as they were.

        Example
        -------
        >>> bench = Bench()
        >>> bench.delete_element(0)
        >>> bench.elements
        []
        """
        self._call("delete_element", element_index=int(element_index))

    def replace_lens(
        self,
        element_index: int,
        part_number: str | None = None,
        paraxial_focal_length_mm: float | None = None,
        plossl_pair: str | None = None,
    ) -> ElementInfo:
        """Swap a lens for a catalogue lens or a paraxial one, in place; return its snapshot.

        The new lens goes where the old lens's rear principal plane was, so a collimated
        beam focuses in about the same place; a locked gap in front keeps the front vertex,
        and one behind keeps the back vertex. It takes over the old lens's assembly and,
        catalogue lens for catalogue lens, whether it is flipped.

        Parameters
        ----------
        element_index : int
            The lens to replace.
        part_number : str, optional
            The catalogue lens to put in its place.
        paraxial_focal_length_mm : float, optional
            Or the focal length of an ideal thin lens to put in its place.
        plossl_pair : str, optional
            Needed for a lens of a Plossl pair: "replace_both" replaces both lenses with
            ``part_number`` (it stays a Plossl pair), "split" splits the pair first.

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
            "element_index": int(element_index),
            "plossl_pair": plossl_pair,
        }
        if part_number is not None:
            arguments["part_number"] = part_number
        if paraxial_focal_length_mm is not None:
            arguments["paraxial_focal_length_mm"] = float(paraxial_focal_length_mm)
        self._call("replace_lens", **arguments)
        return self.elements[int(element_index)]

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

    def autofocus(self) -> float:
        """Move the image plane to the smallest RMS spot of the selected field.

        Refused if the gap to the image plane is locked (see ``lock_gap``).

        Returns
        -------
        float
            The new image plane z, in mm.

        Example
        -------
        >>> bench = Bench()
        >>> round(bench.autofocus())  # near the back focal plane of the ACT508-200-A
        307
        """
        self._call("autofocus")
        return self.image_z_mm

    # ------------------------------------------------------------------ analyses

    def summary(self) -> DesignSummary:
        """First-order properties (focal lengths, f-number) and every field's spot size.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.autofocus()
        >>> summary = bench.summary()
        >>> round(summary.effective_focal_length_mm), round(summary.f_number)
        (200, 20)
        """
        state = self._state()
        fast_trace = analysis.trace_fast(state)
        f_number = analysis.compute_f_number(state)
        first_order = fast_trace.summary
        airy_radii_mm = [analysis.airy_radius(spot) for spot in fast_trace.spots]

        def plain(value) -> float | None:  # NumPy scalars print badly; None stays None
            return None if value is None else float(value)

        return DesignSummary(
            effective_focal_length_mm=plain(first_order and first_order.effective_focal_length),
            back_focal_length_mm=plain(first_order and first_order.back_focal_length),
            magnification=plain(first_order and first_order.magnification),
            f_number=plain(f_number and f_number.f_number),
            transmitted_beam_diameter_mm=plain(f_number and f_number.transmitted_beam_diameter),
            beam_is_clipped=None if f_number is None else bool(f_number.beam_is_clipped),
            image_z_mm=float(state.image_z),
            rms_spot_radius_um=[float(spot.rms_radius) * 1000.0 for spot in fast_trace.spots],
            airy_radius_um=[plain(radius and radius * 1000.0) for radius in airy_radii_mm],
            chief_ray_image_mm=[(float(x), float(y)) for x, y in fast_trace.chief_ray_image_points],
        )

    def spots(self) -> list[analysis.SpotResult]:
        """The spot diagram of every field at the image plane, one ``SpotResult`` each.

        Positions are in mm: ``x`` and ``y`` relative to the spot's centroid, ``position_x``
        and ``position_y`` absolute. ``rms_radius`` is in mm. Blocked rays are left out.

        Example
        -------
        >>> spot = Bench().spots()[0]
        >>> spot.x.shape == spot.y.shape
        True
        """
        return analysis.trace_fast(self._state()).spots

    def through_focus(self, field_index: int | None = None) -> analysis.ThroughFocusResult:
        """RMS spot radius against image plane position for one field (default: selected).

        ``offsets`` (mm from the current image plane, positive further from the lenses),
        ``rms_current`` (mm), ``best_offset`` (mm) and ``airy_radius`` (mm or None).

        Example
        -------
        >>> result = Bench().through_focus()
        >>> result.offsets.shape == result.rms_current.shape
        True
        """
        state = self._state(field_index)
        return analysis.compute_through_focus(state, analysis.trace_fast(state))

    def mtf(self, field_index: int | None = None) -> analysis.MtfResult:
        """MTF of one field (default: selected) at the image plane.

        ``frequency`` (cycles/mm), ``tangential``, ``sagittal`` and ``diffraction_limit``;
        the arrays are empty if the beam is blocked.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.autofocus()
        >>> mtf = bench.mtf()
        >>> float(mtf.tangential[0])  # 1 at zero frequency
        1.0
        """
        return analysis.compute_mtf(self._state(field_index))

    def ray_fan(self, field_index: int | None = None) -> analysis.RayFanResult:
        """Transverse ray aberration of one field (default: selected).

        ``pupil`` (-1 to 1), ``tangential_error`` and ``sagittal_error`` (mm from the chief
        ray; NaN where a ray is blocked).
        """
        return analysis.compute_ray_fan(self._state(field_index))

    def field_curvature(self, field_index: int | None = None) -> analysis.FieldCurvatureResult:
        """Best focus of tangential and sagittal fans as one field's beam is swung to 10 deg.

        ``angles`` (degrees), ``tangential_shift`` and ``sagittal_shift`` (mm from the image
        plane, positive behind it; NaN where too few rays get through).
        """
        return analysis.compute_field_curvature(self._state(field_index))

    def distortion(
        self,
        field_index: int | None = None,
        reference: str = "chief_ray",
        grid_points: int = GRID_POINTS,
    ) -> DistortionResult:
        """Grid distortion of a finite object, at one field's wavelength (default: selected).

        A square grid of object points, its corners as far from the axis as the farthest
        object point, is compared with a scaled copy of itself on the image plane (see
        ``raycrafter.core.distortion``). The result has the ``magnification``, the grid
        (``object_x``, ``image_x``, ``ideal_x`` and the same for y, in mm),
        ``grid_distortion_percent``, ``max_distortion_percent``, and
        ``height_distortion_percent`` against object ``heights``. With beams, or no object
        point off the axis, the arrays are empty and ``unavailable_reason`` says why.

        Parameters
        ----------
        field_index : int, optional
            Whose wavelength (and NA, for centroids) to use.
        reference : str
            ``"chief_ray"`` or ``"centroid"``: how each image point is located.
        grid_points : int
            Object points along each side of the grid.

        Raises
        ------
        ValueError
            If ``reference`` or ``grid_points`` is not allowed.

        Example
        -------
        >>> bench = Bench()
        >>> bench.distortion().unavailable_reason  # a beam has no object grid
        'Needs a finite object (object points)'
        """
        return compute_distortion(self._state(field_index), reference, grid_points)

    def plot(self, kind: str, field_index: int | None = None) -> Figure:
        """Draw one analysis as a matplotlib ``Figure``, as the GUI and the report show it.

        Parameters
        ----------
        kind : str
            One of ``"ray_diagram"``, ``"spot_diagram"``, ``"detector"``, ``"through_focus"``,
            ``"mtf"``, ``"ray_fan"``, ``"field_curvature"``, ``"grid_distortion"``,
            ``"distortion"``, ``"footprint"``, ``"rms_vs_field"``, ``"back_aperture"``,
            ``"pupil_walk"`` (``PLOT_KINDS``).
        field_index : int, optional
            The field for the single-field plots; the selected one if left out.

        Example
        -------
        >>> figure = Bench().plot("mtf")
        >>> figure.savefig("mtf.png", dpi=150)  # doctest: +SKIP
        """
        return figures.draw_named_plot(self._state(field_index), kind)

    def write_report(self, file_path: str | Path, open_in_browser: bool = False) -> Path:
        """Write the HTML report (every plot, with explanations) and return where it went.

        Example
        -------
        >>> Bench().write_report("design.html", open_in_browser=True)  # doctest: +SKIP
        """
        model = OpticalModel(catalog=self._catalog, add_default_lens=False)
        model.state = self._state()
        report_path = Path(file_path).expanduser().resolve()
        report_path.write_text(build_report_html(model), encoding="utf-8")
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

    def _element_info(self, state: OpticalState, index: int) -> ElementInfo:
        """The snapshot of element ``index`` in ``state``."""
        element = state.elements[index]
        gap = gaps.air_gaps(state)[index]
        common: dict[str, Any] = dict(
            index=index,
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
        )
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
                **common,
            )
        if element.is_paraxial:
            focal_length = element.paraxial_focal_length_mm
        elif element.part_number in self._catalog:
            focal_length = self._catalog[element.part_number].focal_length
        else:
            focal_length = None  # imported with its own prescription
        return ElementInfo(
            kind="lens",
            part_number=element.part_number,
            clear_diameter_mm=float(2.0 * element.semi_aperture),
            focal_length_mm=None if focal_length is None else float(focal_length),
            flipped=element.flipped,
            is_paraxial=element.is_paraxial,
            vendor=element.vendor,
            mount_type=element.mount_type,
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
            vergence_dioptres=plain(beam and beam.vergence_dioptres),
            offset_mm=plain(beam and beam.offset_mm),
            height_x_mm=plain(point and point.height_x_mm),
            height_y_mm=plain(point and point.height_y_mm),
            numerical_aperture=plain(point and point.numerical_aperture),
            wavelength_nm=float(light.wavelength_nm),
            colour=field_colours(state)[index],
            colour_follows_wavelength=state.colour_rule == ColourRule.WAVELENGTH
            or (state.colour_rule == ColourRule.CUSTOM and light.colour is None),
            selected=index == state.selected_field_index,
        )
