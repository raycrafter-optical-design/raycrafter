"""The ``Bench`` methods of the light collection search (#593): find the lenses that put most of
a light guide's light on a detector, or of the light of the bench's tissue phantom behind its
objective (``phantom_light``).

``Bench`` (``raycrafter.api``) inherits them. The search runs here, with the same core functions
as the agents' background job (``raycrafter.core.collection_search``); it changes nothing on
the bench. ``open_found_design`` (``tube_lens_methods``) puts one of
the designs found on the bench.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from raycrafter.core.collection_phantom import PhantomSource, phantom_source
from raycrafter.core.collection_results import CollectionSearchResult, finish
from raycrafter.core.collection_scene import CollectionScene, scene_from_plain
from raycrafter.core.collection_search import search_collection
from raycrafter.core.state import OpticalState


class CollectionSearchMethods:
    """The light collection search, for ``Bench`` to inherit."""

    _state: Callable[[], OpticalState]  # of ``Bench``

    def phantom_light(
        self,
        field_width_mm: float | None = None,
        room_mm: float = 0.0,
        to_first_lens_mm: float | None = None,
    ) -> PhantomSource:
        """The light of the bench's tissue phantom as it leaves the objective, as the ``source`` of
        ``find_collection_lenses``. What stands behind the objective is left out.

        Parameters
        ----------
        field_width_mm : float, optional
            The width of the scanned field, in the tissue: the light comes from all over it. By
            default the width of the bench's emitter.
        room_mm : float
            Kept free behind the objective, as for the laser's dichroic. A datasheet objective has
            no housing on the bench and ends at its back aperture: add what the real one has behind that.
        to_first_lens_mm : float, optional
            Exactly how far behind the objective's back (its back aperture, or its last glass) the
            first lens stands, as a microscope with a dichroic there usually sets it. The dichroic
            itself is not modelled. By default the search chooses the distance.

        Raises
        ------
        ValueError
            If the bench has no tissue phantom, or no lens marked as back aperture (a datasheet
            objective need not be marked).

        Example
        -------
        >>> from raycrafter import Bench
        >>> from raycrafter.core.collection_scene import recipe_a
        >>> bench = Bench(empty=True)
        >>> bench.set_source_medium("WATER")  # doctest: +SKIP
        >>> bench.add_objective(12.5, 0.8, 1.333, working_distance_mm=3.0)  # doctest: +SKIP
        >>> bench.set_tissue_phantom("ZINTER_2011_LS100")  # doctest: +SKIP
        >>> light = bench.phantom_light(1.0, to_first_lens_mm=80.0)  # doctest: +SKIP
        >>> result = bench.find_collection_lenses(recipe_a(source=light))  # doctest: +SKIP
        """
        return phantom_source(self._state(), field_width_mm, room_mm, to_first_lens_mm)

    def find_collection_lenses(
        self,
        scene: CollectionScene | dict,
        threads: int | None = None,
        time_limit_s: float | None = None,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> CollectionSearchResult:
        """Find the catalogue lenses that put most of a light guide's light on a detector. Two
        lenses take a minute or two (about five with no cube between them: most pairs are then only
        looked at), three about five, four about ten and five about twenty, and only a part of the
        combinations of more than two can be tried. The bench is not changed, and only used by
        ``phantom_light``, whose light may stand in place of the guide's; the shares are then of the
        light that the objective collects, with ``centre_score`` and ``edge_score`` for the scanned
        field's centre and edge, and ``score_error``, as the light is counted on photons. Lenses in front
        of the first cube may then be up to 2" wide and have longer focal lengths, and
        ``by_first_lens_size`` compares the best design with each size of first lens
        (``first_lens_advice``: in words); ``into_first_lens`` is the share that gets into it.
        ``collection_scene.into_guide`` makes the scene for a light guide in place of the detector, with no
        cube: one lens, or two that image the objective's back onto the guide (a minute or two).

        ``free_space_mm`` and ``free_space_at`` of the scene keep a length free for a filter or a mount,
        beside the cubes or in front of the detector. There is no limit on pulse stretching: it does
        not matter for collected light.

        Parameters
        ----------
        scene : CollectionScene or dict
            What is asked for (``raycrafter.core.collection_scene``): the guide, lens slots and
            cubes in order, the detector, clearance, wavelengths, suppliers, lenses to keep.
            ``collection_scene.recipe_a`` makes the usual ones, whose three to five lenses are tried
            in every order among the cubes (``any_placing``). A dict is read as
            ``scene_from_plain`` reads it.
        threads : int, optional
            How many threads trace at once; by default up to four, leaving one core free.
        time_limit_s : float, optional
            The search ends with the best so far after this long; tuning and checking the
            designs then takes up to a minute more.
        progress : callable, optional
            Called with the fraction done (0 to 1; a guess) and what is being done.
        stop : callable, optional
            Asked about once a second; once it returns True the search ends with the best so
            far (as after ``time_limit_s``).

        Returns
        -------
        CollectionSearchResult
            ``ceiling`` is the most any lenses could deliver; ``designs`` the ten best, each with
            its parts, their order (``parts_in_order``), gaps, the share delivered in a mount
            (``score``: only light inside the lenses' stated clear apertures counts, and the order
            of the designs goes by it), its coating range, the share through the whole glass
            (``whole_glass_score``: what the opened design shows), its room for error and
            ``collection``'s own check of the latter; ``first_try`` what a person
            would try; ``statement`` what was searched and what was not. ``open_found_design`` puts
            one on the bench.

        Raises
        ------
        ValueError
            If the scene cannot be served; the message says why.

        Example
        -------
        >>> from raycrafter import Bench
        >>> from raycrafter.core.collection_scene import recipe_a
        >>> bench = Bench(empty=True)
        >>> result = bench.find_collection_lenses(recipe_a(cube="C4W"))  # doctest: +SKIP
        >>> _ = bench.open_found_design(result.designs[0])  # doctest: +SKIP
        """
        if isinstance(scene, dict):
            scene = scene_from_plain(scene)
        if threads is None:
            threads = max(1, min(4, (os.cpu_count() or 2) - 1))
        share = 0.9  # of the progress bar; the rest is tuning and checking the leaders
        outcome = search_collection(
            scene,
            None if progress is None else lambda fraction, text: progress(share * fraction, text),
            stop,
            threads,
            time_limit_s,
        )
        return finish(
            outcome,
            None
            if progress is None
            else lambda fraction, text: progress(share + 0.1 * fraction, text),
            threads=threads,
            stop=stop,
        )
