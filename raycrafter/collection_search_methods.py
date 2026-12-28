"""The ``Bench`` methods of the light collection search (#593): find the lenses that put most of
a light guide's light on a detector.

``Bench`` (``raycrafter.api``) inherits them. The search runs here, with the same core functions
as the agents' background job (``raycrafter.core.collection_search``); it does not look at the
bench's own design and changes nothing. ``open_found_design`` (``tube_lens_methods``) puts one of
the designs found on the bench.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from raycrafter.core.collection_results import CollectionSearchResult, finish
from raycrafter.core.collection_scene import CollectionScene, scene_from_plain
from raycrafter.core.collection_search import search_collection


class CollectionSearchMethods:
    """The light collection search, for ``Bench`` to inherit."""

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
        combinations of more than two can be tried. The bench is neither used nor changed.

        The limits of the other searches are not offered here: no room can be asked to stay free for
        something else (only ``clearance_mm`` on either side of each lens, and ``gap_after_mm`` behind a
        cube), and pulses do not matter for collected light.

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
        )
