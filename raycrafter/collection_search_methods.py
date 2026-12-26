"""The ``Bench`` methods of the light collection search (#593): find the lenses that put most of
a light guide's light on a detector, and open one of the designs found.

``Bench`` (``raycrafter.api``) inherits them. The search runs here, with the same core functions
as the agents' background job (``raycrafter.core.collection_search``); it does not look at the
bench's own design, and changes it only when a design is opened.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core import project_file
from raycrafter.core.collection_results import CollectionSearchResult, FoundDesign, finish
from raycrafter.core.collection_scene import CollectionScene, scene_from_plain
from raycrafter.core.collection_search import search_collection


class CollectionSearchMethods:
    """The light collection search, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    def find_collection_lenses(
        self,
        scene: CollectionScene | dict,
        threads: int | None = None,
        time_limit_s: float | None = None,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> CollectionSearchResult:
        """Find the catalogue lenses that put most of a light guide's light on a detector. Two
        lenses take a minute or two; three take a few minutes, and only a part of the combinations
        can be tried. The bench is neither used nor changed.

        Parameters
        ----------
        scene : CollectionScene or dict
            What is asked for (``raycrafter.core.collection_scene``): the guide, lens slots and
            cubes in order, the detector, clearance, wavelengths, suppliers, lenses to keep.
            ``collection_scene.recipe_a`` makes the usual ones. A dict is read as
            ``scene_from_plain`` reads it.
        threads : int, optional
            How many threads trace at once; by default up to four, leaving one core free.
        time_limit_s : float, optional
            The search ends with the best so far after this long; tuning and checking the
            designs then takes up to half a minute more.
        progress : callable, optional
            Called with the fraction done (0 to 1; a guess) and what is being done.
        stop : callable, optional
            Asked about once a second; once it returns True the search ends with the best so
            far (as after ``time_limit_s``).

        Returns
        -------
        CollectionSearchResult
            ``ceiling`` is the most any lenses could deliver; ``designs`` the ten best, each
            with its parts, gaps, the share delivered (``score``), its coating range, its room
            for error and ``collection``'s own check; ``first_try`` what a person would try;
            ``statement`` what was searched and what was not. ``open_collection_design`` opens one.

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
        >>> bench.open_collection_design(result.designs[0])  # doctest: +SKIP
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

    def open_collection_design(self, design: FoundDesign, discard_unsaved: bool = False) -> dict:
        """Replace the bench's design with one a light collection search found: the guide, the
        lenses, the cage cubes and the detector, as an ordinary design. Returns the design.

        It is read from a temporary project file, which is then removed: save it under a name
        of your own (``save_project``) to keep it.

        Raises
        ------
        ValueError
            If the bench has unsaved changes and ``discard_unsaved`` is False.
        """
        assert design.state is not None
        with tempfile.TemporaryDirectory(prefix="raycrafter_collection_") as folder:
            target = Path(folder) / f"found{project_file.FILE_EXTENSION}"
            project_file.save_project(design.state, target)
            return self._call(
                "load_project", file_path=str(target), discard_unsaved=discard_unsaved
            )
