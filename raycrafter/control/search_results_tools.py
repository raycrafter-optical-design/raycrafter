"""The agent tool that reads what the user's searches for lenses have found (#608).

``DesignTools`` (``raycrafter.control.tools``) inherits it. What there is to read comes from the front
end (``search_source``); the answer is made by ``raycrafter.control.search_results_view``.
"""

from __future__ import annotations

from raycrafter.control.search_results_view import (
    SearchSnapshot,
    SearchSource,
    describe_open_searches,
)
from raycrafter.core.model import OpticalModel


class SearchResultsTools:
    """Reading the open results of the searches, for ``DesignTools`` to inherit."""

    model: OpticalModel
    # Where the front end keeps its results (set by the window's ``AgentLink`` and the MCP server);
    # None: it keeps none.
    search_source: SearchSource | None = None

    def get_open_search_results(
        self,
        search: str | None = None,
        include_curves: bool = False,
        include_past: bool = False,
        designs: list[str] | None = None,
    ) -> dict:
        """What the user's lens optimiser has found, or is finding: use this when the user asks about
        the search or the designs on their screen. Do not start a new search for that. Nothing is
        run (instant). It covers every search of Analyse > Lens optimiser (tube lens, scan lens,
        beam expander, scan and tube lens together, one scan mirror onto the next, onto a
        detector, a better lens) and Analyse > Optimise several gaps, also while their windows are
        closed. With no window open it gives the newest finished search of each kind that this server
        ran itself.

        With no arguments: what the user is looking at (on_screen true; selected_design is the
        design they have selected there), or else the newest. available lists every result there
        is; give the search or the id of one as ``search`` for its result.
        include_past lists the searches saved on this computer too (source "past search"; also those
        of this session); one that the user has reopened is there in any case. Its marks say why a
        new search might find something else: tell the user.

        To keep the answer short, only the best design and the selected one are given in full. The
        others have their main figures; report.not_in_this_answer says what was left out. Give
        designs, a list of their keys, for their parts, gaps, all figures, adjustments and notes, or
        ["all"] for all of it with what was searched. notes_of_every_design holds for each design.

        results_open false: message says why. running: each search under way, with fraction,
        seconds_left and the best design so far. failed: why the last one failed. values are those
        the search was started with, whatever its form shows now. stale true: the bench has
        changed since, so the figures are about another bench: say so (null: the search does not
        depend on the bench, or a past one was not read yet).

        report: summary (what matters most: pass it on), measure (what value is, and what is a good
        one), designs (best first; those of one tie_group cannot be told apart; a title says what sets
        one apart, such as a symmetric relay with fewer different lenses to buy) and beside: what to
        compare them with, such as a lens to buy whole or the design on the bench. Pass on beside
        too: one of these may be the better choice. own: the user's designs, which they added to be
        judged in the same way; their notes say what they do otherwise than asked. value is
        what tolerancing suggests in practice if measure.in_practice is true, low to high its range,
        and places the design without errors. in_builds, where parts were put off at random in
        simulated builds, is what nine of ten builds reach: go by it, and not by value alone, when
        saying what the user will get. doubt and warning say why a figure may not hold,
        notes what to check before buying. why_nothing and try_instead: when nothing was found.
        include_curves adds the figure by angle or wavelength of the designs given in full. The report
        of several gaps is that of gap_search_result, and that of a background job what its own
        ..._result tool gives, in brief where that is long. A design is put on the bench by the user,
        with "Open on the bench".
        """
        snapshot = self.search_source() if self.search_source is not None else SearchSnapshot()
        return describe_open_searches(
            snapshot, self.model.state, search, include_curves, include_past, designs
        )
