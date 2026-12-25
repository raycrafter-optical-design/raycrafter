"""What runs round the edits of ``OpticalModel``: decorators that mark its methods.

Each says what an edit of one kind must be followed by, in one place: ``edits_fields`` brings the
automatic colour rule up to date, and ``keeps_instruments`` and ``edits_instruments`` guard the live
instruments and join the gaps' media. It has no Qt code.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable
from dataclasses import fields as dataclass_fields
from typing import TYPE_CHECKING, Any, TypeVar

from raycrafter.core import field_colours, instruments, media
from raycrafter.core.state import OpticalState

if TYPE_CHECKING:
    from raycrafter.core.model import OpticalModel

_Edit = TypeVar("_Edit", bound=Callable[..., Any])


def edits_fields(method: _Edit) -> _Edit:
    """Mark a model method that changes the fields (their number, angles, positions or
    wavelengths): the automatic colour rule is brought up to date after it (#284,
    ``field_colours.update_automatic_rule``). The one place field edits are caught."""

    @functools.wraps(method)
    def edit_then_update_colours(self: OpticalModel, *args: Any, **kwargs: Any) -> Any:
        result = method(self, *args, **kwargs)
        field_colours.update_automatic_rule(self.state)
        return result

    return edit_then_update_colours  # type: ignore[return-value]


def keeps_instruments(method: _Edit) -> _Edit:
    """Mark a model method that can change elements: it is refused, and the bench put back, if
    it changed an instrument's elements other than by moving the whole instrument (#377,
    ``instruments.edit_problem``). The one place such edits are caught.

    The bench is copied before the edit only while it holds an instrument (~0.3 ms).

    Every edit it marks is also followed by ``media.join_gap_media``, so that gaps joined across
    an open aperture, obstruction or mirror never hold two media after a move or a
    deletion (#382); one that would leave an instrument's mirror between two is refused (#432).
    """

    @functools.wraps(method)
    def edit_then_check(self: OpticalModel, *args: Any, **kwargs: Any) -> Any:
        if not self.state.instruments:
            result = method(self, *args, **kwargs)
            media.join_gap_media(self.state)
            return result
        before = copy.deepcopy(self.state)
        result = method(self, *args, **kwargs)
        media.join_gap_media(self.state)
        problem = instruments.edit_problem(before, self.state) or media.edge_mirror_problem(
            self.state
        )
        if problem is not None:
            _put_back(self.state, before)
            raise ValueError(problem)
        return result

    edit_then_check.keeps_instruments = True  # type: ignore[attr-defined]  # (a test checks)
    return edit_then_check  # type: ignore[return-value]


def edits_instruments(method: _Edit) -> _Edit:
    """Mark a model method that adds, rebuilds, detaches or removes an instrument: as
    ``keeps_instruments`` (whose instrument check such an edit would fail), it is followed by
    ``media.join_gap_media``, and refused, the bench put back, if it would leave a mirror
    between two media (``media.edge_mirror_problem``)."""

    @functools.wraps(method)
    def edit_then_join_media(self: OpticalModel, *args: Any, **kwargs: Any) -> Any:
        before = copy.deepcopy(self.state)
        result = method(self, *args, **kwargs)
        media.join_gap_media(self.state)
        problem = media.edge_mirror_problem(self.state)
        if problem is not None:
            _put_back(self.state, before)
            raise ValueError(problem)
        return result

    return edit_then_join_media  # type: ignore[return-value]


def _put_back(state: OpticalState, before: OpticalState) -> None:
    """Put the state back as it was, in place, so that whatever holds the state object sees
    it as it was."""
    for state_field in dataclass_fields(before):
        setattr(state, state_field.name, getattr(before, state_field.name))
