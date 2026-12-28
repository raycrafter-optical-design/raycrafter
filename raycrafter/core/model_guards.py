"""What runs round the edits of ``OpticalModel``: decorators that mark its methods.

Each says what an edit of one kind must be followed by, in one place: ``edits_fields`` brings the
automatic colour rule up to date, ``keeps_instruments`` and ``edits_instruments`` guard the live
instruments and join the gaps' media, and ``follows_return_pass`` is for the few others that a
return pass must follow. In a design with a return pass the last three hand the edit to
``return_pass_edits.edit`` (#588), unless it is part of a live instrument (#605); in one with a
tissue phantom they keep its unscattered rays filling the objective
(``phantom_settings.follow_emitter``). It has no Qt code.
"""

from __future__ import annotations

import copy
import functools
import inspect
from collections.abc import Callable
from dataclasses import fields as dataclass_fields
from typing import TYPE_CHECKING, Any, TypeVar

from raycrafter.core import (
    field_colours,
    image_gives_way,
    instruments,
    media,
    phantom_settings,
    return_pass,
    return_pass_edits,
)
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


def _problem_after_edit(before: OpticalState, after: OpticalState) -> str | None:
    """Why an edit of the elements may not be made: it changed an instrument, or left the mirror
    of one between two media. None if it may."""
    return instruments.edit_problem(before, after) or media.edge_mirror_problem(after)


def _with_return_pass(
    self: OpticalModel,
    method: Callable[..., Any],
    args: tuple,
    kwargs: dict[str, Any],
    problem_after: Callable[[OpticalState, OpticalState], str | None] | None = None,
) -> Any:
    """Run a method of a model whose design has a return pass (``return_pass_edits.edit``)."""
    bound = inspect.signature(method).bind(self, *args, **kwargs)
    bound.apply_defaults()
    arguments = {name: value for name, value in bound.arguments.items() if name != "self"}

    def run(changed: dict[str, Any]) -> Any:
        bound.arguments.update(changed)
        return method(*bound.args, **bound.kwargs)

    return return_pass_edits.edit(self.state, method.__name__, arguments, run, problem_after)


def _has_free_return_pass(state: OpticalState) -> bool:
    """True if the design has a return pass that its edits must look after: not one that is part of
    a live instrument (#605), which the instrument's own guard keeps as it was built."""
    return bool(state.return_passes) and return_pass.owner(state) is None


def follows_return_pass(method: _Edit) -> _Edit:
    """Mark a model method that moves no element, but is given one by its index or changes what a
    return element is made from (a name, a medium): in a design with a return pass (#588) it acts
    on the part on its first pass, and the way back is made again. The methods marked
    ``keeps_instruments`` or ``edits_instruments`` do so too."""

    @functools.wraps(method)
    def edit_first_pass(self: OpticalModel, *args: Any, **kwargs: Any) -> Any:
        if _has_free_return_pass(self.state):
            result = _with_return_pass(self, method, args, kwargs)
        elif self.state.return_passes:
            before = copy.deepcopy(self.state)
            result = method(self, *args, **kwargs)
            return_pass.match_ways(before, self.state)
        else:
            result = method(self, *args, **kwargs)
        phantom_settings.follow_emitter(self.state)
        return result

    edit_first_pass.follows_return_pass = True  # type: ignore[attr-defined]  # (a test checks)
    return edit_first_pass  # type: ignore[return-value]


def keeps_instruments(method: _Edit) -> _Edit:
    """Mark a model method that can change elements: it is refused, and the bench put back, if
    it changed an instrument's elements other than by moving the whole instrument (#377,
    ``instruments.edit_problem``). The one place such edits are caught.

    The bench is copied before the edit only while it holds an instrument (~0.3 ms).

    Every edit it marks is also followed by ``media.join_gap_media``, so that gaps joined across
    an open aperture, obstruction or mirror never hold two media after a move or a
    deletion (#382); one that would leave an instrument's mirror between two is refused (#432).

    With a return pass on the bench the edit is run by ``return_pass_edits.edit`` (#588). While the
    window's "Lock focus" is on, the image plane is not in its way (``image_gives_way``).
    """

    @functools.wraps(method)
    def edit(self: OpticalModel, *args: Any, **kwargs: Any) -> Any:
        if not self.focus_is_locked:
            result = edit_then_check(self, *args, **kwargs)
        else:
            arguments = inspect.signature(method).bind(self, *args, **kwargs).arguments
            with image_gives_way.for_edit(self.state, True, method.__name__, arguments):
                result = edit_then_check(self, *args, **kwargs)
        phantom_settings.follow_emitter(self.state)
        return result

    def edit_then_check(self: OpticalModel, *args: Any, **kwargs: Any) -> Any:
        if _has_free_return_pass(self.state):
            return _with_return_pass(self, method, args, kwargs, _problem_after_edit)
        if not self.state.instruments:
            result = method(self, *args, **kwargs)
            media.join_gap_media(self.state)
            return result
        before = copy.deepcopy(self.state)
        result = method(self, *args, **kwargs)
        media.join_gap_media(self.state)
        problem = _problem_after_edit(before, self.state)
        if problem is not None:
            _put_back(self.state, before)
            raise ValueError(problem)
        return_pass.match_ways(before, self.state)
        return result

    edit.keeps_instruments = True  # type: ignore[attr-defined]  # (a test checks)
    edit.follows_return_pass = True  # type: ignore[attr-defined]
    return edit  # type: ignore[return-value]


def edits_instruments(method: _Edit) -> _Edit:
    """Mark a model method that adds, rebuilds, detaches or removes an instrument: as
    ``keeps_instruments`` (whose instrument check such an edit would fail), it is followed by
    ``media.join_gap_media``, and refused, the bench put back, if it would leave a mirror
    between two media (``media.edge_mirror_problem``)."""

    @functools.wraps(method)
    def edit_then_join_media(self: OpticalModel, *args: Any, **kwargs: Any) -> Any:
        if _has_free_return_pass(self.state):
            return _with_return_pass(self, method, args, kwargs)  # it checks the mirrors too
        before = copy.deepcopy(self.state)
        result = method(self, *args, **kwargs)
        media.join_gap_media(self.state)
        problem = media.edge_mirror_problem(self.state)
        if problem is not None:
            _put_back(self.state, before)
            raise ValueError(problem)
        phantom_settings.follow_emitter(self.state)
        return result

    edit_then_join_media.follows_return_pass = True  # type: ignore[attr-defined]
    return edit_then_join_media  # type: ignore[return-value]


def _put_back(state: OpticalState, before: OpticalState) -> None:
    """Put the state back as it was, in place, so that whatever holds the state object sees
    it as it was."""
    for state_field in dataclass_fields(before):
        setattr(state, state_field.name, getattr(before, state_field.name))
