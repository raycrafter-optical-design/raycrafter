"""Which lens the aberrations panel shows, and what its controls do to the bench (#323).

``AberrationActions`` (``MW.aberrations``) owns the one ``AberrationPanel``, which sits at the
right of the side view (in the top row, beside the iPython prompt if that is open) from when
it is opened until its close button is pressed. Clicks on the bench, other lenses or other
controls leave it open. It shows:

- with the paraxial lens tool active, the next lens to be placed;
- else the selected paraxial lens, or, when something else is selected, the lens it last
  showed (if it is still on the bench: not after it is deleted or another design is opened);
- else nothing ("Select a paraxial lens").

A lens of a live instrument (#398) is shown greyed, with a note: it changes only through the
instrument's inputs, until it is detached.

It opens only from the paraxial lens's "Aberrations" button in the context bar or its
right-click menu, never on a click on a lens: that would narrow the side view under the
pointer as a drag starts.

Ticking the box or moving a slider changes only the lens's terms: the stop, the beams and every
position stay as they are. Unticking keeps the terms in the panel (greyed), so ticking again
gives them back. Only "Fill this lens" fits the beams to the lens
(``core.aberrated_lens_fit``), as its own undo step.

"Colour by height" (#360) is a view, not an edit: while it is ticked, the panel is open
and the design has one field (``core.height_colours``), the window draws that field with
``HEIGHT_RAY_COUNT`` rays, each coloured by its height in the pupil, and colours the spot's
rings, the ray fan's points and the focus rays to match. Ticking it shows the Rays mode, with
the spot, the ray fan and the focus rays in front. The design's own ray count is kept (the field editor shows it
greyed as 7 meanwhile), and nothing goes into the undo history or the file. Closing the panel,
or a design that no longer allows it, unticks it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeGuard

from raycrafter.core import instruments
from raycrafter.core.height_colours import HEIGHT_RAY_COUNT, colour_by_height_reason
from raycrafter.core.seidel import compute_seidel
from raycrafter.core.state import AnyElement, LensAberrations, PlacedLens
from raycrafter.core.stop import fill_refusal
from raycrafter.gui.aberration_settings import AberrationPanel
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.tool_palette import Tool

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

NEXT_LENS_TITLE = "next lens"
STATUS_MESSAGE_MS = 5000


class AberrationActions:
    """Opens and closes the aberrations panel, shows a lens in it and applies its edits.

    Parameters
    ----------
    window : MainWindow
        Its ``context_bar``, ``side_view``, ``tool_palette``, ``ipython`` and ``model`` are
        used.
    """

    def __init__(self, window: MainWindow) -> None:
        self.window = window
        self.panel = AberrationPanel()
        self.panel.hide()
        window.ipython.add_beside_view(self.panel)
        # The aberrations of the next paraxial lens to be placed (None: a plain one).
        self.next_aberrations: LensAberrations | None = None
        # The lens on the bench that the panel shows (when the tool is not placing one), and
        # its index, which finds it again after undo has replaced the bench's elements.
        self.lens: PlacedLens | None = None
        self.lens_index: int | None = None
        # The terms of lenses whose box was unticked, shown greyed and given back by ticking it,
        # by the id of the lens (kept too, as ids are reused; None for the next lens).
        self.switched_off: dict[int, tuple[PlacedLens | None, LensAberrations]] = {}

        self.panel.aberrations_changed.connect(self.on_aberrations_changed)
        self.panel.drag_finished.connect(window.request_update)
        self.panel.fill_requested.connect(self.fill_lens)
        self.panel.close_requested.connect(self.close)
        self.panel.colour_by_height_toggled.connect(self.on_colour_by_height_toggled)
        self.button = window.context_bar.aberrations_button
        self.button.toggled.connect(self._on_button_toggled)

    # ------------------------------------------------------------------ opening and closing

    def is_open(self) -> bool:
        """True while the panel is shown."""
        return not self.panel.isHidden()

    def open(self) -> None:
        """Show the panel beside the side view, up to date."""
        self.refresh()
        self.panel.show()
        self._show_button_state()

    def close(self) -> None:
        """Hide the panel; the side view takes its room back. "Colour by height" ends."""
        self.panel.hide()
        self._show_button_state()
        self.update_colour_by_height()

    def open_for_element(self, element_index: int) -> None:
        """Show the panel for a paraxial lens (the right-click menu's "Aberrations…")."""
        self._remember(element_index)
        side_view = self.window.side_view
        if self.window.tool_palette.current_tool() == Tool.MOVE:
            side_view.set_selected_element(element_index)  # its settings in the context bar too
        self.open()

    def _on_button_toggled(self, checked: bool) -> None:
        if checked:
            self.open()
        else:
            self.close()

    def _show_button_state(self) -> None:
        """Keep the context bar's "Aberrations" button pressed while the panel is shown."""
        self.button.blockSignals(True)
        self.button.setChecked(self.is_open())
        self.button.blockSignals(False)

    # ------------------------------------------------------------------ which lens

    def placing(self) -> bool:
        """True while the paraxial lens tool is placing the next lens."""
        return self.window.tool_palette.current_tool() == Tool.ADD_PARAXIAL_LENS

    def shown_lens(self) -> tuple[int, PlacedLens] | None:
        """The lens on the bench that the panel shows, and its index; None for the next lens
        or none (a lens no longer on the bench was deleted)."""
        if self.placing() or self.lens is None:
            return None
        for index, element in enumerate(self.window.model.state.elements):
            if element is self.lens:
                self.lens_index = index
                return index, self.lens
        self.lens = self.lens_index = None  # deleted
        return None

    def follow_replaced_elements(self) -> None:
        """Undo or redo replaced the bench's elements with copies: keep showing the lens at the
        same place, if it is still a paraxial lens."""
        elements = self.window.model.state.elements
        index = self.lens_index
        if index is not None and self.lens not in elements:
            same_place = elements[index] if index < len(elements) else None
            self.lens = same_place if _is_paraxial_lens(same_place) else None
            self.lens_index = index if self.lens is not None else None

    def forget_lens(self) -> None:
        """Show no lens until one is selected (after File > New or Open)."""
        self.lens = self.lens_index = None
        if self.is_open():
            self.refresh()

    def follow_selection(self, element_index: int | None) -> None:
        """The selection or the tool changed: show the selected paraxial lens, or keep the lens
        shown. The panel stays open or closed as it was."""
        elements = self.window.model.state.elements
        selected = None if element_index is None else elements[element_index]
        if not self.placing() and element_index is not None and _is_paraxial_lens(selected):
            self._remember(element_index)
        if self.is_open():
            self.refresh()

    def _remember(self, element_index: int) -> None:
        element = self.window.model.state.elements[element_index]
        assert isinstance(element, PlacedLens)  # a paraxial lens
        self.lens, self.lens_index = element, element_index

    # ------------------------------------------------------------------ showing

    def refresh(self) -> None:
        """Show the lens's settings (or the next lens's), and how much of it the design uses.

        Called after each change has settled (``MW.update_slow_plots``) while the panel is
        open: the selected field's wavelength and the beams may have changed.
        """
        if self.panel.is_dragging():
            return
        self.update_colour_by_height()
        state = self.window.model.state
        wavelength_nm = state.selected_field.wavelength_nm
        if self.placing():
            off = self._switched_off_terms(None)
            self.panel.show_lens(
                NEXT_LENS_TITLE, self.next_aberrations, wavelength_nm, False, switched_off=off
            )
            return
        shown = self.shown_lens()
        if shown is None:
            self.panel.show_no_lens()
            return
        index, lens = shown
        instrument_id = instruments.instrument_id(state, index)
        note = ""
        if instrument_id is not None:  # changed only through the instrument's inputs (#398)
            name = instruments.instrument_name(state, instrument_id)
            note = f"Part of the {name}: Detach it to edit"
        elif lens.aberrations is not None and self.is_open():
            note = compute_seidel(state).lens_brief_notes.get(index, "")
        off = self._switched_off_terms(lens)
        self.panel.show_lens(
            lens.name,
            lens.aberrations,
            wavelength_nm,
            True,
            note,
            off,
            editable=instrument_id is None,
        )

    def _switched_off_terms(self, lens: PlacedLens | None) -> LensAberrations | None:
        """The terms a lens (None: the next lens) had when its box was unticked, if any."""
        kept = self.switched_off.get(id(lens))
        return kept[1] if kept is not None and kept[0] is lens else None

    def _remember_switched_off(self, lens: PlacedLens | None) -> None:
        """Keep the terms the panel shows as the box is unticked, to give them back."""
        self.switched_off[id(lens)] = (lens, self.panel.terms_shown())

    # ------------------------------------------------------------------ colour by height

    def colour_by_height(self) -> bool:
        """True while the rays are drawn coloured by height (#360): the box is ticked, the
        panel is open and the design allows it."""
        return (
            self.is_open()
            and self.panel.colour_by_height()
            and not colour_by_height_reason(self.window.model.state)
        )

    def drawn_ray_count(self) -> int | None:
        """The rays per field to draw in place of the design's count; None for the design's."""
        return HEIGHT_RAY_COUNT if self.colour_by_height() else None

    def on_colour_by_height_toggled(self, checked: bool) -> None:
        """Ticked: show the Rays mode, with the spot, ray fan and focus rays in front. Either way,
        redraw (no undo step: the design does not change)."""
        if checked:
            self.window.set_analysis_mode(Mode.RAYS)
            self.window.show_tab(self.window.spot_panel)
            self.window.show_tab(self.window.ray_fan_panel)
            self.window.show_tab(self.window.focal_rays_panel)
        self.update_colour_by_height()

    def update_colour_by_height(self) -> None:
        """Enable the box if the design allows it (else grey and untick it), and redraw if
        whether the rays are coloured has changed."""
        reason = colour_by_height_reason(self.window.model.state)
        self.panel.show_colour_by_height(not reason, reason)
        if not self.is_open() and self.panel.colour_by_height():
            self.panel.colour_by_height_box.setChecked(False)  # emits: calls this again
            return
        field_editor = self.window.field_editor
        if field_editor.drawn_ray_count != self.drawn_ray_count():
            field_editor.set_drawn_ray_count(self.drawn_ray_count())
            self.window.request_update()

    # ------------------------------------------------------------------ edits

    def on_aberrations_changed(self, aberrations: LensAberrations | None) -> None:
        """The panel's settings changed: the next lens's (its ghost follows), or the shown
        lens's. Nothing else changes: not the stop, the beams or any position."""
        if self.placing():
            if aberrations is None:
                self._remember_switched_off(None)
            self.next_aberrations = aberrations
            self.window.tools.update_paraxial_ghost()
            return
        shown = self.shown_lens()
        if shown is None:
            return
        index, lens = shown
        if aberrations is None:
            self._remember_switched_off(lens)
        try:
            self.window.model.set_lens_aberrations(index, aberrations)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        # A run of small steps (a slider drag) is one undo step.
        self.window.request_update(undo_merge_key=("paraxial aberrations", index))

    def fill_lens(self) -> None:
        """ "Fill this lens": make the lens the stop the beams fill, its full field the
        design's largest field angle there (``aberrated_lens_fit``). One undo step."""
        shown = self.shown_lens()
        if shown is None or shown[1].aberrations is None:
            return
        if not self.window.model.fit_beams_to_lens(shown[0]):
            refusal = fill_refusal(self.window.model.state).replace("the stop", "the lens")
            self.window.statusBar().showMessage(refusal, STATUS_MESSAGE_MS)
            return
        self.window.field_editor.refresh()  # "Fields fill the stop" is now ticked
        self.refresh()
        self.window.request_update()


def _is_paraxial_lens(element: AnyElement | None) -> TypeGuard[PlacedLens]:
    """True for an ideal thin lens, with aberrations or without (not a datasheet objective)."""
    return isinstance(element, PlacedLens) and element.is_ideal_thin_lens
