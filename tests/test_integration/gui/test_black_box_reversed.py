"""A black box can be turned round from the window (#299): the Flip entry, the F key's action,
for every packaged box."""

from __future__ import annotations

import pytest

from raycrafter.gui.bench_viewer import element_rows
from raycrafter.gui.main_window import MainWindow
from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.whitebox import facing_text
from tests.act508 import act508_model


@pytest.mark.parametrize("part_number", sorted(whitebox.load_lenses()))
def test_the_flip_entry_of_every_box_is_enabled_and_turns_it_round_and_back(
    application, part_number
):
    window = MainWindow(act508_model())
    window.show()
    surrogate = whitebox.surrogate(part_number)
    window.model.set_field_value(
        0, "wavelength_nm", 1000.0 * surrogate.wavelengths[len(surrogate.wavelengths) // 2].um
    )
    window.model.insert_elements([window.model.make_lens(part_number, front_z=200.0)])
    index = next(i for i, lens in enumerate(window.model.state.elements) if lens.is_black_box)
    if whitebox.is_tube_lens(part_number):  # comes the other way round, and is never "reversed"
        assert window.model.state.elements[index].flipped
        window.flip_lens(index)
    flip = next(
        a for a in window.build_element_menu(index).actions() if a.text().startswith("Flip")
    )
    assert flip.isEnabled()
    side_view = window.side_view
    side_view.set_hovered_element(index)
    side_view.place_name_tag()
    assert side_view.name_tag.toPlainText().endswith(f"· {facing_text(part_number, False)}")
    window.flip_lens(index)
    assert window.model.state.elements[index].flipped
    # which way round it is now: in the status bar, the hover tag and the list of parts
    prefix = "" if whitebox.is_tube_lens(part_number) else "reversed: "
    reversed_text = f"{prefix}{facing_text(part_number, True)}"
    assert reversed_text in window.statusBar().currentMessage()
    side_view.place_name_tag()
    assert side_view.name_tag.toPlainText().endswith(f"· {reversed_text}")
    state = window.model.state
    assert reversed_text in " ".join(element_rows(state, {})[index][2])
    window.flip_lens(index)
    assert not window.model.state.elements[index].flipped
    window.close()
