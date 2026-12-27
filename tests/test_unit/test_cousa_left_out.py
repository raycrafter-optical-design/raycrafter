"""The Cousa from its published lenses is not in this version (``lenscatalog.cousa``), and nothing offers
it; the maker's black box of it is. A merge from ``dev`` must not bring it back by accident."""

from raycrafter import Bench
from raycrafter.control.tool_names import EDITING_TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core.examples import EXAMPLES
from raycrafter.lenscatalog import cousa, vendors

BOX = "Pacific Optica Cousa"


def test_only_the_makers_black_box_is_in_the_catalogue_under_its_plain_name():
    found = [
        entry
        for entry in vendors.load_catalog().values()
        if "cousa" in f"{entry.part_number} {entry.short_name} {entry.description}".lower()
    ]
    assert [(entry.part_number, entry.short_name) for entry in found] == [(BOX, BOX)]
    assert not cousa.PRESCRIPTION
    assert not cousa.is_cousa("Cousa (published lenses)")


def test_nothing_offers_the_lens_or_a_collar_to_turn():
    assert not [name for name in EXAMPLES if "cousa" in name.lower()]
    assert not [name for name in EDITING_TOOL_NAMES if "collar" in name]
    for interface in (Bench, DesignTools):
        assert not [name for name in dir(interface) if "collar" in name]
    assert "collar" not in (DesignTools.get_design.__doc__ or "")
