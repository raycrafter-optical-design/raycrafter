"""Tests of the short lens labels: the Option (Alt) label over a lens, and the focal length
and vendor wording the bench viewer and that label share."""

import numpy as np

from raycrafter.core.element_drawing import focal_length_label, lens_label_text, short_number
from raycrafter.lenscatalog import vendors
from tests.act508 import act508_model


def test_vendors_have_short_codes_and_unknown_names_have_none():
    assert vendors.vendor_code("Thorlabs") == "TL"
    assert vendors.vendor_code("Edmund Optics") == "EO"
    assert vendors.vendor_code("Acme Optics") is None
    assert vendors.vendor_code(None) is None


def test_numbers_are_short_and_unitless():
    assert short_number(25.5) == "25.5"
    assert short_number(200.0) == "200"
    assert short_number(199.954) == "200"
    assert short_number(-100.04) == "-100"


def test_focal_length_labels_with_and_without_units():
    assert focal_length_label(200.0, with_units=False) == "f=200"
    assert focal_length_label(200.0, with_units=True) == "f=200 mm"
    assert focal_length_label(np.inf, with_units=True) == "f=∞"


def test_option_label_gives_supplier_diameter_and_focal_length():
    model = act508_model()
    model.add_lens("ACT508-200-A")
    model.add_lens("32919")
    elements = model.state.elements
    thorlabs_index = next(
        i for i, lens in enumerate(elements) if lens.part_number == "ACT508-200-A"
    )
    edmund_index = next(i for i, lens in enumerate(elements) if lens.part_number == "32919")
    thorlabs_lens, edmund_lens = elements[thorlabs_index], elements[edmund_index]

    assert lens_label_text(thorlabs_lens, model.lens_focal_length_mm(thorlabs_index)) == (
        "TL, Ø50.8, f=200"
    )
    assert lens_label_text(edmund_lens, model.lens_focal_length_mm(edmund_index)) == (
        "EO, Ø25, f=250"  # its outside diameter; 24 mm of it is clear (#145)
    )


def test_option_label_leaves_out_a_supplier_that_is_unknown():
    """A lens with no supplier (here a paraxial one) shows its diameter and focal length only."""
    model = act508_model()
    model.insert_element(model.make_paraxial_lens(120.0, z=400.0))
    paraxial_lens = next(lens for lens in model.state.elements if lens.is_paraxial)

    assert paraxial_lens.vendor is None
    assert lens_label_text(paraxial_lens, 120.0) == "Ø50.8, f=120"
