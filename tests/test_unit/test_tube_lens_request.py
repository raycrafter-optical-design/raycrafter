"""What may be asked of the search for a tube lens (#593): defaults and refusals."""

from dataclasses import replace

import pytest

from raycrafter.core.tube_lens_request import SUPPLIERS, TubeLensRequest, checked

ASKED = TubeLensRequest(200.0, 20.0, 3.0, (1040.0, 920.0, 980.0))


def test_only_focal_length_beam_field_and_wavelengths_are_needed():
    request = checked(ASKED)
    assert request.wavelengths_nm == (920.0, 980.0, 1040.0)  # in order
    assert request.pupil_distance_mm == 150.0
    assert request.longest_mm == 300.0
    assert request.least_room_behind_mm == 20.0
    assert request.suppliers == SUPPLIERS and request.preferred_supplier is None
    assert (request.fewest_lenses, request.most_lenses, request.designs) == (1, 3, 10)
    assert request.colours_together and not request.any_coating and request.as_built
    # The light at the first lens: the beam and the field's shift over the pupil distance
    assert request.clear_diameter_needed_mm == pytest.approx(35.72, abs=0.01)
    assert request.largest_diameter_mm == pytest.approx(2.2 * 35.72, abs=0.03)
    assert checked(request) == request


def test_one_value_may_be_given_where_a_list_is_wanted():
    one = checked(
        replace(ASKED, wavelengths_nm=980.0, suppliers="edmund", leave_out="47319")  # type: ignore
    )
    assert one.wavelengths_nm == (980.0,)
    assert one.suppliers == ("Edmund Optics",) and one.leave_out == ("47319",)


def test_no_tolerance_at_all_may_be_asked_for():
    assert checked(replace(ASKED, focal_tolerance_percent=0.0)).focal_tolerance_percent == 0.0


def test_a_preference_needs_two_suppliers():
    one = checked(replace(ASKED, suppliers=("Thorlabs",), preferred_supplier="Thorlabs"))
    assert one.preferred_supplier is None
    with pytest.raises(ValueError, match="preferred supplier must be one of"):
        checked(replace(ASKED, suppliers=("Thorlabs",), preferred_supplier="Edmund Optics"))


@pytest.mark.parametrize(
    "change, message",
    [
        ({"focal_length_mm": 0.0}, "focal length must be more than 0"),
        ({"beam_diameter_mm": -1.0}, "beam diameter"),
        ({"field_deg": 45.0}, "field angle must be at most"),
        ({"wavelengths_nm": ()}, "at least one wavelength"),
        ({"wavelengths_nm": (980.0, 980.0)}, "each wavelength once"),
        ({"most_lenses": 4}, "numbers of lenses must be from 1 to 3"),
        ({"fewest_lenses": 3, "most_lenses": 2}, "numbers of lenses"),
        ({"suppliers": ("Zeiss",)}, "suppliers must be of"),
        ({"suppliers": ""}, "suppliers must be of"),
        ({"preferred_supplier": "Zeiss"}, "suppliers must be of"),
        ({"wavelengths_nm": (0.92, 0.98)}, "wavelengths are in nm"),
        ({"wavelengths_nm": (float("nan"),)}, "wavelength must be more than 0"),
        ({"focal_length_mm": -200.0}, "focal length must be more than 0"),
        ({"focal_tolerance_percent": 60.0}, "tolerance must be at most 20 %"),
        ({"pupil_distance_mm": -1.0}, "distance from the pupil must be 0 or more"),
        ({"designs": 0}, "number of designs"),
        ({"as_built_builds": 3}, "from 10 to 1000"),
        ({"as_built_builds": float("nan")}, "whole number"),
        ({"designs": 2.5}, "whole number"),
        ({"most_lenses": 2.5}, "whole number"),
        ({"smallest_diameter_mm": 500.0}, "smallest lens diameter is above"),
        ({"least_room_behind_mm": 400.0}, "must be less than the greatest length"),
    ],
)
def test_what_makes_no_sense_is_refused_with_the_reason(change, message):
    with pytest.raises(ValueError, match=message):
        checked(replace(ASKED, **change))
