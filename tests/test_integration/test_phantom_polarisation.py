"""The light a tissue phantom's detector gets, through polarising parts (#592)."""

import pytest

from raycrafter import Bench


def test_a_plate_in_front_of_a_polarising_cube_sets_what_the_detector_gets() -> None:
    """Turned by 30 degrees, a half-wave plate turns the light by 60: the cube lets a quarter of it
    straight on, and every place behind the cube gets that share of what it got."""
    bench = Bench(empty=True)
    bench.set_finite_object(True)
    bench.set_source_polarisation("linear", 90.0)
    bench.add_objective(20.0, 0.5)
    bench.set_tissue_phantom("NON_SCATTERING")
    plate = bench.add_polarisation_plate("half_wave_plate", axis_deg=0.0)
    bench.add_beam_splitter_cube(kind="polarising", p_transmitted=1.0, s_turned=1.0)
    bench.add_lens("AC254-050-A")
    bench.autofocus()
    bench.set_detector(diameter_mm=10.0)

    def with_losses() -> dict[str, float]:
        result = bench.scattered_collection(photons=20000, replicates=2)
        assert not result.unavailable_reason
        return {place.place: place.with_losses.of_oba for place in result.depths[0].places}

    before = with_losses()
    bench.set_polarisation_plate(plate.index, axis_deg=30.0)
    after = with_losses()
    assert before["detector"] > 0.5
    assert after["detector"] / before["detector"] == pytest.approx(0.25, rel=1e-6)
    in_front = next(name for name in before if "wave plate" in name)
    assert after[in_front] == pytest.approx(before[in_front])
