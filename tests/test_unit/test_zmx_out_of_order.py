"""Flat dummy surfaces in air that a file puts out of order along the path are left out (#151).

The files are invented (the helpers of ``test_zmx_unfold``): a null coordinate break makes
the import unfold them, and a dummy aperture sits inside a glass singlet, reached by a step
backwards as Zemax allows. Each is checked against the same file written without the dummy.
"""

import pytest

from raycrafter.core.state import PlacedLens
from tests.test_unit.test_zmx_unfold import BK7, coordbrk, fold, load, plain, refusal, zmx_text

PORT = "CLAP 0 15 0"  # a mount's port: a round aperture of radius 15 mm
SINGLET = [plain(4, 0.02, BK7), plain(30, -0.02)]  # a biconvex glass singlet, 30 mm in air behind
IDEAL_LENS = "  TYPE PARAXIAL\n  CURV 0.0\n  PARM 1 40.0\n  PARM 2 1\n  DISZ 40"


def singlet_file(middle: list[str], gap_mm: float = 10.0) -> str:
    """Object, stop, a null break (so the file is unfolded) ``gap_mm`` in front of ``middle``,
    an ideal lens, image."""
    head = [plain("INFINITY"), plain(10, 0.0, "STOP"), coordbrk(disz=gap_mm)]
    return zmx_text([*head, *middle, IDEAL_LENS, plain(0)])


def lens_z(loaded) -> list[float]:
    return [element.z for element in loaded.state.elements if isinstance(element, PlacedLens)]


def test_a_dummy_that_steps_back_into_the_next_lens_is_left_out(tmp_path):
    with_dummy = singlet_file([plain(-1.5, 0.0, PORT, "COMM port"), *SINGLET])
    without = singlet_file(SINGLET, gap_mm=8.5)
    loaded = load(tmp_path, with_dummy)
    (note,) = [note for note in loaded.notes if "out of order" in note]
    assert 'Surface 3 ("port")' in note and "1.5 mm out of order with surface 4" in note
    assert "circular aperture (radius 15 mm)" in note
    assert lens_z(loaded) == pytest.approx(lens_z(load(tmp_path, without, name="plain.zmx")))


def test_a_dummy_that_a_lens_steps_back_to_is_left_out(tmp_path):
    with_dummy = singlet_file([plain(4, 0.02, BK7), plain(-2.0, -0.02), plain(32, 0.0, PORT)])
    without = singlet_file([plain(4, 0.02, BK7), plain(30, -0.02)])
    loaded = load(tmp_path, with_dummy)
    (note,) = [note for note in loaded.notes if "out of order" in note]
    assert "Surface 5" in note and "2 mm out of order with surface 4" in note
    assert lens_z(loaded) == pytest.approx(lens_z(load(tmp_path, without, name="plain.zmx")))
    assert loaded.state.image_z == pytest.approx(
        load(tmp_path, without, name="plain2.zmx").state.image_z
    )


def test_a_dummy_cannot_step_back_past_a_fold_mirror_in_front(tmp_path):
    """The dummy's step back is checked against the fold's distance to it, not only the stop's."""
    blocks = [
        plain("INFINITY"),
        plain(20, 0.0, "STOP"),
        *fold(45.0, 0.0, -10.0),
        plain(12.0, 0.0, PORT),  # 12 mm back along the path (one mirror passed), past the fold
        plain(-4, -0.02, BK7),
        plain(-30, 0.02),
        plain(0),
    ]
    assert "Surface 5 has a thickness of 12 mm" in refusal(tmp_path, zmx_text(blocks))


@pytest.mark.parametrize(
    ("middle", "surface"),
    [
        # a lens steps back to another lens, not to a dummy
        ([plain(4, 0.02, BK7), plain(-2.0, -0.02), plain(3, 0.03, BK7), plain(30, -0.03)], 4),
        # the dummy holds an obscuration, which leaving it out would lose
        ([plain(-1.5, 0.0, PORT, "OBSC 0 2 0"), *SINGLET], 3),
        # stepping back past the surface in front (the stop, 20 mm before it)
        ([plain(-25.0, 0.0, PORT), *SINGLET], 3),
    ],
)
def test_other_backward_steps_are_refused_as_before(tmp_path, middle, surface):
    message = refusal(tmp_path, singlet_file(middle))
    assert f"Surface {surface} has a thickness of" in message
    assert "would put the next surface behind it" in message
