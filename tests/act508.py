"""The one-lens bench that many physics checks are made on: a single ACT508-200-A.

``OpticalModel()`` and ``Bench()`` start with the packaged default design (an ACT508-200-A too,
but at z = 71 mm with three 25 mm beams and the image plane at its focus). A check about this
lens in particular, and not about the default design, builds it explicitly with these: the lens
at z = 100 mm on an empty bench, with its one default field (a 10 mm collimated beam), the image
plane where the bench puts it, as ``OpticalModel()`` started before the default design.
"""

from raycrafter import Bench
from raycrafter.core.model import DEFAULT_LENS_PART, OpticalModel
from raycrafter.lenscatalog import thorlabs


def act508_model(catalog=None) -> OpticalModel:
    """An empty bench with one ACT508-200-A at z = 100 mm (not autofocused)."""
    model = OpticalModel(catalog, empty=True)
    model.add_lens(DEFAULT_LENS_PART, thorlabs.VENDOR_NAME)
    model.mark_saved()
    model.clear_undo_history()
    return model


def act508_bench() -> Bench:
    """A ``Bench`` with one ACT508-200-A at z = 100 mm (not autofocused)."""
    bench = Bench(empty=True)
    bench.add_lens(DEFAULT_LENS_PART, vendor=thorlabs.VENDOR_NAME)
    return bench
