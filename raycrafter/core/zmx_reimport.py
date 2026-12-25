"""Import a design's embedded ZMX file again with the current importer (Re-import Original ZMX).

A design imported from a ZMX file keeps the file's bytes (``OpticalState.imported_from``). The
importer improves from release to release, so the design can be rebuilt from those bytes.
This module does that for a state; ``OpticalModel.reimport_original_zmx`` replaces the bench
with the result as an undoable edit of the bench (the project file and named designs stay).
"""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

from raycrafter.core.state import DEFAULT_RAYS_PER_FIELD, OpticalState
from raycrafter.core.zmx_import import ZmxImport, load_zmx
from raycrafter.lenscatalog.catalog import LensCatalog

FALLBACK_NAME = "original.zmx"  # if the stored file name has no usable last component


def why_cannot_reimport(state: OpticalState) -> str | None:
    """The reason the design cannot be re-imported, or None if it can (it came from a ZMX file)."""
    source = state.imported_from
    if source is None:
        return "This design was not imported from a Zemax file, so there is no original to import."
    if source.file_format != "zmx":
        return f"The original file is not a Zemax file (it is a {source.file_format} file)."
    return None


def reimport_would_lose_edits(state: OpticalState) -> bool:
    """Whether re-importing would lose anything the user has set since the import (#544).

    Unlike ``OpticalState.modified_since_import``, which counts only what changes the path of
    the light, this counts everything a re-import replaces: coatings, names, the detector, the
    tolerances, the tissue phantom and so on. Only which field is selected and how many rays
    are drawn are left out. False for a design that was not imported.
    """
    if state.imported_from is None:
        return False

    def kept_settings(design: OpticalState) -> OpticalState:
        return replace(
            design,
            imported_from=None,
            selected_field_index=0,
            rays_per_field=DEFAULT_RAYS_PER_FIELD,
        )

    return kept_settings(state) != kept_settings(state.imported_from.imported_design)


def reimport_original_zmx(
    state: OpticalState, catalog: LensCatalog, discard_changes: bool = False
) -> ZmxImport:
    """Import the design's embedded ZMX file again with the current importer.

    The file is written, under its original name, to a temporary folder, because the importer
    reads from a path (and the file name is recorded in the new ``imported_from``).

    Parameters
    ----------
    state : OpticalState
        The design, which must carry the file it was imported from.
    catalog : LensCatalog
        The lenses the importer matches the file's lenses against.
    discard_changes : bool
        Allow this when the design has been edited since it was imported: those edits are lost.
        Any edit counts, even one that changes no optics, such as a coating
        (``reimport_would_lose_edits``).

    Returns
    -------
    ZmxImport
        The new bench (its ``imported_from`` names the current RayCrafter version) and the
        notes on what the import simplified. ``state`` is not changed.

    Raises
    ------
    ValueError
        If the design was not imported from a ZMX file, or it has been modified since and
        ``discard_changes`` is False.
    ZmxImportError
        If the importer now rejects the file.
    """
    reason = why_cannot_reimport(state)
    if reason is not None:
        raise ValueError(reason)
    assert state.imported_from is not None  # checked by why_cannot_reimport
    if reimport_would_lose_edits(state) and not discard_changes:
        raise ValueError(
            "The design has been changed since it was imported from "
            f"{state.imported_from.file_name}; re-importing would lose those changes. "
            "Pass discard_changes=true to do it anyway."
        )
    with tempfile.TemporaryDirectory(prefix="raycrafter_reimport_") as folder:
        # Only the final name component: the stored name is never trusted as a path.
        file_path = Path(folder) / (Path(state.imported_from.file_name).name or FALLBACK_NAME)
        file_path.write_bytes(state.imported_from.content())
        # The same configuration of the file as before (#524).
        return load_zmx(str(file_path), catalog, state.imported_from.configuration)
