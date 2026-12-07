"""Write and read the Stage A rays (tissue top) as npz, csv or an OpticStudio NSC Source File.

Qt-free. The rays are the photons that escaped through the top of the tissue
(``EscapedPhotons``): ``x``, ``y`` in mm from the box centre, ``z = 0`` (the top surface),
direction cosines ``L, M, N`` normalised, ``N > 0`` up. **The directions are in the tissue**
(``n`` = the phantom's refractive index): nothing is refracted on the way out. A Zemax Source
File placed in a medium of that index (the tissue volume) uses them as they are; a source in air
would need the rays refracted first (Snell), which this module does not do.

Formats (``write_escaped_photons``, read back with ``read_escaped_photons``):

- ``npz``: arrays ``x_mm y_mm z_mm L M N scatter_count`` plus ``metadata_json`` (a JSON string).
- ``csv``: first line ``# {json metadata}``, then a column header and one row per ray.
- ``zemax_dat``: OpticStudio's binary NSC Source File. It cannot hold ``scatter_count`` or
  metadata beyond a 100-byte description; the flux is ``1 / emitted`` W per ray, so the file's
  total is the escaped fraction of 1 W.

OpticStudio Source File layout, from the OpticStudio Help, "Source File"
(https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Source_File.html).
The header is the C struct ``NSC_RAY_DATA_HEADER`` followed by ``NbrRays`` ray records::

    int Identifier;                  // 1010
    unsigned int NbrRays;
    char Description[100];
    float SourceFlux;                // W
    float RaySetFlux;                // W
    float Wavelength;                // micrometres, 0 if composite
    float InclinationBeg, InclinationEnd, AzimuthBeg, AzimuthEnd;   // degrees
    long DimensionUnits;             // METERS=0, IN=1, CM=2, FEET=3, MM=4
    float LocX, LocY, LocZ;
    float RotX, RotY, RotZ;          // radians
    float ScaleX, ScaleY, ScaleZ;    // unused
    float unused1..unused4;
    int ray_format_type, flux_type;  // 0 = flux only (flux_type 0 = W, 1 = lm); 2 = spectral colour
    int reserved1, reserved2;

``ray_format_type`` 0 (flux only) records are ``float x, y, z, l, m, n, flux`` (28 bytes);
type 2 (spectral colour) adds ``float wavelength`` (32 bytes, flux in W). This module writes
type 0 and puts the wavelength in the header, the most common variant.
OpticStudio reads only NbrRays, DimensionUnits, ray_format_type and flux_type.

Not verifiable from the Help page: the byte order and the size of ``long`` (it gives only
that float/int are 32-bit). Used here: little-endian (OpticStudio runs on x86 Windows) and a
4-byte ``long`` (MSVC), so the header is 208 bytes with no padding. Whether the Description
is NUL-terminated is not stated; it is written NUL-padded. The Ansys article "Converting a binary
Source File into ASCII" (which has the reading code) could not be fetched, so these two points
rest on the platform, not on a quoted source. The reader here accepts only these choices.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from raycrafter.core.tissue_scattering import EscapedPhotons

RayFormat = Literal["npz", "csv", "zemax_dat"]

DAT_IDENTIFIER = 1010
DAT_DESCRIPTION_BYTES = 100
DAT_UNITS_MM = 4
DAT_FORMAT_FLUX_ONLY = 0
DAT_FLUX_WATTS = 0
# Identifier, NbrRays, Description, 3 flux/wavelength floats, 4 angles, long, 3+3+3+4 floats, 4 ints.
DAT_HEADER_STRUCT = struct.Struct("<iI100s3f4fi13f4i")
DAT_HEADER_BYTES = 208
DAT_RAY_DTYPE = np.dtype("<f4")
DAT_RAY_FIELDS = 7  # x y z l m n flux
CSV_COLUMNS = ("x_mm", "y_mm", "z_mm", "L", "M", "N", "scatter_count")


@dataclass
class RayFile:
    """What a ray file holds. ``scatter_count`` is None for ``zemax_dat``, ``flux`` None otherwise."""

    x_mm: np.ndarray
    y_mm: np.ndarray
    z_mm: np.ndarray
    L: np.ndarray
    M: np.ndarray
    N: np.ndarray
    scatter_count: np.ndarray | None
    flux: np.ndarray | None
    wavelength_nm: float
    metadata: dict[str, Any]
    source_flux_w: float | None = None


def write_escaped_photons(
    escaped: EscapedPhotons,
    path: str | Path,
    format: RayFormat = "npz",  # noqa: A002 (the tool's argument name)
    metadata: dict[str, Any] | None = None,
    wavelength_nm: float = 0.0,
) -> Path:
    """Write the escaped photons' rays at the tissue top; return the path.

    ``metadata`` (seed, phantom, emitter, ...) must be JSON-serialisable; the emitted count and
    the fates are added. ``zemax_dat`` keeps only a 100-character summary of it.
    """
    path = Path(path)
    meta = dict(metadata or {})
    meta.update(
        {
            "wavelength_nm": float(wavelength_nm),
            "emitted": int(escaped.emitted),
            "fates": {k: int(v) for k, v in escaped.fates.items()},
            "units": "mm",
            "direction_medium": "tissue (n = phantom refractive index); N > 0 points up",
        }
    )
    if format == "npz":
        _write_npz(escaped, path, meta)
    elif format == "csv":
        _write_csv(escaped, path, meta)
    elif format == "zemax_dat":
        _write_dat(escaped, path, meta, wavelength_nm)
    else:
        raise ValueError(f"unknown format {format!r}; use 'npz', 'csv' or 'zemax_dat'")
    return path


def read_escaped_photons(path: str | Path, format: RayFormat | None = None) -> RayFile:
    """Read a file written by ``write_escaped_photons`` (format from the suffix if not given)."""
    path = Path(path)
    suffixes: dict[str, RayFormat] = {".npz": "npz", ".csv": "csv", ".dat": "zemax_dat"}
    format = format or suffixes.get(path.suffix.lower())
    if format == "npz":
        return _read_npz(path)
    if format == "csv":
        return _read_csv(path)
    if format == "zemax_dat":
        return _read_dat(path)
    raise ValueError(f"cannot tell the format of {path.name}; pass format=")


def _arrays(escaped: EscapedPhotons) -> dict[str, np.ndarray]:
    return {
        "x_mm": np.asarray(escaped.x_mm, dtype=float),
        "y_mm": np.asarray(escaped.y_mm, dtype=float),
        "z_mm": np.zeros(len(escaped.x_mm)),
        "L": np.asarray(escaped.L, dtype=float),
        "M": np.asarray(escaped.M, dtype=float),
        "N": np.asarray(escaped.N, dtype=float),
        "scatter_count": np.asarray(escaped.scatter_count, dtype=np.int64),
    }


def _write_npz(escaped: EscapedPhotons, path: Path, meta: dict) -> None:
    np.savez_compressed(path, metadata_json=np.array(json.dumps(meta)), **_arrays(escaped))


def _read_npz(path: Path) -> RayFile:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"]))
        return RayFile(
            **{k: data[k] for k in CSV_COLUMNS},
            flux=None,
            wavelength_nm=meta["wavelength_nm"],
            metadata=meta,
        )


def _write_csv(escaped: EscapedPhotons, path: Path, meta: dict) -> None:
    arrays = _arrays(escaped)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("# " + json.dumps(meta) + "\n")
        handle.write(",".join(CSV_COLUMNS) + "\n")
        rows = np.column_stack([arrays[k] for k in CSV_COLUMNS[:-1]])
        counts = arrays["scatter_count"]
        for row, count in zip(rows, counts, strict=True):
            handle.write(",".join(f"{v:.9g}" for v in row) + f",{count}\n")


def _read_csv(path: Path) -> RayFile:
    with path.open(encoding="utf-8") as handle:
        first = handle.readline()
        if not first.startswith("# "):
            raise ValueError(f"{path.name}: first line is not a '# {{json}}' metadata line")
        meta = json.loads(first[2:])
        columns = handle.readline().strip().split(",")
        if tuple(columns) != CSV_COLUMNS:
            raise ValueError(f"{path.name}: columns {columns}, expected {list(CSV_COLUMNS)}")
        table = np.loadtxt(handle, delimiter=",", ndmin=2).reshape(-1, len(CSV_COLUMNS))
    cols = {k: table[:, i] for i, k in enumerate(CSV_COLUMNS)}
    cols["scatter_count"] = cols["scatter_count"].astype(np.int64)
    return RayFile(**cols, flux=None, wavelength_nm=meta["wavelength_nm"], metadata=meta)


def dat_description(meta: dict) -> bytes:
    """A short description for the header: at most 99 ASCII bytes (the rest is NUL)."""
    seed, index = meta.get("seed", "?"), meta.get("refractive_index", "?")
    text = f"RayCrafter tissue phantom Stage A rays; seed {seed}; n {index}"
    return text.encode("ascii", "replace")[: DAT_DESCRIPTION_BYTES - 1]


def _write_dat(escaped: EscapedPhotons, path: Path, meta: dict, wavelength_nm: float) -> None:
    count = len(escaped.x_mm)
    flux_each = 1.0 / escaped.emitted
    header = DAT_HEADER_STRUCT.pack(
        DAT_IDENTIFIER,
        count,
        dat_description(meta),
        1.0,  # SourceFlux: 1 W emitted
        count * flux_each,  # RaySetFlux: what escaped
        wavelength_nm / 1000.0,
        0.0,
        0.0,
        0.0,
        0.0,  # angular ranges (unused by OpticStudio)
        DAT_UNITS_MM,
        *([0.0] * 13),  # Loc, Rot, Scale, unused1-4
        DAT_FORMAT_FLUX_ONLY,
        DAT_FLUX_WATTS,
        0,
        0,
    )
    assert len(header) == DAT_HEADER_BYTES
    rays = np.empty((count, DAT_RAY_FIELDS), dtype=DAT_RAY_DTYPE)
    arrays = _arrays(escaped)
    for i, key in enumerate(("x_mm", "y_mm", "z_mm", "L", "M", "N")):
        rays[:, i] = arrays[key]
    rays[:, 6] = flux_each
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(rays.tobytes())


def _read_dat(path: Path) -> RayFile:
    raw = path.read_bytes()
    if len(raw) < DAT_HEADER_BYTES:
        raise ValueError(f"{path.name}: shorter than the {DAT_HEADER_BYTES}-byte header")
    fields = DAT_HEADER_STRUCT.unpack_from(raw)
    identifier, count, description = fields[0], fields[1], fields[2]
    source_flux, _ray_set_flux, wavelength_um = fields[3:6]
    units, fmt, flux_type = fields[10], fields[-4], fields[-3]
    if identifier != DAT_IDENTIFIER:
        raise ValueError(f"{path.name}: identifier {identifier}, expected {DAT_IDENTIFIER}")
    if (units, fmt, flux_type) != (DAT_UNITS_MM, DAT_FORMAT_FLUX_ONLY, DAT_FLUX_WATTS):
        raise ValueError(f"{path.name}: only mm, flux-only, watts files are read here")
    body = raw[DAT_HEADER_BYTES:]
    if len(body) != count * DAT_RAY_FIELDS * 4:
        raise ValueError(f"{path.name}: {len(body)} ray bytes for {count} rays")
    rays = np.frombuffer(body, dtype=DAT_RAY_DTYPE).reshape(count, DAT_RAY_FIELDS).astype(float)
    text = description.split(b"\0", 1)[0].decode("ascii", "replace")
    return RayFile(
        **{k: rays[:, i] for i, k in enumerate(CSV_COLUMNS[:6])},
        scatter_count=None,
        flux=rays[:, 6],
        wavelength_nm=wavelength_um * 1000.0,
        metadata={"description": text},
        source_flux_w=source_flux,
    )
