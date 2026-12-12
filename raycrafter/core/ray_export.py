"""Write and read the Stage A rays (tissue top) as npz, csv or an OpticStudio NSC Source File.

Qt-free. The rays are the photons that escaped through the top of the tissue
(``EscapedPhotons``): ``x``, ``y`` in mm from the box centre, ``z = 0`` (the top surface; for
a photon reflected back and forth in the flat layers above before it left, the point shifted by
its extra runs there, so a straight path through the layers leaves where it did), direction
cosines ``L, M, N`` normalised, ``N > 0`` up. **The directions are in the tissue**
(``n`` = the phantom's refractive index): nothing is refracted on the way out. A Zemax Source
File placed in a medium of that index (the tissue volume) uses them as they are; a source in air
would need the rays refracted first (Snell), which this module does not do. The files do not
carry where each photon was emitted (``EscapedPhotons.origin_x_mm``): nothing downstream of a file
needs it, and the readers give a ``RayFile``, not ``EscapedPhotons``.

Formats (``write_escaped_photons``, read back with ``read_escaped_photons``):

- ``npz``: arrays ``x_mm y_mm z_mm L M N scatter_count`` plus ``metadata_json`` (a JSON string).
- ``csv``: first line ``# {json metadata}``, then a column header and one row per ray.
- ``zemax_dat``: OpticStudio's binary NSC Source File. It cannot hold ``scatter_count`` or
  metadata beyond a 100-byte description. OpticStudio recommends the suffix ``.sdf`` (``.dat`` is
  kept for old files); both are read here. Put the file in ``<data>\\Objects\\Sources\\Source Files``.

Using a ``zemax_dat`` file as an NSC Source File object (Z2 of the plan):

- **Power.** OpticStudio ignores the header's SourceFlux and RaySetFlux and normalises the per-ray
  flux to its average; the source's *Power* parameter sets the total. The file therefore loses
  the escaped fraction: set Power to ``source_power_w(escaped)`` (the escaped share of the emitted
  photons, 1 W emitted). That value is in the description string and in ``metadata`` as
  ``zemax_source_power_w`` for every format. The per-ray flux written is ``1 / emitted`` W.
- **Wavelength.** The header wavelength is not used either: a flux-only source is traced at the
  source's *Wavenumber* parameter. Set it to the phantom's wavelength.
- **Directions** are in the tissue (n = the phantom index), normalised, N > 0 up. A source placed
  in the tissue volume uses them as they are.
- **Start plane.** npz and csv rays are at ``z = 0``, the tissue top. The ``zemax_dat`` rays are
  stepped back by ``step_back_mm`` (default 1e-6 mm) along their own direction, into the tissue,
  so they start inside the volume and cross the top surface in Zemax. The step is recorded in
  ``metadata`` (``step_back_mm``).
- **Fresnel.** Stage A has already applied Fresnel and total internal reflection at the top and
  at the faces of the flat layers above it (``layers_above``: photons sent back were never
  escaped). NSC runs that use these rays must have ray splitting OFF and Use Polarization OFF, or
  those faces are applied twice. With the phantom's
  ``fresnel=True`` the rays are a Fresnel-weighted sample, so with splitting off each carries full weight.

OpticStudio Source File layout, from the OpticStudio Help, "Source File"
(https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Source_File.html).
The header is the C struct ``NSC_RAY_DATA_HEADER`` followed by ``NbrRays`` ray records::

    int Identifier;                  // 1010 (OpticStudio's own files may use 8675309)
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
type 0. OpticStudio reads only NbrRays, DimensionUnits, ray_format_type and flux_type.

Byte order (little-endian), the 4-byte ``long`` and the 208-byte header with no padding are
not in the Help page; they are confirmed by three independent implementations:
Ansys pyspeos ``ansys/speos/core/input_files/ray_file.py`` (``struct "<II100s7fI13f4I"``),
Ansys optical-automation ``rayfile_converter.py`` and J. Muschaweck's TM25RaySetTools
``ZemaxBinary.h`` (which checks ``sizeof == 208``). The Description is NUL-padded
(OpticStudio ignores it). Last check, still to do: Rob loads a file in OpticStudio (WP6 Z2).
"""

from __future__ import annotations

import dataclasses
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from raycrafter.core.scattered_collection import (
    PHOTONS,
    SEED,
    oba_z_mm,
    objective_trace,
    phantom_objective_rays,
    phantom_unavailable_reason,
    photons_per_replicate,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.tissue_scattering import Emitter, EscapedPhotons, TissuePhantom

RayFormat = Literal["npz", "csv", "zemax_dat"]
RayPlace = Literal["tissue_top", "oba"]
# The suffixes each format may be written to (numpy would add .npz to any other name).
FORMAT_SUFFIXES = {"npz": (".npz",), "csv": (".csv",), "zemax_dat": (".sdf", ".dat")}
TISSUE_DIRECTIONS = "tissue (n = phantom refractive index); N > 0 points up"

DAT_IDENTIFIER = 1010
DAT_IDENTIFIERS_READ = (1010, 8675309)
DEFAULT_STEP_BACK_MM = 1e-6
DAT_DESCRIPTION_BYTES = 100
DAT_UNITS_MM = 4
DAT_FORMAT_FLUX_ONLY = 0
DAT_FLUX_WATTS = 0
# Identifier, NbrRays, Description, 3 flux/wavelength floats, 4 angles, long, 3+3+3+4 floats, 4 ints.
DAT_HEADER_STRUCT = struct.Struct("<iI100s3f4fi13f4i")
DAT_HEADER_BYTES = 208
assert DAT_HEADER_STRUCT.size == DAT_HEADER_BYTES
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
    step_back_mm: float = DEFAULT_STEP_BACK_MM,
) -> Path:
    """Write the escaped photons' rays at the tissue top; return the path.

    ``metadata`` (seed, phantom, emitter, ...) must be JSON-serialisable; the emitted count and
    the fates, ``zemax_source_power_w`` (the Power to set on the NSC source) and, for
    ``zemax_dat``, ``step_back_mm`` are added. ``zemax_dat`` keeps only a 100-character summary.
    ``step_back_mm`` moves the ``zemax_dat`` rays back into the tissue; npz and csv stay at z = 0.
    """
    meta = dict(metadata or {})
    meta.update(
        {
            "fates": {k: int(v) for k, v in escaped.fates.items()},
            "direction_medium": TISSUE_DIRECTIONS,
        }
    )
    return _write_rays(
        _arrays(escaped), escaped.emitted, path, format, meta, wavelength_nm, step_back_mm
    )


def _write_rays(
    arrays: dict[str, np.ndarray],
    emitted: int,
    path: str | Path,
    format: RayFormat,  # noqa: A002 (the tool's argument name)
    meta: dict[str, Any],
    wavelength_nm: float,
    step_back_mm: float,
) -> Path:
    """Write rays (``_arrays``'s keys) of ``emitted`` photons; ``meta`` gains the common keys."""
    path = Path(path)
    power_w = len(arrays["x_mm"]) / emitted if emitted else 0.0
    meta.update(
        {
            "wavelength_nm": float(wavelength_nm),
            "emitted": int(emitted),
            "zemax_source_power_w": power_w,
            "units": "mm",
        }
    )
    if format == "zemax_dat":
        meta["step_back_mm"] = float(step_back_mm)
    if format == "npz":
        _write_npz(arrays, path, meta)
    elif format == "csv":
        _write_csv(arrays, path, meta)
    elif format == "zemax_dat":
        _write_dat(arrays, emitted, path, meta, wavelength_nm, step_back_mm)
    else:
        raise ValueError(f"unknown format {format!r}; use 'npz', 'csv' or 'zemax_dat'")
    return path


def export_scattered_rays(
    state: OpticalState,
    phantom: TissuePhantom,
    emitter: Emitter,
    path: str | Path,
    format: RayFormat = "npz",  # noqa: A002 (the tool's argument name)
    where: RayPlace = "tissue_top",
    photons: int = PHOTONS,
    seed: int = SEED,
) -> tuple[Path, dict[str, Any]]:
    """Run Stage A once for the design (one replicate, seed ``seed``) and write its rays;
    return the path and the metadata written (2p_tissue_phantom #15).

    ``where`` is ``"tissue_top"`` (the escaped photons, ``write_escaped_photons``; the
    metadata adds ``coverslip``, its name or None, and ``layers_above``, the flat layers Stage
    A reflected at: with no coverslip the first is the immersion or air the tissue meets) or
    ``"oba"``: the same run's rays still going after the objective's last surface
    (``scattered_collection.phantom_objective_rays``), in the medium behind the objective; x
    and y from the axis, z **from the OBA plane** (the objective's back, ``oba_z_mm``, which
    the metadata gives): in bench coordinates float32 (``zemax_dat``) could not hold the
    1e-6 mm step back. Their ``scatter_count`` is not kept there and is written as -1 (npz,
    csv). ``photons`` is rounded up to a power of two (``photons_per_replicate``). The
    emitter is at its own depth. The path and format are checked before the Monte Carlo runs.

    Raises
    ------
    ValueError
        If the phantom's light cannot be followed through the design
        (``phantom_unavailable_reason``), ``format`` or ``where`` is unknown, the path's suffix
        is not the format's (``FORMAT_SUFFIXES``), or the file cannot be written.
    """
    path = checked_path(path, format)
    if where not in ("tissue_top", "oba"):
        raise ValueError(f"unknown place {where!r}; use 'tissue_top' or 'oba'")
    reason = phantom_unavailable_reason(state, phantom)
    if reason:
        raise ValueError(reason)
    per_replicate = photons_per_replicate(photons, 1)
    meta: dict[str, Any] = {
        "seed": int(seed),
        "where": where,
        "phantom": {
            **dataclasses.asdict(phantom),
            "scattering_length_um": _finite_or_none(phantom.scattering_length_um),
            "absorption_length_um": _finite_or_none(phantom.absorption_length_um),
        },
        "emitter": dataclasses.asdict(emitter),
    }
    if where == "tissue_top":
        trace = objective_trace(state, phantom, emitter, per_replicate, seed)
        escaped = trace.escaped
        meta.update(
            {
                "fates": {key: int(value) for key, value in escaped.fates.items()},
                "direction_medium": TISSUE_DIRECTIONS,
                # What Stage A reflected at: (index, thickness mm) from the tissue up; with no
                # coverslip the first is the immersion (or air) the tissue meets directly.
                "coverslip": trace.top.window or None,
                "layers_above": [list(layer) for layer in trace.top.layers_above],
            }
        )
        arrays, emitted = _arrays(escaped), escaped.emitted
    else:
        run = phantom_objective_rays(state, phantom, emitter, per_replicate, 1, seed)[0]
        rays = run.leaving.rays
        back_z_mm = oba_z_mm(state)
        arrays = {
            "x_mm": rays["x"],
            "y_mm": rays["y"],
            "z_mm": np.asarray(rays["z"], dtype=float) - back_z_mm,
            "L": rays["L"],
            "M": rays["M"],
            "N": rays["N"],
            "scatter_count": np.full(len(rays["x"]), -1, dtype=np.int64),
        }
        emitted = run.emitted
        meta.update(
            {
                "fates": {key: int(value) for key, value in run.fates.items()},
                "direction_medium": "the medium behind the objective; N > 0 along the axis",
                "position": "after the objective's last surface; z from the OBA plane",
                "oba_z_mm": back_z_mm,
            }
        )
    try:
        path = _write_rays(
            arrays, emitted, path, format, meta, phantom.wavelength_nm, DEFAULT_STEP_BACK_MM
        )
    except OSError as error:
        raise ValueError(f"Could not write {path}: {error}") from error
    return path, meta


def checked_path(path: str | Path, format: str) -> Path:  # noqa: A002 (the tool's argument name)
    """The path to write rays of this format to (``~`` expanded), refused before any work if
    its suffix is not the format's or its folder does not exist."""
    if format not in FORMAT_SUFFIXES:
        raise ValueError(f"unknown format {format!r}; use 'npz', 'csv' or 'zemax_dat'")
    target = Path(path).expanduser()
    suffixes = FORMAT_SUFFIXES[format]
    if target.suffix.lower() not in suffixes:
        raise ValueError(
            f"A {format} file must end in {' or '.join(suffixes)}, not {target.name!r}"
        )
    if not target.parent.is_dir():
        raise ValueError(f"There is no folder {target.parent}")
    return target


def _finite_or_none(value: float) -> float | None:
    """JSON has no infinity: an infinite length is null."""
    return None if math.isinf(value) else value


def source_power_w(escaped: EscapedPhotons) -> float:
    """The Power (W) for an OpticStudio source made from these rays: the escaped share of 1 W."""
    return len(escaped.x_mm) / escaped.emitted if escaped.emitted else 0.0


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def read_escaped_photons(path: str | Path, format: RayFormat | None = None) -> RayFile:
    """Read a file written by ``write_escaped_photons`` (format from the suffix if not given)."""
    path = Path(path)
    suffixes: dict[str, RayFormat] = {
        ".npz": "npz",
        ".csv": "csv",
        ".dat": "zemax_dat",
        ".sdf": "zemax_dat",
    }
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


def _write_npz(arrays: dict[str, np.ndarray], path: Path, meta: dict) -> None:
    np.savez_compressed(
        path, metadata_json=np.array(json.dumps(meta, default=_json_default)), **arrays
    )


def _read_npz(path: Path) -> RayFile:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"]))
        return RayFile(
            **{k: data[k] for k in CSV_COLUMNS},
            flux=None,
            wavelength_nm=meta["wavelength_nm"],
            metadata=meta,
        )


def _write_csv(arrays: dict[str, np.ndarray], path: Path, meta: dict) -> None:
    table = np.column_stack([arrays[k] for k in CSV_COLUMNS])
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("# " + json.dumps(meta, default=_json_default) + "\n")
        handle.write(",".join(CSV_COLUMNS) + "\n")
        np.savetxt(handle, table, delimiter=",", fmt=["%.17g"] * 6 + ["%d"])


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
    power, emitted = meta["zemax_source_power_w"], meta["emitted"]
    seed = meta.get("seed", "?")
    if meta.get("where") == "oba":
        place = f"at OBA (z from {meta['oba_z_mm']:.6g} mm); passed {power:.4f}"
    else:
        place = f"Stage A; escaped {power:.4f}"
    text = f"RayCrafter {place} of {emitted} emitted; set Power {power:.4f} W; seed {seed}"
    return text.encode("ascii", "replace")[: DAT_DESCRIPTION_BYTES - 1]


def _write_dat(
    arrays: dict[str, np.ndarray],
    emitted: int,
    path: Path,
    meta: dict,
    wavelength_nm: float,
    step_back_mm: float,
) -> None:
    if emitted <= 0:
        raise ValueError(
            "no photons were emitted: OpticStudio cannot use a source file with no rays"
        )
    count = len(arrays["x_mm"])
    flux_each = 1.0 / emitted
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
    rays = np.empty((count, DAT_RAY_FIELDS), dtype=DAT_RAY_DTYPE)
    directions = ("L", "M", "N")
    # Start inside the tissue: back along each ray's own direction (in float64, then to float32).
    for i, (position, direction) in enumerate(
        zip(("x_mm", "y_mm", "z_mm"), directions, strict=True)
    ):
        rays[:, i] = arrays[position] - step_back_mm * arrays[direction]
    for i, key in enumerate(directions):
        rays[:, 3 + i] = arrays[key]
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
    if identifier not in DAT_IDENTIFIERS_READ:
        raise ValueError(
            f"{path.name}: identifier {identifier}, expected one of {DAT_IDENTIFIERS_READ}"
        )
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
