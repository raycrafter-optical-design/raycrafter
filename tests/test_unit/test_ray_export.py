"""Tests of the Stage A ray export (``raycrafter.core.ray_export``)."""

import math
import struct

import numpy as np
import pytest

from raycrafter.core.ray_export import (
    DAT_HEADER_BYTES,
    read_escaped_photons,
    write_escaped_photons,
)
from raycrafter.core.tissue_scattering import (
    ZINTER_2011_LS100,
    Emitter,
    EscapedPhotons,
    escaping_photons,
)

META = {"seed": 7, "phantom": "test", "refractive_index": 1.335}


def _photons() -> EscapedPhotons:
    rng = np.random.default_rng(3)
    n = 50
    v = rng.normal(size=(n, 3))
    v[:, 2] = np.abs(v[:, 2])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return EscapedPhotons(
        x_mm=rng.normal(scale=0.1, size=n),
        y_mm=rng.normal(scale=0.1, size=n),
        L=v[:, 0],
        M=v[:, 1],
        N=v[:, 2],
        scatter_count=rng.integers(0, 30, n),
        emitted=200,
        escaped_top=n,
        lost_side=10,
        lost_bottom=40,
        absorbed=100,
        event_cap=0,
    )


@pytest.mark.parametrize(
    ("fmt", "suffix"),
    [("npz", ".npz"), ("csv", ".csv"), ("zemax_dat", ".dat"), ("zemax_dat", ".sdf")],
)
def test_round_trip(tmp_path, fmt, suffix):
    photons = _photons()
    path = write_escaped_photons(photons, tmp_path / f"rays{suffix}", fmt, META, 520.0)
    back = read_escaped_photons(path)
    for name in ("x_mm", "y_mm", "L", "M", "N"):
        source = getattr(photons, name)
        np.testing.assert_allclose(getattr(back, name), source, atol=1e-6, rtol=1e-6)
    if fmt == "csv":
        np.testing.assert_array_equal(back.x_mm, photons.x_mm)
    if fmt == "zemax_dat":
        # Started 1e-6 mm back into the tissue (below the top, z < 0 since N > 0).
        np.testing.assert_allclose(back.z_mm, -1e-6 * photons.N, atol=1e-12)
        assert back.metadata["description"].startswith("RayCrafter Stage A; escaped 0.2500 of 200")
    else:
        np.testing.assert_array_equal(back.z_mm, 0.0)
        assert back.metadata["zemax_source_power_w"] == pytest.approx(0.25)
    assert back.wavelength_nm == pytest.approx(520.0, rel=1e-6)
    norm = np.sqrt(back.L**2 + back.M**2 + back.N**2)
    np.testing.assert_allclose(norm, 1.0, atol=1e-6)
    if fmt == "zemax_dat":
        assert back.scatter_count is None
        np.testing.assert_allclose(back.flux, 1 / 200, rtol=1e-6)
    else:
        np.testing.assert_array_equal(back.scatter_count, photons.scatter_count)
        assert back.metadata["seed"] == 7
        assert back.metadata["emitted"] == 200
        assert back.metadata["fates"]["lost_bottom"] == 40


def test_real_run_round_trip(tmp_path):
    escaped = escaping_photons(
        ZINTER_2011_LS100, Emitter(depth_um=100.0), 2000, layers_above=[(1.335, math.inf)], seed=1
    )
    for name in ("r.npz", "r.csv", "r.dat"):
        fmt = {"npz": "npz", "csv": "csv", "dat": "zemax_dat"}[name.split(".")[1]]
        back = read_escaped_photons(
            write_escaped_photons(escaped, tmp_path / name, fmt, META, 520.0)
        )
        assert len(back.x_mm) == escaped.escaped_top
        np.testing.assert_allclose(back.N, escaped.N, atol=1e-6)


def test_dat_header_matches_the_documentation(tmp_path):
    """Hand-assembled bytes for two rays, from the OpticStudio Help "Source File" struct."""
    photons = EscapedPhotons(
        x_mm=np.array([0.5, -1.0]),
        y_mm=np.array([0.25, 0.0]),
        L=np.array([0.0, 0.6]),
        M=np.array([0.0, 0.0]),
        N=np.array([1.0, 0.8]),
        scatter_count=np.array([0, 3]),
        emitted=8,
        escaped_top=2,
        lost_side=0,
        lost_bottom=0,
        absorbed=6,
        event_cap=0,
    )
    path = write_escaped_photons(photons, tmp_path / "two.dat", "zemax_dat", {"seed": 1}, 520.0)
    raw = path.read_bytes()
    description = b"RayCrafter Stage A; escaped 0.2500 of 8 emitted; set Power 0.2500 W; seed 1"
    expected = struct.pack("<i", 1010) + struct.pack("<I", 2)
    expected += description.ljust(100, b"\0")
    expected += struct.pack("<3f", 1.0, 0.25, 0.52)  # SourceFlux, RaySetFlux (2/8 W), um
    expected += struct.pack("<4f", 0, 0, 0, 0)  # inclination and azimuth ranges
    expected += struct.pack("<i", 4)  # DimensionUnits: MM (a 4-byte long)
    expected += struct.pack("<13f", *([0.0] * 13))  # Loc, Rot, Scale, unused1-4
    expected += struct.pack("<4i", 0, 0, 0, 0)  # flux-only, watts, reserved
    assert len(expected) == DAT_HEADER_BYTES == 208
    assert raw[:DAT_HEADER_BYTES] == expected
    eps = 1e-6  # default step back into the tissue
    rays = struct.pack("<7f", 0.5, 0.25, -eps, 0, 0, 1, 0.125)
    rays += struct.pack("<7f", -1 - 0.6 * eps, 0, -0.8 * eps, 0.6, 0, 0.8, 0.125)
    assert raw[DAT_HEADER_BYTES:] == rays
    # Independent reading of the header: Ansys pyspeos ray_file.py, "<II100s7fI13f4I".
    fields = struct.unpack("<II100s7fI13f4I", raw[:DAT_HEADER_BYTES])
    assert fields[0] == 1010
    assert fields[1] == 2
    assert fields[3:6] == pytest.approx((1.0, 0.25, 0.52))
    assert fields[10] == 4
    assert fields[-4:] == (0, 0, 0, 0)
    assert read_escaped_photons(path).metadata["description"] == description.decode()


def test_numpy_scalars_in_metadata_and_zero_emitted(tmp_path):
    photons = _photons()
    write_escaped_photons(photons, tmp_path / "m.npz", "npz", {"seed": np.int64(5)})
    assert read_escaped_photons(tmp_path / "m.npz").metadata["seed"] == 5
    none = EscapedPhotons(*(np.zeros(0),) * 5, np.zeros(0, dtype=int), 0, 0, 0, 0, 0, 0)
    write_escaped_photons(none, tmp_path / "e.csv", "csv")
    with pytest.raises(ValueError, match="no photons"):
        write_escaped_photons(none, tmp_path / "e.dat", "zemax_dat")


def test_opticstudio_own_identifier_is_read(tmp_path):
    path = write_escaped_photons(_photons(), tmp_path / "o.sdf", "zemax_dat", META, 520.0)
    raw = bytearray(path.read_bytes())
    raw[:4] = struct.pack("<i", 8675309)
    path.write_bytes(bytes(raw))
    assert len(read_escaped_photons(path).x_mm) == 50


def test_bad_inputs(tmp_path):
    with pytest.raises(ValueError, match="unknown format"):
        write_escaped_photons(_photons(), tmp_path / "x", "xyz")
    bad = tmp_path / "bad.dat"
    bad.write_bytes(b"\0" * 300)
    with pytest.raises(ValueError, match="identifier"):
        read_escaped_photons(bad)
