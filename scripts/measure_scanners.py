"""Measure the scanner mirrors in the vendors' STEP files, for the scanner catalogue (#451).

Run by hand; it needs OCP (the ``cad`` extra) and the folder of vendor files, which is not in
the repository (the STEP files are 112 MB and the vendors' property):

    uv run python scripts/measure_scanners.py path/to/scanners [--data scripts/data/scanners.json]

The data file holds, per part, what a person wrote (datasheet figures, sources, notes) and, for
a part with a ``measure`` block, what this script measures. The script rewrites the measured
fields (``mirrors``, ``pivot_spacing_mm``, ``measurement_notes``) and leaves the rest.
``scripts/make_catalogs.py --scanners`` then packages the file (``raycrafter.lenscatalog.scanners``).

What is measured, for each mirror
---------------------------------
* The **turning (shaft) axis**. A galvo's motor and the clamp round its shaft are cylinders
  about one line, so the line with the most cylindrical surface (radius 1.2 mm or more) is a
  motor's axis: cylindrical faces are grouped by direction and position (``axis_clusters``)
  and the groups with the most area are the motors' axes. A dual-axis set has two groups, not
  parallel to each other. The motor's body is at one end of the axis; ``u`` points from the
  body to the mirror.
* The **mirror plate**. A face on a plane parallel to that axis, with the axis behind it
  (0 to 3 mm), eight or so edges, and a parallel face of opposite normal behind it (0.3 to
  4 mm), makes a plate (``find_mirror``). The reflecting face is the larger of the two (the
  back is smaller in every part where the two differ: bevelled or partly under the clamp). When
  the two are equal (a plain plate such as the Galvo GVS single) the choice is arbitrary and
  noted; a plate in a pair takes the face towards the other mirror.
* The **thickness** is the distance between the two planes. The **pivot depth** is the
  distance from the reflecting face to the axis.
* The **outline** is the reflecting face's outer wire (curved edges sampled to 0.05 mm), in the
  face's own axes: ``u`` along the axis, ``v = n x u`` across it, ``n`` the face's outward normal
  (so ``u x v = n``), counter-clockwise seen from the front. The origin is on the face above the
  shaft axis; along the axis it is where the beam's axis meets the face at rest: at the
  middle of the face's extent for a single mirror, and where the common perpendicular of the
  two shafts crosses the axis for a pair.
* For a **pair**, the beam between the mirrors runs along the common perpendicular of the two
  shafts. The reflecting faces are the ones that face each other; the beam before and after is
  worked out from the faces' normals. The mirror a face is at its CAD pose; its incidence
  angle there is reported (the catalogue always says 45 degrees: the pose of a unit in the CAD
  is not always its rest). ``pivot_spacing_mm`` is the distance between the two points where
  the shafts meet the common perpendicular; ``face_spacing_mm`` is that between the points on
  the faces above them (what a locked gap on the bench uses).
* **Beam order** cannot be told from a STEP file alone: light can be sent either way. A
  part's ``beam_order`` in the data file names the rule (``smaller_first`` or the mirror's
  axis index) and the script reports whether the order agrees with the second mirror being the
  larger (the physical reason for it).
* **travel_sign** (+1 or -1): which way the light runs along the face, in the face's axes: the
  sign of the light's direction's component along ``v``, projected on the face (for a pair, the
  beam between the mirrors, seen from each mirror; the same before and after a reflection). It
  says on which side of the beam the plate's shaft and motor lie, which ``core.scanner_parts``
  needs to put the outline in a bench mirror's axes (that module's docstring). Every pair
  measured has -1 for its first mirror and +1 for its second. A single mirror's cannot be told
  (the light may arrive from either side): -1, as the first mirror of every pair.
* **turn_deg**: the first mirror's is 0; the second's is the direction its light turns towards,
  in the axes carried through the first fold (the way ``PlacedMirror.turn_deg`` is defined:
  the first fold turns the beam about the axis across its plane, which carries x and y with
  it), 90 or 270 by the unit's handedness.

Everything it cannot find is written to the part's ``measurement_notes`` and printed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

DEFAULT_DATA = Path(__file__).parent / "data" / "scanners.json"
OUTLINE_DEFLECTION_MM = 0.05
MIN_SHAFT_RADIUS_MM = 1.2  # smaller cylinders are screws and pins
MIN_MIRROR_AREA_MM2 = 20.0
MAX_PIVOT_DEPTH_MM = 3.0
PLATE_THICKNESS_RANGE_MM = (0.3, 4.5)


def read_step(path: Path):
    """The whole shape in a STEP file."""
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"Cannot read {path}")
    reader.TransferRoots()
    return reader.OneShape()


def unit(vector: np.ndarray) -> np.ndarray:
    """``vector`` scaled to length 1."""
    return vector / np.linalg.norm(vector)


def collect_faces(shape) -> tuple[list[dict], list[dict]]:
    """The planar and the cylindrical faces of a shape, with the numbers the search needs."""
    planes, cylinders = [], []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        explorer.Next()
        surface = BRepAdaptor_Surface(face)
        kind = surface.GetType()
        if kind not in (GeomAbs_Plane, GeomAbs_Cylinder):
            continue
        properties = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, properties)
        centre = properties.CentreOfMass()
        centroid = np.array([centre.X(), centre.Y(), centre.Z()])
        if kind == GeomAbs_Plane:
            direction = surface.Plane().Axis().Direction()
            normal = np.array([direction.X(), direction.Y(), direction.Z()])
            if face.Orientation() == TopAbs_REVERSED:
                normal = -normal  # outward from the solid
            planes.append({"face": face, "n": normal, "c": centroid, "area": properties.Mass()})
        else:
            cylinder = surface.Cylinder()
            location, direction = cylinder.Axis().Location(), cylinder.Axis().Direction()
            cylinders.append(
                {
                    "p": np.array([location.X(), location.Y(), location.Z()]),
                    "d": np.array([direction.X(), direction.Y(), direction.Z()]),
                    "r": cylinder.Radius(),
                    "area": properties.Mass(),
                    "c": centroid,
                }
            )
    return planes, cylinders


def axis_clusters(cylinders: list[dict]) -> list[dict]:
    """Groups of cylindrical faces about one line, the largest total area first."""
    clusters: list[dict] = []
    for cylinder in cylinders:
        if cylinder["r"] < MIN_SHAFT_RADIUS_MM:
            continue
        for cluster in clusters:
            if abs(abs(cluster["d"] @ cylinder["d"]) - 1.0) < 1e-5:
                offset = cylinder["p"] - cluster["p"]
                if np.linalg.norm(offset - (offset @ cluster["d"]) * cluster["d"]) < 0.05:
                    cluster["area"] += cylinder["area"]
                    cluster["members"].append(cylinder)
                    break
        else:
            clusters.append(
                {
                    "p": cylinder["p"],
                    "d": cylinder["d"],
                    "area": cylinder["area"],
                    "members": [cylinder],
                }
            )
    return sorted(clusters, key=lambda cluster: -cluster["area"])


def outline_points(face) -> tuple[np.ndarray, int, int]:
    """The outer wire of a planar face as a closed polyline: points, edge count, curved edges."""
    wire = BRepTools.OuterWire_s(face)
    explorer = BRepTools_WireExplorer(wire, face)
    points: list[list[float]] = []
    edge_count = curved_count = 0
    while explorer.More():
        edge = explorer.Current()
        curve = BRepAdaptor_Curve(edge)
        edge_count += 1
        if curve.GetType() == GeomAbs_Line:
            vertex = BRep_Tool.Pnt_s(explorer.CurrentVertex())
            points.append([vertex.X(), vertex.Y(), vertex.Z()])
        else:
            curved_count += 1
            sampler = GCPnts_QuasiUniformDeflection(curve, OUTLINE_DEFLECTION_MM)
            edge_points = [
                [sampler.Value(i).X(), sampler.Value(i).Y(), sampler.Value(i).Z()]
                for i in range(1, sampler.NbPoints() + 1)
            ]
            if edge.Orientation() == TopAbs_REVERSED:
                edge_points.reverse()
            points.extend(edge_points[:-1])  # the next edge starts at this one's end
        explorer.Next()
    return np.array(points), edge_count, curved_count


def find_mirror(planes: list[dict], axis: dict, beside_shaft: bool = False) -> dict | None:
    """The best mirror plate on a turning axis, or None.

    Returns the front plane's entry with ``thickness_mm``, ``pivot_depth_mm`` and the back
    face's area, ``back_area``. A candidate is a face parallel to the axis with the axis
    behind it (and between its faces unless ``beside_shaft``), and a parallel face of opposite
    normal further behind (``PLATE_THICKNESS_RANGE_MM`` from it); the largest wins.
    """
    direction = axis["d"]
    # Usually the shaft runs between the plate's two faces. A plate carried to one side of its
    # shaft (``beside_shaft``: the big QS45X mirror) has both faces on one side of it.
    axis_between_faces = not beside_shaft
    # The QS45Y's plate lies further from its shaft (3.55 mm) than any other.
    max_depth = MAX_PIVOT_DEPTH_MM + (1.0 if beside_shaft else 0.0)
    best = None
    for front in planes:
        if front["area"] < MIN_MIRROR_AREA_MM2 or abs(front["n"] @ direction) > 1e-3:
            continue
        depth = (front["c"] - axis["p"]) @ front["n"]  # the axis is behind the face
        if not 0.0 < depth <= max_depth:
            continue
        for back in planes:
            if back is front or abs(back["n"] @ front["n"] + 1.0) > 1e-4:
                continue
            thickness = (front["c"] - back["c"]) @ front["n"]
            back_depth = (back["c"] - axis["p"]) @ back["n"]
            if not PLATE_THICKNESS_RANGE_MM[0] < thickness < PLATE_THICKNESS_RANGE_MM[1]:
                continue
            if (back_depth > 0.0) != axis_between_faces or back["area"] < 0.3 * front["area"]:
                continue
            across = back["c"] - front["c"]
            sideways = across - (across @ front["n"]) * front["n"]
            if np.linalg.norm(sideways) > 0.35 * math.sqrt(front["area"]):
                continue  # not behind the face
            candidate = {
                **front,
                "thickness_mm": thickness,
                "pivot_depth_mm": depth,
                "back": back,
            }
            if best is None or front["area"] > best["area"]:
                best = candidate
    if best is not None:
        best["axis_between_faces"] = axis_between_faces
        return best
    return None


def common_perpendicular(first: dict, second: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where two skew lines are nearest: the points on each and the unit vector from the first."""
    d1, d2 = first["d"], second["d"]
    cross = np.cross(d1, d2)
    direction = unit(cross)
    offset = second["p"] - first["p"]
    # Solve first.p + s d1 + t * cross = second.p + r d2 for s and r.
    matrix = np.array([d1, -d2, cross]).T
    s, r, _ = np.linalg.solve(matrix, offset)
    foot_first = first["p"] + s * d1
    foot_second = second["p"] + r * d2
    if (foot_second - foot_first) @ direction < 0:
        direction = -direction
    return foot_first, foot_second, direction


def mirror_record(
    axis: dict,
    plate: dict,
    flip: bool,
    foot: np.ndarray | None,
    notes: list[str],
    label: str,
) -> dict:
    """One mirror's measured record. ``flip`` makes the back face the reflecting one."""
    front = plate["back"] if flip else plate
    normal = front["n"]
    # The motor's body (big cylinders) is at one end of the axis; u points away from it.
    big = [m for m in axis["members"] if m["r"] >= 5.0] or axis["members"]
    motor_position = sum(m["area"] * (m["c"] @ axis["d"]) for m in big) / sum(
        m["area"] for m in big
    )
    sign = 1.0 if (front["c"] @ axis["d"]) > motor_position else -1.0
    u_axis = sign * axis["d"]
    v_axis = np.cross(normal, u_axis)
    points, edge_count, curved_count = outline_points(front["face"])
    along = (points - axis["p"]) @ u_axis
    if foot is None:
        origin_along = 0.5 * (along.min() + along.max())
    else:
        origin_along = (foot - axis["p"]) @ u_axis
    depth = plate["pivot_depth_mm"] if not flip else plate["thickness_mm"] - plate["pivot_depth_mm"]
    axis_point = axis["p"] + origin_along * u_axis
    origin = axis_point + depth * normal
    uv = np.column_stack([(points - origin) @ u_axis, (points - origin) @ v_axis])
    area = 0.5 * float(np.sum(uv[:, 0] * np.roll(uv[:, 1], -1) - np.roll(uv[:, 0], -1) * uv[:, 1]))
    if area < 0:
        uv = uv[::-1]
        area = -area
    cross = [
        (uv[(i + 1) % len(uv)] - uv[i])[0] * (uv[(i + 2) % len(uv)] - uv[(i + 1) % len(uv)])[1]
        - (uv[(i + 1) % len(uv)] - uv[i])[1] * (uv[(i + 2) % len(uv)] - uv[(i + 1) % len(uv)])[0]
        for i in range(len(uv))
    ]
    convex = all(value >= -1e-6 for value in cross)
    # How the outline was sampled is printed for whoever runs this, not kept as a note: the
    # drawer shows notes to users (Rob, 261220).
    if curved_count:
        print(f"  {label}: {curved_count} of {edge_count} edges curved, sampled to 0.05 mm")
    if len(uv) > 40:
        print(f"  {label}: outline has {len(uv)} vertices")
    return {
        "outline_vertices_mm": [[round(float(a), 3), round(float(b), 3)] for a, b in uv],
        "outline_area_mm2": round(area, 2),
        "outline_convex": convex,
        "extent_mm": [
            round(float(np.ptp(uv[:, 0])), 2),
            round(float(np.ptp(uv[:, 1])), 2),
        ],
        "thickness_mm": round(float(plate["thickness_mm"]), 3),
        "pivot_depth_mm": round(float(depth), 3),
        "back_face_area_mm2": round(float((plate if flip else plate["back"])["area"]), 2),
        "front_face_area_mm2": round(float(front["area"]), 2),
        "_normal": normal,
        "_u": u_axis,
        "_origin": origin,
        "_axis": axis,
        "_front_is_larger": front["area"] >= (plate["back"] if not flip else plate)["area"],
    }


def convex_hull(points: np.ndarray) -> np.ndarray:
    """The counter-clockwise convex hull of 2D points (Andrew's monotone chain)."""
    ordered = sorted(map(tuple, points))

    def half(sequence):
        chain: list = []
        for point in sequence:
            while (
                len(chain) >= 2
                and (
                    (chain[-1][0] - chain[-2][0]) * (point[1] - chain[-2][1])
                    - (chain[-1][1] - chain[-2][1]) * (point[0] - chain[-2][0])
                )
                <= 0
            ):
                chain.pop()
            chain.append(point)
        return chain[:-1]

    return np.array(half(ordered) + half(ordered[::-1]))


def fill_notches(part: dict) -> None:
    """Replace each mirror's outline by its convex hull (``measure.convex_hull``).

    The catalogue's outlines must be convex (``c.mirror_outline.check_polygon``). The QS45Y
    plate has a small notch where its shaft enters: the hull fills it in, on the edge by the
    shaft, where the beam never goes.
    """
    for mirror in part["mirrors"]:
        hull = convex_hull(np.array(mirror["outline_vertices_mm"]))
        x, y = hull[:, 0], hull[:, 1]
        mirror["outline_vertices_mm"] = [[round(float(a), 3), round(float(b), 3)] for a, b in hull]
        mirror["outline_area_mm2"] = round(
            0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)), 2
        )
        mirror["outline_convex"] = True


def measure_part(part: dict, folder: Path) -> list[str]:
    """Measure one part's mirrors (written into ``part``); returns what could not be found."""
    notes = _measure_part(part, folder)
    if part["measure"].get("convex_hull") and part["mirrors"]:
        fill_notches(part)
    return notes


def take_outlines_from_singles(data: dict) -> None:
    """Give a pair's mirror the outline of the single scanner named in its ``measure`` block
    (``outlines_from``: mirror index to part number), where the pair's CAD simplifies it: the
    QS20XY-AG's X mirror is a bare 20 mm disc seen at 45 degrees, where the QS20X-AG, the same
    mirror sold alone, has its real plate (Rob, 261220). Thickness, pivot depth and the pair's
    spacing stay as measured."""
    parts = {part["part_number"]: part for part in data["parts"]}
    for part in data["parts"]:
        for index, single in part.get("measure", {}).get("outlines_from", {}).items():
            source = parts[single]["mirrors"][0]
            mirror = part["mirrors"][int(index)]
            for key in ("outline_vertices_mm", "outline_area_mm2", "outline_convex", "extent_mm"):
                mirror[key] = source[key]


def _measure_part(part: dict, folder: Path) -> list[str]:
    """The measuring itself (``measure_part`` adds the optional convex hull)."""
    notes: list[str] = []
    measure = part["measure"]
    shape = read_step(folder / measure["step_file"])
    planes, cylinders = collect_faces(shape)
    clusters = [c for c in axis_clusters(cylinders) if c["area"] > 400.0]
    wanted = measure["mirror_count"]
    found = []  # (cluster, plate)
    for cluster in clusters:
        plate = find_mirror(planes, cluster, measure.get("plate_beside_shaft", False))
        if plate is not None:
            found.append((cluster, plate))
    if wanted == 2:
        # two axes that are not parallel, the two with the most cylinder area
        chosen = []
        for cluster, plate in found:
            if all(abs(abs(cluster["d"] @ other["d"]) - 1.0) > 1e-3 for other, _ in chosen):
                chosen.append((cluster, plate))
        found = chosen[:2]
    else:
        found = found[:1]
    if len(found) != wanted:
        notes.append(f"found {len(found)} of {wanted} mirrors")
        part["mirrors"] = []
        return notes

    if wanted == 1:
        cluster, plate = found[0]
        flip = False
        if plate["area"] < plate["back"]["area"]:
            flip = True
        elif abs(plate["area"] - plate["back"]["area"]) < 0.005 * plate["area"]:
            # A plain plate: both faces alike. Take the one whose normal is lexicographically
            # larger, so the choice is repeatable.
            flip = tuple(np.round(plate["n"], 6)) < tuple(np.round(plate["back"]["n"], 6))
            notes.append("reflecting face arbitrary (two equal faces); the depth is the same")
        else:
            notes.append(
                "reflecting face not told by the file: the larger of the two taken (the other "
                "is partly under the clamp or a little smaller)"
            )
        mirror = mirror_record(cluster, plate, flip, None, notes, part["part_number"])
        mirror["turn_deg"] = 0.0
        mirror["travel_sign"] = -1
        part["mirrors"] = [_public(mirror)]
        part.pop("pivot_spacing_mm", None)
        return notes

    # A pair: order by the rule, then pick faces that face each other.
    (cluster_a, plate_a), (cluster_b, plate_b) = found
    rule = measure["beam_order"]
    area_a, area_b = _extent(plate_a), _extent(plate_b)
    if rule == "smaller_first":
        first_is_a = area_a <= area_b
    elif rule == "axis_index":
        first_is_a = measure["first_axis_index"] == 0
    else:
        raise ValueError(f"unknown beam_order {rule!r}")
    if not first_is_a:
        (cluster_a, plate_a), (cluster_b, plate_b) = (cluster_b, plate_b), (cluster_a, plate_a)
    foot_a, foot_b, along_beam = common_perpendicular(cluster_a, cluster_b)
    flips = []
    for plate, direction in ((plate_a, along_beam), (plate_b, -along_beam)):
        # the reflecting face looks at the other mirror
        flips.append(plate["n"] @ direction < 0)
    mirror_a = mirror_record(
        cluster_a, plate_a, flips[0], foot_a, notes, part["part_number"] + " mirror 1"
    )
    mirror_b = mirror_record(
        cluster_b, plate_b, flips[1], foot_b, notes, part["part_number"] + " mirror 2"
    )
    beam_in = along_beam - 2.0 * (along_beam @ mirror_a["_normal"]) * mirror_a["_normal"]
    beam_out = along_beam - 2.0 * (along_beam @ mirror_b["_normal"]) * mirror_b["_normal"]
    for mirror, direction, other in (
        (mirror_a, beam_in, along_beam),
        (mirror_b, along_beam, beam_out),
    ):
        cosine = -(direction @ mirror["_normal"])
        mirror["cad_incidence_deg"] = round(math.degrees(math.acos(min(1.0, max(-1.0, cosine)))), 2)
    # Turn directions. At rest each mirror is at 45 degrees to the beam between them (the
    # catalogue says so; the CAD pose of the second mirror is often a few degrees off), so the
    # light before the first mirror and after the second are along the perpendicular to the
    # beam and that mirror's shaft, on the side the CAD pose has them.
    ideal_in = unit(np.cross(along_beam, cluster_a["d"]))
    ideal_in *= 1.0 if ideal_in @ beam_in > 0 else -1.0
    ideal_out = unit(np.cross(along_beam, cluster_b["d"]))
    ideal_out *= 1.0 if ideal_out @ beam_out > 0 else -1.0
    # Axes in front of the first mirror: z = the light, x = the way it turns (turn_deg 0).
    # The fold turns the axes about w = in x beam; just after it x' = -in and y' = w.
    w = np.cross(ideal_in, along_beam)
    turn_second = math.degrees(math.atan2(ideal_out @ w, ideal_out @ -ideal_in)) % 360.0
    mirror_a["turn_deg"] = 0.0
    mirror_b["turn_deg"] = round(turn_second, 1)
    for mirror in (mirror_a, mirror_b):
        # The beam between the mirrors, along the face (the tangent is the same for the light
        # before and after the mirror); positive along v = n x u.
        tangent = along_beam - (along_beam @ mirror["_normal"]) * mirror["_normal"]
        mirror["travel_sign"] = 1 if tangent @ np.cross(mirror["_normal"], mirror["_u"]) > 0 else -1
    part["pivot_spacing_mm"] = round(float(np.linalg.norm(foot_b - foot_a)), 3)
    part["face_spacing_mm"] = round(
        float(np.linalg.norm(mirror_b["_origin"] - mirror_a["_origin"])), 3
    )
    part["beam_geometry"] = {
        "angle_between_shaft_axes_deg": round(
            math.degrees(math.acos(abs(cluster_a["d"] @ cluster_b["d"]))), 2
        ),
        "beam_in_dot_beam_out_at_45deg": round(float(ideal_in @ ideal_out), 3),
        "second_mirror_larger": bool(_extent(plate_b) >= _extent(plate_a)),
        "first_mirror_is_step_axis_index": 0 if first_is_a else 1,
    }
    if not part["beam_geometry"]["second_mirror_larger"]:
        notes.append("the second mirror in beam order is not the larger one")
    part["mirrors"] = [_public(mirror_a), _public(mirror_b)]
    return notes


def _extent(plate: dict) -> float:
    """A plate's face area, the measure of its size."""
    return plate["area"]


def _public(mirror: dict) -> dict:
    """The mirror record without the working vectors."""
    return {key: value for key, value in mirror.items() if not key.startswith("_")}


def main() -> None:
    """Measure every part in the data file that has a ``measure`` block."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="folder with the vendors' STEP files")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="the scanner data file")
    parser.add_argument("--part", action="append", help="measure only this part (repeatable)")
    arguments = parser.parse_args()

    data = json.loads(arguments.data.read_text(encoding="utf-8"))
    for part in data["parts"]:
        if "measure" not in part or (arguments.part and part["part_number"] not in arguments.part):
            continue
        notes = measure_part(part, arguments.folder)
        part["measurement_notes"] = notes
        print(f"{part['maker']} {part['part_number']}:")
        for mirror in part["mirrors"]:
            print(
                f"  extent {mirror['extent_mm']} area {mirror['outline_area_mm2']} "
                f"vertices {len(mirror['outline_vertices_mm'])} convex {mirror['outline_convex']} "
                f"t {mirror['thickness_mm']} depth {mirror['pivot_depth_mm']}"
                f" turn {mirror.get('turn_deg')} incidence {mirror.get('cad_incidence_deg')}"
            )
        if "pivot_spacing_mm" in part:
            print(
                f"  pivot spacing {part['pivot_spacing_mm']} face spacing "
                f"{part['face_spacing_mm']} {part['beam_geometry']}"
            )
        for note in notes:
            print(f"  NOTE: {note}")
    take_outlines_from_singles(data)
    arguments.data.write_text(
        json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
