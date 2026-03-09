from __future__ import annotations

import argparse
import json
from pathlib import Path

from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping, shape
from shapely.ops import polygonize, snap, unary_union
from shapely.validation import make_valid


DEFAULT_TARGETS = ("EF_ACC_SECT_G", "EF_ACC_SECT_H", "EF_ACC_SECT_J", "EF_ACC_SECT_V")


def load_feature(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features", [])
    if not features:
        raise ValueError(f"No features found in {path}")
    return features[0]


def polygonal_only(geom):
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon))]
        if not polys:
            return GeometryCollection()
        return unary_union(polys)
    return GeometryCollection()


def align_sector_to_esos(sector_geom, esos_geom, snap_tolerance: float):
    # Snap sector vertices to ESOS border first, then cut overlap.
    sector_snapped = snap(sector_geom, esos_geom, snap_tolerance)
    sector_cut = sector_snapped.difference(esos_geom)
    sector_cut = make_valid(sector_cut)
    sector_cut = polygonal_only(sector_cut)
    if sector_cut.is_empty:
        raise ValueError("Resulting sector geometry is empty after removing overlap with ESOS.")
    return sector_cut


def fill_enclosed_gaps_for_h(
    esos_geom,
    h_geom,
    neighbor_geoms: list,
    max_gap_area: float,
):
    boundaries = [esos_geom.boundary, h_geom.boundary] + [g.boundary for g in neighbor_geoms]
    faces = list(polygonize(unary_union(boundaries)))
    if not faces:
        return h_geom, 0

    cover_geoms = [esos_geom, h_geom] + neighbor_geoms
    to_add = []
    for face in faces:
        if face.area <= 0:
            continue
        covered = any(face.relate_pattern(g, "T********") for g in cover_geoms)
        if covered:
            continue
        if face.area > max_gap_area:
            continue
        if not face.touches(esos_geom):
            continue
        if not face.touches(h_geom):
            continue
        to_add.append(face)

    if not to_add:
        return h_geom, 0

    merged = unary_union([h_geom] + to_add)
    merged = polygonal_only(make_valid(merged))
    return merged, len(to_add)


def align_j_north_to_cta15(
    j_geom,
    cta15_geom,
):
    # Replace J northern cap with the corresponding CTA15 arc.
    if not isinstance(j_geom, Polygon):
        return j_geom, False
    if not isinstance(cta15_geom, Polygon):
        return j_geom, False

    j_ring = list(j_geom.exterior.coords)[:-1]
    cta_ring = list(cta15_geom.exterior.coords)[:-1]
    if len(j_ring) < 4 or len(cta_ring) < 4:
        return j_geom, False

    max_lat = max(y for _, y in j_ring)
    edge_idx = None
    edge_span = -1.0
    n = len(j_ring)
    for i in range(n):
        a = j_ring[i]
        b = j_ring[(i + 1) % n]
        if a[1] < max_lat - 0.2 or b[1] < max_lat - 0.2:
            continue
        span = abs(b[0] - a[0])
        if span > edge_span:
            edge_span = span
            edge_idx = i
    if edge_idx is None:
        return j_geom, False

    a = j_ring[edge_idx]
    b = j_ring[(edge_idx + 1) % n]

    def nearest_idx(pt):
        best_i = 0
        best_d = float("inf")
        for i, q in enumerate(cta_ring):
            d = (q[0] - pt[0]) ** 2 + (q[1] - pt[1]) ** 2
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    ia = nearest_idx(a)
    ib = nearest_idx(b)
    if ia == ib:
        return j_geom, False

    m = len(cta_ring)
    fwd = []
    i = ia
    while True:
        fwd.append(cta_ring[i])
        if i == ib:
            break
        i = (i + 1) % m
    bwd = []
    i = ia
    while True:
        bwd.append(cta_ring[i])
        if i == ib:
            break
        i = (i - 1) % m

    def polyline_len(points):
        total = 0.0
        for k in range(1, len(points)):
            dx = points[k][0] - points[k - 1][0]
            dy = points[k][1] - points[k - 1][1]
            total += (dx * dx + dy * dy) ** 0.5
        return total

    cta_arc = fwd if polyline_len(fwd) <= polyline_len(bwd) else bwd
    arc_inner = cta_arc[1:-1]

    new_ring = []
    for i in range(n):
        new_ring.append(j_ring[i])
        if i == edge_idx:
            new_ring.extend(arc_inner)

    patched = make_valid(Polygon(new_ring))
    patched = polygonal_only(patched)
    if patched.is_empty or not isinstance(patched, Polygon):
        return j_geom, False
    return patched, True


def fill_small_j_gaps_against_cta15(
    j_geom,
    cta15_geom,
    cover_geoms: list,
    max_gap_area: float,
):
    if not isinstance(j_geom, Polygon):
        return j_geom, 0
    if not isinstance(cta15_geom, Polygon):
        return j_geom, 0

    minx, miny, maxx, maxy = j_geom.bounds
    # Limit search to the west-north pocket near J/CTA15 contact.
    from shapely.geometry import box

    search_region = box(20.6, 68.95, 21.3, 69.15)
    occupied = unary_union([j_geom, cta15_geom] + cover_geoms)
    empty = make_valid(search_region.difference(occupied))
    if empty.is_empty:
        return j_geom, 0

    if isinstance(empty, Polygon):
        parts = [empty]
    elif isinstance(empty, MultiPolygon):
        parts = list(empty.geoms)
    elif isinstance(empty, GeometryCollection):
        parts = [g for g in empty.geoms if isinstance(g, Polygon)]
    else:
        parts = []
    to_add = []
    for part in parts:
        if not isinstance(part, Polygon):
            continue
        if part.area <= 0 or part.area > max_gap_area:
            continue
        if not part.touches(j_geom):
            continue
        if not part.touches(cta15_geom):
            continue
        to_add.append(part)

    if not to_add:
        return j_geom, 0

    merged = unary_union([j_geom] + to_add)
    merged = polygonal_only(make_valid(merged))
    if merged.is_empty or not isinstance(merged, (Polygon, MultiPolygon)):
        return j_geom, 0
    return merged, len(to_add)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Align selected sector borders to ESOS border by removing overlap with ESOS, "
            "without changing ESOS geometry."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("code_input/NORTH"),
        help="Directory containing sector GeoJSON files (default: code_input/NORTH).",
    )
    parser.add_argument(
        "--esos-file",
        type=str,
        default="ESOS_K1.geojson",
        help="ESOS GeoJSON filename (default: ESOS_K1.geojson).",
    )
    parser.add_argument(
        "--sectors",
        type=str,
        default=",".join(DEFAULT_TARGETS),
        help="Comma-separated sector names to align (without .geojson).",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_ALIGNED_TO_ESOS",
        help="Suffix appended to output filenames (default: _ALIGNED_TO_ESOS).",
    )
    parser.add_argument(
        "--snap-tolerance",
        type=float,
        default=1e-6,
        help="Snapping tolerance in degrees before difference (default: 1e-6).",
    )
    parser.add_argument(
        "--max-gap-area",
        type=float,
        default=0.5,
        help="Max enclosed gap area (deg^2) to assign to H pockets (default: 0.5).",
    )
    parser.add_argument(
        "--cta-file",
        type=Path,
        default=Path("code_input/norway_requests/norway_cta_from_requests.geojson"),
        help="CTA GeoJSON file used for J north-border alignment (default: code_input/norway_requests/norway_cta_from_requests.geojson).",
    )
    args = parser.parse_args()

    esos_path = args.input_dir / args.esos_file
    esos_feature = load_feature(esos_path)
    esos_geom = shape(esos_feature["geometry"])

    targets = [t.strip().upper() for t in args.sectors.split(",") if t.strip()]
    if not targets:
        raise ValueError("No target sectors provided in --sectors.")

    print(f"ESOS fixed geometry: {esos_path}")

    # Pass 1: align all targets to ESOS (overlap removal + snapping).
    aligned_map: dict[str, object] = {}
    feature_map: dict[str, dict] = {}
    overlap_before_map: dict[str, float] = {}
    for sector_name in targets:
        input_path = args.input_dir / f"{sector_name}.geojson"
        feature = load_feature(input_path)
        sector_geom = shape(feature["geometry"])

        overlap_before = esos_geom.intersection(sector_geom).area
        aligned_geom = align_sector_to_esos(
            sector_geom=sector_geom,
            esos_geom=esos_geom,
            snap_tolerance=args.snap_tolerance,
        )
        aligned_map[sector_name] = aligned_geom
        feature_map[sector_name] = feature
        overlap_before_map[sector_name] = overlap_before

    # Pass 2: apply H-specific enclosed-gap fill using aligned neighbors.
    filled_count_h = 0
    if "EF_ACC_SECT_H" in aligned_map:
        neighbors = [g for n, g in aligned_map.items() if n != "EF_ACC_SECT_H"]
        aligned_h, filled_count_h = fill_enclosed_gaps_for_h(
            esos_geom=esos_geom,
            h_geom=aligned_map["EF_ACC_SECT_H"],
            neighbor_geoms=neighbors,
            max_gap_area=args.max_gap_area,
        )
        aligned_map["EF_ACC_SECT_H"] = aligned_h

    # Pass 2b: apply J-specific north-border alignment to CTA15.
    j_patched = False
    if "EF_ACC_SECT_J" in aligned_map and args.cta_file.exists():
        try:
            cta_payload = json.loads(args.cta_file.read_text(encoding="utf-8"))
            cta_features = cta_payload.get("features", [])
            cta15 = None
            for feat in cta_features:
                name = str(feat.get("properties", {}).get("name", "")).upper()
                if name == "POLARIS CTA 15":
                    cta15 = shape(feat["geometry"])
                    break
            if cta15 is not None:
                patched_j, j_patched = align_j_north_to_cta15(aligned_map["EF_ACC_SECT_J"], cta15)
                aligned_map["EF_ACC_SECT_J"] = patched_j
        except Exception:
            j_patched = False

    # Pass 3: write outputs + reporting.
    for sector_name in targets:
        input_path = args.input_dir / f"{sector_name}.geojson"
        output_path = args.input_dir / f"{sector_name}{args.suffix}.geojson"
        aligned_geom = aligned_map[sector_name]
        overlap_before = overlap_before_map[sector_name]
        overlap_after = esos_geom.intersection(aligned_geom).area

        out_feature = dict(feature_map[sector_name])
        out_feature["geometry"] = mapping(aligned_geom)
        out_payload = {"type": "FeatureCollection", "features": [out_feature]}
        output_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

        print(f"\nSector: {sector_name}")
        print(f"Input:  {input_path}")
        print(f"Output: {output_path}")
        print(f"Overlap before: {overlap_before:.12f}")
        print(f"Overlap after:  {overlap_after:.12f}")
        print(f"Touches ESOS:    {aligned_geom.touches(esos_geom)}")
        if sector_name == "EF_ACC_SECT_H":
            print(f"Gaps filled:     {filled_count_h}")
        if sector_name == "EF_ACC_SECT_J":
            print(f"North patched:   {j_patched}")


if __name__ == "__main__":
    main()
