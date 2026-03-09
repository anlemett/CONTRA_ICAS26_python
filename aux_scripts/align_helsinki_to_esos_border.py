from __future__ import annotations

import argparse
import json
from pathlib import Path

from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping, shape
from shapely.ops import snap, unary_union
from shapely.validation import make_valid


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


def align_helsinki_to_esos(helsinki_geom, esos_geom, snap_tolerance: float):
    # Snap HELSINKI vertices to nearby ESOS vertices first to avoid micro-gaps/slivers.
    helsinki_snapped = snap(helsinki_geom, esos_geom, snap_tolerance)
    # Keep ESOS fixed; carve overlapping area out of HELSINKI.
    helsinki_cut = helsinki_snapped.difference(esos_geom)
    helsinki_cut = make_valid(helsinki_cut)
    helsinki_cut = polygonal_only(helsinki_cut)
    if helsinki_cut.is_empty:
        raise ValueError("Resulting HELSINKI geometry is empty after removing overlap with ESOS.")
    return helsinki_cut


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Modify HELSINKI_FIR border to follow ESOS border on overlap, "
            "without changing ESOS geometry."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("code_input/NORTH"),
        help="Directory with ESOS and HELSINKI_FIR GeoJSON files (default: code_input/NORTH).",
    )
    parser.add_argument(
        "--esos-file",
        type=str,
        default="ESOS_K1.geojson",
        help="ESOS GeoJSON filename (default: ESOS_K1.geojson).",
    )
    parser.add_argument(
        "--helsinki-file",
        type=str,
        default="HELSINKI_FIR.geojson",
        help="HELSINKI_FIR GeoJSON filename (default: HELSINKI_FIR.geojson).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("code_input/NORTH/HELSINKI_FIR_ALIGNED_TO_ESOS.geojson"),
        help="Output GeoJSON file for modified HELSINKI_FIR.",
    )
    parser.add_argument(
        "--snap-tolerance",
        type=float,
        default=1e-6,
        help="Snapping tolerance in degrees before difference (default: 1e-6).",
    )
    args = parser.parse_args()

    esos_path = args.input_dir / args.esos_file
    helsinki_path = args.input_dir / args.helsinki_file

    esos_feature = load_feature(esos_path)
    helsinki_feature = load_feature(helsinki_path)

    esos_geom = shape(esos_feature["geometry"])
    helsinki_geom = shape(helsinki_feature["geometry"])

    overlap_before = esos_geom.intersection(helsinki_geom).area
    aligned_helsinki = align_helsinki_to_esos(
        helsinki_geom=helsinki_geom,
        esos_geom=esos_geom,
        snap_tolerance=args.snap_tolerance,
    )
    overlap_after = esos_geom.intersection(aligned_helsinki).area

    out_feature = dict(helsinki_feature)
    out_feature["geometry"] = mapping(aligned_helsinki)
    out_payload = {"type": "FeatureCollection", "features": [out_feature]}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    print(f"ESOS input:      {esos_path}")
    print(f"HELSINKI input:  {helsinki_path}")
    print(f"Output written:  {args.output}")
    print(f"Overlap area before: {overlap_before:.12f}")
    print(f"Overlap area after:  {overlap_after:.12f}")
    print(
        "Touches after:       "
        f"{aligned_helsinki.touches(esos_geom)}"
    )


if __name__ == "__main__":
    main()
