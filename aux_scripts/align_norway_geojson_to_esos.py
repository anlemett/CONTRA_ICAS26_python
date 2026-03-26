from __future__ import annotations

import argparse
import json
from pathlib import Path

from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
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


def load_esos_union(esos_dir: Path) -> object:
    esos_patterns = ("ESOS*.geojson", "Silver*.geojson")
    esos_files = sorted(p for pattern in esos_patterns for p in esos_dir.glob(pattern))
    if not esos_files:
        raise ValueError(f"No ESOS/Silver files found in {esos_dir}")
    geoms = []
    for p in esos_files:
        feat = load_feature(p)
        geoms.append(make_valid(shape(feat["geometry"])))
    return unary_union(geoms)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clip Norway sector GeoJSON files by ESOS sectors (Norway = Norway \\ ESOS)."
    )
    parser.add_argument(
        "--norway-dir",
        type=Path,
        default=Path("code_input/norway_preview"),
        help="Directory with Norway sector GeoJSON files.",
    )
    parser.add_argument(
        "--esos-dir",
        type=Path,
        default=Path("code_input/NORTH"),
        help="Directory with ESOS*.geojson and Silver*.geojson files.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite original Norway files.",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_ALIGNED_TO_ESOS",
        help="Suffix for output filenames when not using --in-place.",
    )
    args = parser.parse_args()

    norway_files = sorted(args.norway_dir.glob("*.geojson"))
    if not norway_files:
        raise ValueError(f"No Norway GeoJSON files found in {args.norway_dir}")

    esos_union = make_valid(load_esos_union(args.esos_dir))

    written = 0
    skipped_empty = 0
    for path in norway_files:
        feature = load_feature(path)
        geom = make_valid(shape(feature["geometry"]))
        clipped = make_valid(geom.difference(esos_union))
        clipped = polygonal_only(clipped)

        if clipped.is_empty:
            skipped_empty += 1
            continue

        out_feature = dict(feature)
        out_feature["geometry"] = mapping(clipped)
        props = dict(out_feature.get("properties", {}))
        props["ALIGNED_TO_ESOS"] = True
        out_feature["properties"] = props
        payload = {"type": "FeatureCollection", "features": [out_feature]}

        if args.in_place:
            out_path = path
        else:
            out_path = path.with_name(f"{path.stem}{args.suffix}.geojson")
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        written += 1

    print(f"Processed Norway files: {len(norway_files)}")
    print(f"Written files: {written}")
    print(f"Skipped empty after clipping: {skipped_empty}")
    print(f"In-place: {args.in_place}")


if __name__ == "__main__":
    main()


