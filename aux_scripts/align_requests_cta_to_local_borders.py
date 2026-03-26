from __future__ import annotations

import argparse
import json
from pathlib import Path

from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
from shapely.validation import make_valid


def polygonal_only(geom):
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon))]
        if not polys:
            return GeometryCollection()
        return unary_union(polys)
    return GeometryCollection()


def load_first_feature(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        features = payload.get("features", [])
        if not features:
            return None
        return features[0]
    except Exception:
        return None


def load_mask_union(north_dir: Path, south_dir: Path, include_south: bool, include_helsinki: bool) -> object:
    files: list[Path] = []

    # ESOS and Finnish ACC sectors (prefer aligned versions when present).
    for pattern in ("ESOS*.geojson", "Silver*.geojson"):
        files.extend(sorted(north_dir.glob(pattern)))
    aligned_ef = sorted(north_dir.glob("EF_ACC_SECT_*_ALIGNED_TO_ESOS.geojson"))
    if aligned_ef:
        files.extend(aligned_ef)
    else:
        files.extend(sorted(north_dir.glob("EF_ACC_SECT_*.geojson")))
    if include_helsinki:
        hel = sorted(north_dir.glob("HELSINKI_FIR_ALIGNED_TO_ESOS.geojson"))
        if not hel:
            hel = sorted(north_dir.glob("HELSINKI_FIR.geojson"))
        files.extend(hel)

    if include_south:
        files.extend(sorted(south_dir.glob("ESMM*.geojson")))

    geoms = []
    for p in files:
        feat = load_first_feature(p)
        if not feat:
            continue
        try:
            geoms.append(make_valid(shape(feat["geometry"])))
        except Exception:
            continue
    if not geoms:
        raise ValueError("No mask geometries found from local sector files.")
    return make_valid(unary_union(geoms))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Align request-based Norway CTA GeoJSON to local sector borders by clipping overlaps."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("code_input/norway_requests/norway_cta_from_requests.geojson"),
        help="Input GeoJSON FeatureCollection of Norway CTA airspaces.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("code_input/norway_requests/norway_cta_from_requests_aligned.geojson"),
        help="Output aligned GeoJSON FeatureCollection.",
    )
    parser.add_argument(
        "--north-dir",
        type=Path,
        default=Path("code_input/NORTH"),
        help="Directory with local NORTH sectors (ESOS/Silver/EF_ACC).",
    )
    parser.add_argument(
        "--south-dir",
        type=Path,
        default=Path("code_input/SOUTH"),
        help="Directory with local SOUTH sectors (ESMM).",
    )
    parser.add_argument(
        "--include-south",
        action="store_true",
        help="Also clip by SOUTH ESMM sectors.",
    )
    parser.add_argument(
        "--include-helsinki",
        action="store_true",
        help="Also include HELSINKI_FIR in clipping mask.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Missing input: {args.input}")

    src = json.loads(args.input.read_text(encoding="utf-8"))
    features = src.get("features", [])
    if not features:
        raise ValueError(f"No features in input: {args.input}")

    mask_union = load_mask_union(
        north_dir=args.north_dir,
        south_dir=args.south_dir,
        include_south=args.include_south,
        include_helsinki=args.include_helsinki,
    )

    out_features: list[dict] = []
    emptied = 0
    for feat in features:
        try:
            geom = make_valid(shape(feat["geometry"]))
            clipped = polygonal_only(make_valid(geom.difference(mask_union)))
        except Exception:
            continue

        if clipped.is_empty:
            emptied += 1
            continue

        out_feat = dict(feat)
        props = dict(out_feat.get("properties", {}))
        props["ALIGNED_TO_LOCAL_BORDERS"] = True
        out_feat["properties"] = props
        out_feat["geometry"] = mapping(clipped)
        out_features.append(out_feat)

    payload = {"type": "FeatureCollection", "features": out_features}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Input features: {len(features)}")
    print(f"Output features: {len(out_features)}")
    print(f"Emptied by clipping: {emptied}")
    print(f"Include SOUTH: {args.include_south}")
    print(f"Include HELSINKI: {args.include_helsinki}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()



