from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "matplotlib is required. Install with: pip install matplotlib"
    ) from exc

try:
    from shapely.geometry import MultiPolygon, Polygon, shape
    from shapely.ops import unary_union
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "shapely is required. Install with: pip install shapely"
    ) from exc


def load_feature(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features", [])
    if not features:
        raise ValueError(f"No features found in {path}")
    return features[0]


def feature_polygons(feature: dict, source_path: Path) -> list[Polygon]:
    geom = shape(feature.get("geometry", {}))
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    raise ValueError(f"Unsupported geometry type in {source_path}: {geom.geom_type}")


def feature_name(feature: dict, default: str) -> str:
    props = feature.get("properties", {})
    return str(props.get("DESIGNATOR") or default)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot KOBENHAVN CTA and subsectors from SOUTH GeoJSON files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("code_input/SOUTH"),
        help="Directory containing SOUTH GeoJSON files.",
    )
    parser.add_argument(
        "--cta-file",
        type=str,
        default="KOBENHAVN_CTA_A.geojson",
        help="CTA GeoJSON filename in input-dir.",
    )
    parser.add_argument(
        "--ua-file",
        type=str,
        default="KOBENHAVN_UA.geojson",
        help="UA GeoJSON filename in input-dir.",
    )
    parser.add_argument(
        "--uc-file",
        type=str,
        default="KOBENHAVN_UC.geojson",
        help="UC GeoJSON filename in input-dir.",
    )
    parser.add_argument(
        "--uv-file",
        type=str,
        default="KOBENHAVN_UV.geojson",
        help="UV GeoJSON filename in input-dir.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("aux_scripts/kobenhavn_cta_ua_uv_uc.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir
    cta_path = input_dir / args.cta_file
    sector_paths = {
        "UA": input_dir / args.ua_file,
        "UC": input_dir / args.uc_file,
        "UV": input_dir / args.uv_file,
    }

    if not cta_path.exists():
        raise FileNotFoundError(f"Missing CTA file: {cta_path}")
    for name, path in sector_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {name} file: {path}")

    cta_feature = load_feature(cta_path)
    cta_polys = feature_polygons(cta_feature, cta_path)

    sector_features = {
        name: load_feature(path) for name, path in sector_paths.items()
    }
    sector_polys = {
        name: feature_polygons(feature, sector_paths[name])
        for name, feature in sector_features.items()
    }

    fig, ax = plt.subplots(figsize=(11, 9))
    colors = {"UA": "#ef9a9a", "UC": "#90caf9", "UV": "#a5d6a7"}
    label_lats: list[float] = []

    for name in ("UA", "UC", "UV"):
        for i, poly in enumerate(sector_polys[name]):
            x, y = poly.exterior.xy
            label = f"KOBENHAVN CTA {name}" if i == 0 else None
            ax.fill(
                x,
                y,
                color=colors[name],
                alpha=0.45,
                edgecolor="black",
                linewidth=1.2,
                label=label,
            )

        rp = unary_union(sector_polys[name]).representative_point()
        ax.text(rp.x, rp.y, name, ha="center", va="center", fontsize=12, fontweight="bold")
        label_lats.append(rp.y)

    for i, poly in enumerate(cta_polys):
        outer_x, outer_y = poly.exterior.xy
        label = "KOBENHAVN CTA boundary" if i == 0 else None
        ax.plot(outer_x, outer_y, color="#263238", linewidth=2.0, label=label)

    ax.set_title("KOBENHAVN CTA and Subsections UA / UC / UV")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    mean_lat = sum(label_lats) / len(label_lats)
    cos_lat = max(math.cos(math.radians(mean_lat)), 1e-6)
    ax.set_aspect(1.0 / cos_lat, adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=220)
    plt.close(fig)

    print(f"CTA file: {cta_path}")
    for name in ("UA", "UC", "UV"):
        print(f"{name} file: {sector_paths[name]}")
    print(f"CTA designator: {feature_name(cta_feature, cta_path.stem)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()

