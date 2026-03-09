# GeoJSON inputs used by this script:
# - code_input/SOUTH/ESMM31.geojson
# - code_input/SOUTH/ESMM41.geojson
# - code_input/SOUTH/ESMM53.geojson
# - code_input/SOUTH/ESMM54.geojson
# - code_input/SOUTH/ESMM61.geojson
# - code_input/SOUTH/ESMM91.geojson
# - code_input/SOUTH/ESMMW1.geojson
# - code_input/SOUTH/KOBENHAVN_UA.geojson
# - code_input/SOUTH/KOBENHAVN_UC.geojson
# - code_input/SOUTH/KOBENHAVN_UV.geojson
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon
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


PREFIXES = ("ESMM", "KOBENHAVN")
KOBENHAVN_SUBSECTOR_FILES = {
    "UA": "KOBENHAVN_UA.geojson",
    "UC": "KOBENHAVN_UC.geojson",
    "UV": "KOBENHAVN_UV.geojson",
}
KOBENHAVN_SUBSECTOR_COLORS = {"UA": "#ef9a9a", "UC": "#90caf9", "UV": "#a5d6a7"}
BORDER_WIDTH = 1.2


def load_feature(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features", [])
    if not features:
        raise ValueError(f"No features found in {path}")
    return features[0]


def sector_name(path: Path, feature: dict) -> str:
    props = feature.get("properties", {})
    return str(props.get("DESIGNATOR") or path.stem)


def matches_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
    upper = name.upper()
    return any(upper.startswith(p) for p in prefixes)


def feature_to_patches(feature: dict) -> list[MplPolygon]:
    geom = feature.get("geometry", {})
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    patches: list[MplPolygon] = []

    if gtype == "Polygon":
        if coords:
            patches.append(MplPolygon(coords[0], closed=True))
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly:
                patches.append(MplPolygon(poly[0], closed=True))
    return patches


def feature_outer_rings(feature: dict) -> list[list[list[float]]]:
    geom = feature.get("geometry", {})
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    rings: list[list[list[float]]] = []

    if gtype == "Polygon":
        if coords:
            rings.append(coords[0])
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly:
                rings.append(poly[0])
    return rings


def feature_polygons(feature: dict, source_path: Path) -> list[Polygon]:
    geom = shape(feature.get("geometry", {}))
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    raise ValueError(f"Unsupported geometry type in {source_path}: {geom.geom_type}")


def plot_kobenhavn_subsectors_if_available(
    input_dir: Path,
    ax: plt.Axes,
    label_lats: list[float],
) -> int:
    sector_paths = {
        name: input_dir / filename for name, filename in KOBENHAVN_SUBSECTOR_FILES.items()
    }

    if not all(path.exists() for path in sector_paths.values()):
        return 0

    for name in ("UA", "UC", "UV"):
        feature = load_feature(sector_paths[name])
        polygons = feature_polygons(feature, sector_paths[name])

        for i, poly in enumerate(polygons):
            x, y = poly.exterior.xy
            label = f"KOBENHAVN CTA {name}" if i == 0 else None
            ax.fill(
                x,
                y,
                color=KOBENHAVN_SUBSECTOR_COLORS[name],
                alpha=0.45,
                edgecolor="black",
                linewidth=BORDER_WIDTH,
                label=label,
                zorder=2,
            )

        rp = unary_union(polygons).representative_point()
        ax.text(rp.x, rp.y, name, ha="center", va="center", fontsize=12, fontweight="bold")
        label_lats.append(rp.y)

    return 3


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot SOUTH sectors"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("code_input/SOUTH"),
        help="Directory containing SOUTH sector GeoJSON files (default: code_input/SOUTH).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("aux_scripts/sectors_south.png"),
        help="Output image path (default: aux_scripts/sectors_south.png).",
    )
    args = parser.parse_args()

    files = sorted(args.input_dir.glob("*.geojson"))
    if not files:
        raise ValueError(f"No GeoJSON files found in {args.input_dir}")

    fig, ax = plt.subplots(figsize=(12, 10))
    cmap = plt.get_cmap("tab20")
    plotted = 0
    label_lats: list[float] = []

    # Use dedicated rendering for KOBENHAVN CTA subsectors when files exist.
    plotted += plot_kobenhavn_subsectors_if_available(args.input_dir, ax, label_lats)

    skip_names = {
        "KOBENHAVN_CTA_A.geojson",
        *KOBENHAVN_SUBSECTOR_FILES.values(),
    }

    for i, path in enumerate(files):
        if path.name in skip_names:
            continue

        feature = load_feature(path)
        name = sector_name(path, feature)
        if not matches_prefix(name, PREFIXES) and not matches_prefix(path.stem, PREFIXES):
            continue

        patches = feature_to_patches(feature)
        if not patches:
            continue

        color = cmap(i % 20)
        pc = PatchCollection(
            patches,
            facecolor=color,
            edgecolor="none",
            alpha=0.35,
            label=name,
            zorder=1,
        )
        ax.add_collection(pc)

        # Draw boundaries explicitly so sector outlines are always visible.
        for ring in feature_outer_rings(feature):
            xs = [pt[0] for pt in ring]
            ys = [pt[1] for pt in ring]
            ax.plot(xs, ys, color="black", linewidth=BORDER_WIDTH, zorder=3)

        # Label at simple ring centroid average (good enough for quick overview).
        ring = patches[0].get_xy()
        lon = float(ring[:, 0].mean())
        lat = float(ring[:, 1].mean())
        label_lats.append(lat)
        ax.text(lon, lat, name, fontsize=8, ha="center", va="center")
        plotted += 1

    if plotted == 0:
        raise ValueError("No matching sectors found for prefixes ESMM, KOBENHAVN.")

    ax.set_title("SOUTH Sectors")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    # Geographic aspect correction for lon/lat degrees:
    # 1 degree longitude ~= cos(latitude) * 1 degree latitude.
    mean_lat = sum(label_lats) / len(label_lats)
    cos_lat = max(math.cos(math.radians(mean_lat)), 1e-6)
    ax.set_aspect(1.0 / cos_lat, adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.4)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    plt.close(fig)

    print(f"Plotted {plotted} sectors to {args.output}")


if __name__ == "__main__":
    main()


