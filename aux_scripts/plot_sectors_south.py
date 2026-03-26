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
BORDER_COLOR = "#808080"
SPECIAL_MARKER_COLORS = {
    "UA": "#f57c00",
    "UC": "#1565c0",
    "UV": "#2e7d32",
    "ESMM41": "#ff1744",
    "ESMM53": "#d81b60",
    "ESMM54": "#00897b",
}
MARKER_STYLE_CYCLE = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]
MARKER_SIZE_CYCLE = [70, 120, 140, 90, 110, 95, 130, 125, 115]
BORDER_WIDTH = 1.2
SHOW_MARKERS = False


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


def feature_boundary_segment_coords(feature: dict) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for ring in feature_outer_rings(feature):
        for idx in range(len(ring) - 1):
            segments.append(
                (
                    (float(ring[idx][0]), float(ring[idx][1])),
                    (float(ring[idx + 1][0]), float(ring[idx + 1][1])),
                )
            )
    return segments


def shared_feature_boundary_segments(main_feature: dict, other_feature: dict) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    main_segments = set(feature_boundary_segment_coords(main_feature))
    main_segments_reversed = {(end, start) for start, end in main_segments}
    shared: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for seg_coords in feature_boundary_segment_coords(other_feature):
        if seg_coords in main_segments or seg_coords in main_segments_reversed:
            shared.append(seg_coords)
    return shared


def shared_boundary_endpoints_from_segments(shared_segments: list[tuple[tuple[float, float], tuple[float, float]]]) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for start, end in shared_segments:
        points.append((float(start[0]), float(start[1])))
        points.append((float(end[0]), float(end[1])))

    unique_points: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for lon, lat in points:
        key = (lon, lat)
        if key in seen:
            continue
        seen.add(key)
        unique_points.append((lon, lat))
    unique_points.sort(key=lambda pt: (pt[1], pt[0]))
    if len(unique_points) <= 2:
        return unique_points
    return [unique_points[0], unique_points[-1]]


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

    files = sorted(p for p in args.input_dir.glob("*.geojson") if " - Copy" not in p.stem)
    if not files:
        raise ValueError(f"No GeoJSON files found in {args.input_dir}")

    fig, ax = plt.subplots(figsize=(12, 10))
    cmap = plt.get_cmap("tab20")
    plotted = 0
    label_lats: list[float] = []
    feature_cache: dict[str, dict] = {}

    skip_names = {
        "KOBENHAVN_CTA_A.geojson",
    }

    for i, path in enumerate(files):
        if path.name in skip_names:
            continue

        feature = load_feature(path)
        feature_cache[path.name] = feature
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
        boundary_color = BORDER_COLOR
        boundary_width = 1.2
        for ring in feature_outer_rings(feature):
            xs = [pt[0] for pt in ring]
            ys = [pt[1] for pt in ring]
            ax.plot(xs, ys, color=boundary_color, linewidth=boundary_width, zorder=3)

        # Label at simple ring centroid average (good enough for quick overview).
        ring = patches[0].get_xy()
        lon = float(ring[:, 0].mean())
        lat = float(ring[:, 1].mean())
        label_lats.append(lat)
        ax.text(lon, lat, name, fontsize=8, ha="center", va="center")
        plotted += 1

    main_sector_path = args.input_dir / "ESMM31.geojson"
    if SHOW_MARKERS and main_sector_path.exists():
        main_sector_feature = feature_cache.get("ESMM31.geojson") or load_feature(main_sector_path)
        main_sector = unary_union(feature_polygons(main_sector_feature, main_sector_path))
        adjacent_marker_paths: list[tuple[str, Path]] = []
        for subsector_name, subsector_file in KOBENHAVN_SUBSECTOR_FILES.items():
            adjacent_marker_paths.append((subsector_name, args.input_dir / subsector_file))
        for path in files:
            if path.name in skip_names or path.name == "ESMM31.geojson":
                continue
            feature = feature_cache.get(path.name)
            if feature is None:
                continue
            name = sector_name(path, feature)
            if not matches_prefix(name, PREFIXES) and not matches_prefix(path.stem, PREFIXES):
                continue
            adjacent_marker_paths.append((path.stem, path))

        palette = plt.get_cmap("tab20")
        for idx, (sector_label, sector_path) in enumerate(adjacent_marker_paths):
            if not sector_path.exists():
                continue
            sector_feature = load_feature(sector_path)
            sector_poly = unary_union(feature_polygons(sector_feature, sector_path))
            shared_segments = shared_feature_boundary_segments(main_sector_feature, sector_feature)
            marker_points = shared_boundary_endpoints_from_segments(shared_segments)
            if not marker_points:
                continue
            xs = [pt[0] for pt in marker_points]
            ys = [pt[1] for pt in marker_points]
            marker_color = SPECIAL_MARKER_COLORS.get(sector_label, palette(idx % 20))
            marker_style = MARKER_STYLE_CYCLE[idx % len(MARKER_STYLE_CYCLE)]
            marker_size = MARKER_SIZE_CYCLE[idx % len(MARKER_SIZE_CYCLE)]
            facecolors = marker_color if marker_style == "o" else "none"
            edgecolors = "black" if marker_style == "o" else marker_color
            if sector_label == "UV" and len(marker_points) == 2:
                marker_colors = [marker_color, marker_color]
                lowest_idx = min(range(len(marker_points)), key=lambda i: marker_points[i][1])
                marker_colors[lowest_idx] = "#7b1fa2"
                facecolors = marker_colors if marker_style == "o" else "none"
                edgecolors = marker_colors if marker_style != "o" else "black"
            ax.scatter(
                xs,
                ys,
                s=marker_size,
                facecolors=facecolors,
                c=marker_color if marker_style == "o" else None,
                marker=marker_style,
                edgecolors=edgecolors,
                linewidths=1.4,
                zorder=4,
                label=f"{sector_label} shared points",
            )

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
    handles, labels = ax.get_legend_handles_labels()
    if SHOW_MARKERS and handles:
        seen: set[str] = set()
        uniq_handles = []
        uniq_labels = []
        for handle, label in zip(handles, labels):
            if label in seen:
                continue
            seen.add(label)
            uniq_handles.append(handle)
            uniq_labels.append(label)
        ax.legend(uniq_handles, uniq_labels, loc="upper left", fontsize=8)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    plt.close(fig)

    print(f"Plotted {plotted} sectors to {args.output}")


if __name__ == "__main__":
    main()


