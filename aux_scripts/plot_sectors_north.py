# GeoJSON inputs used by this script:
# - code_input/NORTH/POLARIS_CTA_3.geojson
# - code_input/NORTH/POLARIS_CTA_23.geojson
# - code_input/NORTH/POLARIS_CTA_17.geojson
# - code_input/NORTH/POLARIS_CTA_15.geojson
# - code_input/NORTH/ESOS_K1.geojson
# - code_input/NORTH/Silver1.geojson
# - code_input/NORTH/Silver2.geojson
# - code_input/NORTH/ESOS_F1.geojson
# - code_input/NORTH/ESOS_N1.geojson
# - code_input/NORTH/ESOS_K4.geojson
# - code_input/NORTH/EF_ACC_G.geojson
# - code_input/NORTH/EF_ACC_H.geojson
# - code_input/NORTH/EF_ACC_J.geojson
# - code_input/NORTH/EF_ACC_V.geojson
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError("matplotlib is required. Install with: pip install matplotlib") from exc

try:
    from shapely.geometry import LineString, MultiPolygon, Point, Polygon, shape
    from shapely.ops import unary_union
except ModuleNotFoundError:
    shape = None


ESOS_NAMES = {"ESOS K1", "SILVER 1", "SILVER 2", "ESOS F1", "ESOS N1", "ESOS_K4"}
FINNISH = [
    "EF_ACC_G.geojson",
    "EF_ACC_H.geojson",
    "EF_ACC_J.geojson",
    "EF_ACC_V.geojson",
]
CTA_FILES = [
    "POLARIS_CTA_3.geojson",
    "POLARIS_CTA_23.geojson",
    "POLARIS_CTA_17.geojson",
    "POLARIS_CTA_15.geojson",
]
BORDER_COLOR = "#808080"
MARKER_STYLE_CYCLE = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]
MARKER_SIZE_CYCLE = [70, 120, 140, 90, 110, 95, 130, 125, 115]
SHOW_MARKERS = False

SECTOR_MARKER_COLORS = {
    "Polaris CTA 3": "#d32f2f",
    "Polaris CTA 23": "#f57c00",
    "Polaris CTA 17": "#00897b",
    "Polaris CTA 15": "#6a1b9a",
    "EF ACC G": "#3949ab",
    "EF ACC H": "#00838f",
    "EF ACC J": "#c62828",
    "EF ACC V": "#2e7d32",
    "ESOS F1": "#ef5350",
    "ESOS N1": "#26a69a",
    "SILVER 1": "#26a69a",
    "SILVER 2": "#ec407a",
    "ESOS_K4": "#42a5f5",
}


def load_features(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features", [])
    if not features:
        raise ValueError(f"No features found in {path}")
    return features


def feature_name(feature: dict, fallback: str) -> str:
    props = feature.get("properties", {})
    return str(props.get("DESIGNATOR") or props.get("name") or props.get("airname") or fallback)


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


def shared_feature_boundary_segments(main_feature: dict, other_feature: dict) -> list[LineString]:
    main_segments = set(feature_boundary_segment_coords(main_feature))
    main_segments_reversed = {(end, start) for start, end in main_segments}
    shared: list[LineString] = []
    for seg_coords in feature_boundary_segment_coords(other_feature):
        if seg_coords in main_segments or seg_coords in main_segments_reversed:
            shared.append(LineString(seg_coords))
    return shared


def feature_polygons(feature: dict, source_path: Path) -> list[Polygon]:
    geom = shape(feature.get("geometry", {}))
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    raise ValueError(f"Unsupported geometry type in {source_path}: {geom.geom_type}")


def boundary_segment_coords(poly: Polygon) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    coords = list(poly.exterior.coords)
    return [
        (
            (float(coords[idx][0]), float(coords[idx][1])),
            (float(coords[idx + 1][0]), float(coords[idx + 1][1])),
        )
        for idx in range(len(coords) - 1)
    ]


def shared_boundary_segments(poly_a: Polygon, poly_b: Polygon) -> list[LineString]:
    a_segments = set(boundary_segment_coords(poly_a))
    a_segments_reversed = {(end, start) for start, end in a_segments}
    shared: list[LineString] = []
    for seg_coords in boundary_segment_coords(poly_b):
        if seg_coords in a_segments or seg_coords in a_segments_reversed:
            shared.append(LineString(seg_coords))
    return shared


def shared_boundary_endpoints_from_lines(lines: list[LineString]) -> list[tuple[float, float]]:
    def norm(pt: tuple[float, float]) -> tuple[float, float]:
        return (round(float(pt[0]), 10), round(float(pt[1]), 10))

    adjacency: dict[tuple[float, float], set[tuple[float, float]]] = {}
    original_points: dict[tuple[float, float], tuple[float, float]] = {}
    for line in lines:
        coords = list(line.coords)
        if len(coords) < 2:
            continue
        start = (float(coords[0][0]), float(coords[0][1]))
        end = (float(coords[-1][0]), float(coords[-1][1]))
        start_key = norm(start)
        end_key = norm(end)
        original_points.setdefault(start_key, start)
        original_points.setdefault(end_key, end)
        adjacency.setdefault(start_key, set()).add(end_key)
        adjacency.setdefault(end_key, set()).add(start_key)

    if not adjacency:
        return []

    endpoints: list[tuple[float, float]] = []
    visited: set[tuple[float, float]] = set()
    for start_key in adjacency:
        if start_key in visited:
            continue
        stack = [start_key]
        component: list[tuple[float, float]] = []
        while stack:
            key = stack.pop()
            if key in visited:
                continue
            visited.add(key)
            component.append(key)
            stack.extend(nei for nei in adjacency[key] if nei not in visited)

        degree_one = [key for key in component if len(adjacency[key]) == 1]
        if len(degree_one) >= 2:
            degree_one.sort(key=lambda key: (original_points[key][1], original_points[key][0]))
            endpoints.extend([original_points[degree_one[0]], original_points[degree_one[-1]]])
        elif len(component) == 1:
            endpoints.append(original_points[component[0]])
        else:
            component.sort(key=lambda key: (original_points[key][1], original_points[key][0]))
            endpoints.extend([original_points[component[0]], original_points[component[-1]]])

    deduped: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for pt in endpoints:
        key = norm(pt)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(pt)
    return deduped


def shared_boundary_endpoints(poly_a: Polygon, poly_b: Polygon) -> list[tuple[float, float]]:
    return shared_boundary_endpoints_from_lines(shared_boundary_segments(poly_a, poly_b))


def topmost_boundary_point(poly: Polygon) -> tuple[float, float]:
    points = [(float(lon), float(lat)) for lon, lat in poly.exterior.coords[:-1]]
    return max(points, key=lambda pt: (pt[1], -pt[0]))


def eastmost_boundary_point(poly: Polygon) -> tuple[float, float]:
    points = [(float(lon), float(lat)) for lon, lat in poly.exterior.coords[:-1]]
    return max(points, key=lambda pt: (pt[0], -pt[1]))


def line_geometries(geom) -> list[LineString]:
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if hasattr(geom, "geoms"):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(line_geometries(g))
        return out
    return []


def plot_lines(ax, geom, *, color: str, linewidth: float, zorder: int, label: str | None = None) -> None:
    lines = line_geometries(geom)
    for idx, line in enumerate(lines):
        coords = list(line.coords)
        if len(coords) < 2:
            continue
        xs = [pt[0] for pt in coords]
        ys = [pt[1] for pt in coords]
        ax.plot(xs, ys, color=color, linewidth=linewidth, zorder=zorder, label=label if idx == 0 else None)


def add_feature(
    ax,
    feature: dict,
    name: str,
    *,
    facecolor,
    edgecolor: str,
    alpha: float,
    linewidth: float,
    zorder_fill: int,
    zorder_edge: int,
    add_label: bool,
):
    patches = feature_to_patches(feature)
    if not patches:
        return None
    pc = PatchCollection(
        patches,
        facecolor=facecolor,
        edgecolor="none",
        alpha=alpha,
        label=name,
        zorder=zorder_fill,
    )
    ax.add_collection(pc)
    for ring in feature_outer_rings(feature):
        xs = [pt[0] for pt in ring]
        ys = [pt[1] for pt in ring]
        ax.plot(xs, ys, color=edgecolor, linewidth=linewidth, zorder=zorder_edge)
    lat_for_aspect = None
    if add_label:
        ring = patches[0].get_xy()
        lon = float(ring[:, 0].mean())
        lat = float(ring[:, 1].mean())
        ax.text(lon, lat, name, fontsize=7, ha="center", va="center", zorder=zorder_edge + 1)
        lat_for_aspect = lat
    return lat_for_aspect


def first_ring_center(feature: dict) -> tuple[float, float] | None:
    rings = feature_outer_rings(feature)
    if not rings:
        return None
    ring = rings[0]
    if not ring:
        return None
    lon = sum(pt[0] for pt in ring) / len(ring)
    lat = sum(pt[1] for pt in ring) / len(ring)
    return float(lon), float(lat)


def resolve_finnish_files(finnish_dir: Path) -> list[Path]:
    selected: list[Path] = []
    for name in FINNISH:
        p = finnish_dir / name
        if p.exists():
            selected.append(p)
    return selected


def resolve_cta_files(cta_dir: Path) -> list[Path]:
    paths = [cta_dir / name for name in CTA_FILES]
    missing = [p for p in paths if not p.exists()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(f"Missing CTA files: {missing_str}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot selected Norway CTAs with ESOS and Finnish sectors.")
    parser.add_argument(
        "--cta-dir",
        type=Path,
        default=Path("code_input/NORTH"),
        help="Directory containing POLARIS_CTA_*.geojson files.",
    )
    parser.add_argument(
        "--esos-dir",
        type=Path,
        default=Path("code_input/NORTH"),
        help="Directory containing ESOS geojson files.",
    )
    parser.add_argument(
        "--finnish-dir",
        type=Path,
        default=Path("code_input/NORTH"),
        help="Directory containing Finnish sector GeoJSON files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("aux_scripts/sectors_north.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    cta_files = resolve_cta_files(args.cta_dir)
    cta_features: list[dict] = []
    for p in cta_files:
        cta_features.extend(load_features(p))

    if not cta_features:
        raise ValueError(f"No CTA features found in {args.cta_dir}")

    esos_patterns = ("ESOS*.geojson", "Silver*.geojson")
    esos_files = sorted(
        p
        for pattern in esos_patterns
        for p in args.esos_dir.glob(pattern)
        if " - Copy" not in p.stem
    )
    if not esos_files:
        raise ValueError(f"No ESOS/Silver files found in {args.esos_dir}")
    finnish_files = resolve_finnish_files(args.finnish_dir)
    if not finnish_files:
        raise ValueError(f"No Finnish files found in {args.finnish_dir}")

    esos_features: list[tuple[str, dict]] = []
    for p in esos_files:
        feat = load_features(p)[0]
        esos_features.append((feature_name(feat, p.stem).upper(), feat))

    finnish_features: list[tuple[str, dict]] = []
    for p in finnish_files:
        feat = load_features(p)[0]
        finnish_features.append((feature_name(feat, p.stem), feat))

    fig, ax = plt.subplots(figsize=(13, 10))
    label_lats: list[float] = []
    plotted = 0

    for idx, feat in enumerate(cta_features):
        name = feature_name(feat, f"CTA_{idx+1}")
        color = plt.cm.tab20((idx % 20) / 20)
        edgecolor = "none"
        linewidth = 0.0
        is_cta15 = name.upper() == "POLARIS CTA 15"
        lat = add_feature(
            ax,
            feat,
            name,
            facecolor=color,
            edgecolor=edgecolor,
            alpha=0.35,
            linewidth=linewidth,
            zorder_fill=1,
            zorder_edge=2,
            add_label=not is_cta15,
        )
        if is_cta15:
            center = first_ring_center(feat)
            if center is not None:
                lon, lbl_lat = center
                ax.text(
                    lon - 3.6,
                    lbl_lat,
                    name,
                    fontsize=7,
                    ha="center",
                    va="center",
                    zorder=3,
                )
                lat = lbl_lat
        if lat is not None:
            label_lats.append(lat)
        plotted += 1

    for idx, (name, feat) in enumerate(finnish_features):
        if name.upper() in {"EF ACC J", "EF_ACC_J", "EF_ACC_SECT_J"}:
            color = "#e53935"
        else:
            color = plt.cm.Set2((idx % 8) / 8)
        lat = add_feature(
            ax,
            feat,
            name,
            facecolor=color,
            edgecolor="none",
            alpha=0.35,
            linewidth=0.0,
            zorder_fill=3,
            zorder_edge=4,
            add_label=True,
        )
        if lat is not None:
            label_lats.append(lat)
        plotted += 1

    esos_palette = {
        "ESOS K1": "#7e57c2",
        "SILVER 1": "#26a69a",
        "SILVER 2": "#ec407a",
        "ESOS F1": "#ef5350",
        "ESOS N1": "#26a69a",
        "ESOS_K4": "#42a5f5",
    }
    esos_polygons: dict[str, Polygon] = {}
    for name, feat in esos_features:
        if name not in ESOS_NAMES:
            continue
        esos_polygons[name] = unary_union(feature_polygons(feat, args.esos_dir / f"{name.replace(' ', '_')}.geojson"))
        esos_edgecolor = "none"
        esos_linewidth = 0.0
        lat = add_feature(
            ax,
            feat,
            name,
            facecolor=esos_palette.get(name, "#ff7043"),
            edgecolor=esos_edgecolor,
            alpha=0.35,
            linewidth=esos_linewidth,
            zorder_fill=5,
            zorder_edge=6,
            add_label=True,
        )
        if lat is not None:
            label_lats.append(lat)
        plotted += 1

    main_sector = None
    for name, feat in esos_features:
        if name == "ESOS K1":
            main_sector = unary_union(feature_polygons(feat, args.esos_dir / "ESOS_K1.geojson"))
            break

    if main_sector is not None:
        main_sector_feature = next(feat for name, feat in esos_features if name == "ESOS K1")
        adjacent_items: list[tuple[str, Polygon, list[LineString], dict]] = []
        for feat in cta_features:
            poly = unary_union(feature_polygons(feat, args.cta_dir / "cta.geojson"))
            adjacent_items.append((feature_name(feat, "CTA"), poly, shared_feature_boundary_segments(main_sector_feature, feat), feat))
        for name, feat in finnish_features:
            poly = unary_union(feature_polygons(feat, args.finnish_dir / f"{name}.geojson"))
            adjacent_items.append((name, poly, shared_feature_boundary_segments(main_sector_feature, feat), feat))
        for name, feat in esos_features:
            if name in ESOS_NAMES and name != "ESOS K1":
                poly = unary_union(feature_polygons(feat, args.esos_dir / f"{name.replace(' ', '_')}.geojson"))
                adjacent_items.append((name, poly, shared_feature_boundary_segments(main_sector_feature, feat), feat))

        plot_lines(ax, main_sector.boundary, color="#c7c7c7", linewidth=1.0, zorder=40, label="ESOS K1 border")

        if SHOW_MARKERS:
            palette = plt.get_cmap("tab20")
            for idx, (sector_label, sector_poly, shared_lines, sector_feature) in enumerate(adjacent_items):
                marker_points = shared_boundary_endpoints_from_lines(shared_lines)
                if not marker_points:
                    continue
                deduped = []
                seen = set()
                for pt in marker_points:
                    key = (round(float(pt[0]), 10), round(float(pt[1]), 10))
                    if key in seen:
                        continue
                    seen.add(key)
                    deduped.append((float(pt[0]), float(pt[1])))
                if not deduped:
                    continue
                xs = [pt[0] for pt in deduped]
                ys = [pt[1] for pt in deduped]
                marker_color = SECTOR_MARKER_COLORS.get(sector_label, palette(idx % 20))
                marker_style = "^" if sector_label == "Polaris CTA 23" else MARKER_STYLE_CYCLE[idx % len(MARKER_STYLE_CYCLE)]
                marker_size = MARKER_SIZE_CYCLE[idx % len(MARKER_SIZE_CYCLE)]
                if sector_label == "ESOS_K4":
                    marker_style = "X"
                    marker_size = 150
                facecolors = marker_color if marker_style == "o" else "none"
                edgecolors = "black" if marker_style == "o" else marker_color
                ax.scatter(
                    xs,
                    ys,
                    s=marker_size,
                    facecolors=facecolors,
                    c=marker_color if marker_style == "o" else None,
                    marker=marker_style,
                    edgecolors=edgecolors,
                    linewidths=1.4,
                    zorder=120,
                    label=f"{sector_label} shared points",
                )

        for sector_label, sector_poly, shared_lines, sector_feature in adjacent_items:
            shared_keys = {
                tuple((float(x), float(y)) for x, y in line.coords)
                for line in shared_lines
            }
            reversed_shared_keys = {tuple(reversed(key)) for key in shared_keys}
            sector_segments = feature_boundary_segment_coords(sector_feature)
            redraw_color = "#c7c7c7"
            redraw_width = 1.0
            for seg_coords in sector_segments:
                seg_line = LineString(seg_coords)
                plot_lines(ax, seg_line, color=redraw_color, linewidth=redraw_width, zorder=45)
    if plotted == 0:
        raise ValueError("Nothing plotted.")

    ax.set_title("NORTH Sectors")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    mean_lat = sum(label_lats) / len(label_lats)
    cos_lat = max(math.cos(math.radians(mean_lat)), 1e-6)
    ax.set_aspect(1.0 / cos_lat, adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.35)
    handles, labels = ax.get_legend_handles_labels()
    if SHOW_MARKERS and handles:
        ax.legend(handles, labels, loc="upper right", fontsize=8, framealpha=0.95)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=220)
    plt.close(fig)

    print(f"Plotted CTA features: {len(cta_features)}")
    print(f"Plotted Finnish features: {len(finnish_features)}")
    print(f"Plotted ESOS features: {len([n for n, _ in esos_features if n in ESOS_NAMES])}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()





