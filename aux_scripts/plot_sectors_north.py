# GeoJSON inputs used by this script:
# - code_input/NORTH/POLARIS_CTA_3.geojson
# - code_input/NORTH/POLARIS_CTA_23.geojson
# - code_input/NORTH/POLARIS_CTA_17.geojson
# - code_input/NORTH/POLARIS_CTA_15.geojson
# - code_input/NORTH/ESOS_K1.geojson
# - code_input/NORTH/ESOS_K2.geojson
# - code_input/NORTH/ESOS_K3.geojson
# - code_input/NORTH/ESOS_F1.geojson
# - code_input/NORTH/ESOS_N1.geojson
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
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError("matplotlib is required. Install with: pip install matplotlib") from exc

try:
    from shapely.geometry import shape
except ModuleNotFoundError:
    shape = None


ESOS_NAMES = {"ESOS K1", "ESOS K2", "ESOS K3", "ESOS F1", "ESOS N1"}
FINNISH_PREFERRED = [
    "EF_ACC_G.geojson",
    "EF_ACC_H.geojson",
    "EF_ACC_J.geojson",
    "EF_ACC_V.geojson",
]
FINNISH_FALLBACK = [
    "EF_ACC_SECT_G.geojson",
    "EF_ACC_SECT_H.geojson",
    "EF_ACC_SECT_J.geojson",
    "EF_ACC_SECT_V.geojson",
]
CTA_FILES = [
    "POLARIS_CTA_3.geojson",
    "POLARIS_CTA_23.geojson",
    "POLARIS_CTA_17.geojson",
    "POLARIS_CTA_15.geojson",
]
CTA_SELECTED = {"POLARIS CTA 3", "POLARIS CTA 23", "POLARIS CTA 17", "POLARIS CTA 15"}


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
    for name in FINNISH_PREFERRED:
        p = finnish_dir / name
        if p.exists():
            selected.append(p)
    if selected:
        return selected
    for name in FINNISH_FALLBACK:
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

    cta_features = [f for f in cta_features if feature_name(f, "").upper() in CTA_SELECTED]
    if not cta_features:
        raise ValueError(f"No selected CTAs found in {args.cta_dir}: {sorted(CTA_SELECTED)}")

    esos_files = sorted(args.esos_dir.glob("ESOS*.geojson"))
    if not esos_files:
        raise ValueError(f"No ESOS files found in {args.esos_dir}")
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
        is_cta15 = name.upper() == "POLARIS CTA 15"
        lat = add_feature(
            ax,
            feat,
            name,
            facecolor=color,
            edgecolor="#455a64",
            alpha=0.30,
            linewidth=0.5,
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
            edgecolor="#263238",
            alpha=0.28,
            linewidth=0.55,
            zorder_fill=3,
            zorder_edge=4,
            add_label=True,
        )
        if lat is not None:
            label_lats.append(lat)
        plotted += 1

    esos_palette = {
        "ESOS K1": "#7e57c2",
        "ESOS K2": "#5c6bc0",
        "ESOS K3": "#3949ab",
        "ESOS F1": "#ef5350",
        "ESOS N1": "#26a69a",
    }
    for name, feat in esos_features:
        if name not in ESOS_NAMES:
            continue
        lat = add_feature(
            ax,
            feat,
            name,
            facecolor=esos_palette.get(name, "#ff7043"),
            edgecolor="#263238",
            alpha=0.52,
            linewidth=0.55,
            zorder_fill=5,
            zorder_edge=6,
            add_label=True,
        )
        if lat is not None:
            label_lats.append(lat)
        plotted += 1

    if plotted == 0:
        raise ValueError("Nothing plotted.")

    ax.set_title("NORTH Sectors")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    # Geographic aspect correction for lon/lat degrees:
    # 1 degree longitude ~= cos(latitude) * 1 degree latitude.
    mean_lat = sum(label_lats) / len(label_lats)
    cos_lat = max(math.cos(math.radians(mean_lat)), 1e-6)
    ax.set_aspect(1.0 / cos_lat, adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.35)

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





