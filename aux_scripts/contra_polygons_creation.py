from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "matplotlib is required. Install it in your conda environment."
    ) from exc

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "numpy is required. Install it in your conda environment."
    ) from exc

try:
    import pandas as pd
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "pandas is required. Install it in your conda environment."
    ) from exc

try:
    from scipy.ndimage import label
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "scipy is required. Install it in your conda environment."
    ) from exc

try:
    from shapely.geometry import MultiPoint
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "shapely is required. Install it in your conda environment."
    ) from exc


CASE = 2  # 1 - SOUTH, 2 - NORTH
CREATE_JSON = False
DEFAULT_THRESHOLD = 0.9
DEFAULT_CONNECTIVITY = 4
DEFAULT_ROUND_PREC = 6
DEFAULT_DPI = 200

CASE_CONFIG = {
    1: {
        "label": "SOUTH",
        "input": Path("code_input/SOUTH/grid_era5_smoothed_day28_ESMM31.csv"),
        "sector_geojson": Path("code_input/SOUTH/ESMM31.geojson"),
        "fig_root": Path("figures/SOUTH"),
        "json_root": Path("jsons/SOUTH"),
    },
    2: {
        "label": "NORTH",
        "input": Path("code_input/NORTH/grid_era5_day21_ESOSK1_smooth.csv"),
        "sector_geojson": Path("code_input/NORTH/ESOS_K1.geojson"),
        "fig_root": Path("figures/NORTH"),
        "json_root": Path("jsons/NORTH"),
    },
}


DEFAULT_INPUT = CASE_CONFIG[CASE]["input"]
DEFAULT_SECTOR_GEOJSON = CASE_CONFIG[CASE]["sector_geojson"]
DEFAULT_FIG_ROOT = CASE_CONFIG[CASE]["fig_root"]
DEFAULT_JSON_ROOT = CASE_CONFIG[CASE]["json_root"]


def to_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(series.astype("string").str.replace(",", ".", regex=False), errors="coerce")


def sanitize_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", value)


def altitude_token(altitude: float) -> str:
    return f"alt_{altitude:g}".replace(".", "p").replace("-", "m")


def threshold_token(threshold: float) -> str:
    return f"thr_{threshold:0.3f}".replace(".", "p")


def load_sector_boundary(path: Path) -> tuple[list[float], list[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features")
    if not features:
        raise ValueError(f"No features found in sector geojson: {path}")

    geometry = features[0].get("geometry", {})
    if geometry.get("type") != "Polygon":
        raise ValueError(f"Expected Polygon geometry in sector geojson: {path}")

    coordinates = geometry.get("coordinates")
    if not coordinates or not coordinates[0]:
        raise ValueError(f"No polygon coordinates found in sector geojson: {path}")

    ring = coordinates[0]
    longitudes = [float(point[0]) for point in ring]
    latitudes = [float(point[1]) for point in ring]
    return latitudes, longitudes


def build_features(
    table: pd.DataFrame,
    *,
    threshold: float,
    connectivity: int,
) -> tuple[list[dict], pd.DataFrame, pd.Series, list[float], list[float]]:
    all_latitudes = sorted(table["latitude"].drop_duplicates().tolist())
    all_longitudes = sorted(table["longitude"].drop_duplicates().tolist())
    if not all_latitudes or not all_longitudes:
        return [], table.iloc[0:0].copy(), pd.Series(dtype=bool), all_latitudes, all_longitudes

    lat_to_idx = {value: idx for idx, value in enumerate(all_latitudes)}
    lon_to_idx = {value: idx for idx, value in enumerate(all_longitudes)}

    valid_points = table["latitude"].isin(lat_to_idx) & table["longitude"].isin(lon_to_idx)
    filtered = table.loc[valid_points].copy()
    if filtered.empty:
        return [], filtered, pd.Series(dtype=bool), all_latitudes, all_longitudes

    occupied = filtered["cost"] > threshold
    grid = np.zeros((len(all_latitudes), len(all_longitudes)), dtype=bool)
    for row in filtered.loc[occupied].itertuples(index=False):
        grid[lat_to_idx[row.latitude], lon_to_idx[row.longitude]] = True

    structure = (
        np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
        if connectivity == 4
        else np.ones((3, 3), dtype=int)
    )
    labels, count = label(grid, structure=structure)

    features: list[dict] = []
    for component in range(1, count + 1):
        rows, cols = np.where(labels == component)
        if len(rows) < 3:
            continue

        points = [(float(all_longitudes[col]), float(all_latitudes[row])) for row, col in zip(rows, cols)]
        hull = MultiPoint(points).convex_hull
        if hull.is_empty:
            continue
        if hull.geom_type == "Polygon":
            polygon = hull
        elif hull.geom_type == "MultiPolygon":
            polygon = max(hull.geoms, key=lambda item: item.area)
        else:
            continue

        if polygon.area <= 0:
            continue

        coords = list(polygon.exterior.coords)
        if len(coords) < 4:
            continue

        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[float(x), float(y)] for x, y in coords]],
                },
                "properties": {},
            }
        )

    return features, filtered, occupied, all_latitudes, all_longitudes


def write_geojson(path: Path, *, name: str, features: list[dict]) -> None:
    payload = {
        "type": "FeatureCollection",
        "name": name,
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def plot_features(
    path: Path,
    *,
    features: list[dict],
    filtered: pd.DataFrame,
    occupied: pd.Series,
    all_latitudes: list[float],
    all_longitudes: list[float],
    sector_latitudes: list[float],
    sector_longitudes: list[float],
    threshold: float,
    altitude: float,
    timestamp: str,
    dpi: int,
) -> None:
    dlat = float(np.median(np.diff(all_latitudes))) if len(all_latitudes) >= 2 else 0.01
    dlon = float(np.median(np.diff(all_longitudes))) if len(all_longitudes) >= 2 else 0.01

    fig, ax = plt.subplots()
    for feature in features:
        ring = feature["geometry"]["coordinates"][0]
        xs = [point[0] for point in ring]
        ys = [point[1] for point in ring]
        ax.fill(xs, ys, alpha=0.3)
        ax.plot(xs, ys, linewidth=1.0)

    if not filtered.empty and not occupied.empty:
        hot_points = filtered.loc[occupied]
        ax.plot(hot_points["longitude"], hot_points["latitude"], "k.", markersize=4)

    ax.plot(sector_longitudes, sector_latitudes, linewidth=2)

    x_min = min(all_longitudes + sector_longitudes)
    x_max = max(all_longitudes + sector_longitudes)
    y_min = min(all_latitudes + sector_latitudes)
    y_max = max(all_latitudes + sector_latitudes)
    ax.set_xlim(x_min - dlon, x_max + dlon)
    ax.set_ylim(y_min - dlat, y_max + dlat)

    mean_lat = float(np.mean(filtered["latitude"].tolist() + sector_latitudes))
    ax.set_aspect(1 / max(0.01, math.cos(math.radians(mean_lat))))

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"thr={threshold:0.3f} | alt={altitude:g} | ts={timestamp}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def load_input_table(path: Path, round_precision: int) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    table = pd.read_csv(path, dtype={"timestamp": "string"})
    required_columns = {"latitude", "longitude", "cost", "altitude", "timestamp"}
    missing = sorted(required_columns.difference(table.columns))
    if missing:
        raise ValueError(f"Missing required columns in CSV: {', '.join(missing)}")

    for column in ("latitude", "longitude", "cost", "altitude"):
        table[column] = to_numeric(table[column])

    table["latitude"] = table["latitude"].round(round_precision)
    table["longitude"] = table["longitude"].round(round_precision)
    timestamp_key = table["timestamp"].astype("string")

    valid = (
        timestamp_key.notna()
        & table["altitude"].notna()
        & table["latitude"].notna()
        & table["longitude"].notna()
        & table["cost"].notna()
    )
    return table, timestamp_key, valid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create CONTRA weather polygons and diagnostic PNGs from a case-specific CSV grid."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--sector-geojson", type=Path, default=DEFAULT_SECTOR_GEOJSON)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--connectivity", type=int, choices=(4, 8), default=DEFAULT_CONNECTIVITY)
    parser.add_argument("--round-precision", type=int, default=DEFAULT_ROUND_PREC)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--fig-root", type=Path, default=DEFAULT_FIG_ROOT)
    parser.add_argument("--json-root", type=Path, default=DEFAULT_JSON_ROOT)
    return parser.parse_args()


def main() -> None:
    if CASE not in CASE_CONFIG:
        raise ValueError(f"Unsupported CASE={CASE}. Expected one of: {sorted(CASE_CONFIG)}")

    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"CSV file not found: {args.input}")
    if not args.sector_geojson.exists():
        raise FileNotFoundError(f"Sector geojson not found: {args.sector_geojson}")

    sector_latitudes, sector_longitudes = load_sector_boundary(args.sector_geojson)
    thr_name = threshold_token(args.threshold)
    fig_root = args.fig_root / thr_name
    json_root = args.json_root / thr_name
    fig_root.mkdir(parents=True, exist_ok=True)
    if CREATE_JSON:
        json_root.mkdir(parents=True, exist_ok=True)

    table, timestamp_key, valid = load_input_table(args.input, args.round_precision)
    timestamp_values = timestamp_key.loc[valid].drop_duplicates().tolist()
    altitude_values = table.loc[valid, "altitude"].drop_duplicates().tolist()

    print(f"Case: {CASE_CONFIG[CASE]['label']}")
    print(f"Unique timestamps (valid): {len(timestamp_values)}")
    print(f"Unique altitudes  (valid): {len(altitude_values)}")
    if not timestamp_values or not altitude_values:
        raise ValueError("No valid timestamp/altitude values after filtering.")

    total_pairs = len(timestamp_values) * len(altitude_values)
    pair_count = 0
    made_count = 0

    for altitude in altitude_values:
        alt_name = altitude_token(float(altitude))
        fig_alt_dir = fig_root / alt_name
        json_alt_dir = json_root / alt_name
        fig_alt_dir.mkdir(parents=True, exist_ok=True)
        if CREATE_JSON:
            json_alt_dir.mkdir(parents=True, exist_ok=True)

        altitude_polygon_count = 0
        for timestamp in timestamp_values:
            pair_count += 1
            filtered = table.loc[valid & (table["altitude"] == altitude) & (timestamp_key == timestamp)].copy()
            if filtered.empty:
                continue

            features, filtered_ok, occupied, all_latitudes, all_longitudes = build_features(
                filtered,
                threshold=args.threshold,
                connectivity=args.connectivity,
            )
            altitude_polygon_count += len(features)

            ts_name = sanitize_token(str(timestamp))
            base_name = f"{thr_name}__{alt_name}__ts_{ts_name}"
            if CREATE_JSON:
                write_geojson(json_alt_dir / f"{base_name}.geojson", name=base_name, features=features)
            plot_features(
                fig_alt_dir / f"{base_name}.png",
                features=features,
                filtered=filtered_ok,
                occupied=occupied,
                all_latitudes=all_latitudes,
                all_longitudes=all_longitudes,
                sector_latitudes=sector_latitudes,
                sector_longitudes=sector_longitudes,
                threshold=args.threshold,
                altitude=float(altitude),
                timestamp=str(timestamp),
                dpi=args.dpi,
            )
            made_count += 1

            if pair_count % 50 == 0:
                print(f"Processed {pair_count} / {total_pairs} pairs; created {made_count} outputs.")

        print(f"Altitude {float(altitude):g}: total polygons across all timestamps = {altitude_polygon_count}")

    print(f"Done. Created {made_count} PNG outputs.")
    if CREATE_JSON:
        print("GeoJSON export enabled.")
    else:
        print("GeoJSON export disabled.")


if __name__ == "__main__":
    main()
