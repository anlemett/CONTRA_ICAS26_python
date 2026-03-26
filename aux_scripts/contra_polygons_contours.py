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
    from shapely.geometry import Polygon
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "shapely is required. Install it in your conda environment."
    ) from exc


CASE = 2  # 1 - SOUTH, 2 - NORTH
CREATE_JSON = False
CONTOUR_LEVELS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
DEFAULT_ROUND_PREC = 6
DEFAULT_DPI = 200
DEFAULT_CMAP = "viridis_r"

CASE_CONFIG = {
    1: {
        "label": "SOUTH",
        "input": Path("code_input/SOUTH/grid_era5_smoothed_day28_ESMM31.csv"),
        "sector_geojson": Path("code_input/SOUTH/ESMM31.geojson"),
        "fig_root": Path("figures_contours/SOUTH"),
        "json_root": Path("jsons_contours/SOUTH"),
    },
    2: {
        "label": "NORTH",
        "input": Path("code_input/NORTH/grid_era5_day21_ESOSK1_smooth.csv"),
        "sector_geojson": Path("code_input/NORTH/ESOS_K1.geojson"),
        "fig_root": Path("figures_contours/NORTH"),
        "json_root": Path("jsons_contours/NORTH"),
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


def levels_token(levels: list[float]) -> str:
    return "levels_" + "_".join(f"{level:0.3f}".replace(".", "p") for level in levels)


def parse_levels(raw: str | None) -> list[float]:
    if raw is None:
        values = [float(level) for level in CONTOUR_LEVELS]
    else:
        values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    unique = sorted(set(values))
    if len(unique) < 2:
        raise ValueError("At least two contour levels are required.")
    return unique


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


def build_grid(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    latitudes = np.array(sorted(table["latitude"].drop_duplicates().tolist()), dtype=float)
    longitudes = np.array(sorted(table["longitude"].drop_duplicates().tolist()), dtype=float)
    if latitudes.size < 2 or longitudes.size < 2:
        raise ValueError("Need at least two unique latitudes and longitudes to build contours.")

    grid = table.pivot_table(index="latitude", columns="longitude", values="cost", aggfunc="mean")
    grid = grid.reindex(index=latitudes, columns=longitudes)
    values = grid.to_numpy(dtype=float)
    return latitudes, longitudes, values


def extract_band_features(contour_set, levels: list[float]) -> list[dict]:
    features: list[dict] = []
    for band_index, collection in enumerate(contour_set.collections):
        lower = float(levels[band_index])
        upper = float(levels[band_index + 1])
        for path in collection.get_paths():
            polygons = path.to_polygons()
            if not polygons:
                continue

            shell = polygons[0]
            holes = polygons[1:]
            if len(shell) < 4:
                continue

            polygon = Polygon(shell, holes)
            if not polygon.is_valid:
                polygon = polygon.buffer(0)
            if polygon.is_empty:
                continue

            polygon_geoms = [polygon] if polygon.geom_type == "Polygon" else list(polygon.geoms)
            for geom in polygon_geoms:
                coords = [[float(x), float(y)] for x, y in geom.exterior.coords]
                if len(coords) < 4:
                    continue
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [coords],
                        },
                        "properties": {
                            "level_min": lower,
                            "level_max": upper,
                        },
                    }
                )
    return features


def write_geojson(path: Path, *, name: str, features: list[dict]) -> None:
    payload = {
        "type": "FeatureCollection",
        "name": name,
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def plot_contours(
    path: Path,
    *,
    longitudes: np.ndarray,
    latitudes: np.ndarray,
    values: np.ndarray,
    levels: list[float],
    sector_latitudes: list[float],
    sector_longitudes: list[float],
    altitude: float,
    timestamp: str,
    cmap: str,
    dpi: int,
) -> None:
    x_grid, y_grid = np.meshgrid(longitudes, latitudes)
    fig, ax = plt.subplots(figsize=(8, 6))
    masked_values = np.ma.masked_invalid(values)
    filled = ax.contourf(x_grid, y_grid, masked_values, levels=levels, cmap=cmap)
    ax.contour(x_grid, y_grid, masked_values, levels=levels, colors="black", linewidths=0.4)
    ax.plot(sector_longitudes, sector_latitudes, color="black", linewidth=2)

    dlat = float(np.median(np.diff(latitudes))) if latitudes.size >= 2 else 0.01
    dlon = float(np.median(np.diff(longitudes))) if longitudes.size >= 2 else 0.01
    x_min = min(float(longitudes.min()), min(sector_longitudes))
    x_max = max(float(longitudes.max()), max(sector_longitudes))
    y_min = min(float(latitudes.min()), min(sector_latitudes))
    y_max = max(float(latitudes.max()), max(sector_latitudes))
    ax.set_xlim(x_min - dlon, x_max + dlon)
    ax.set_ylim(y_min - dlat, y_max + dlat)

    mean_lat = float(np.mean(np.concatenate([latitudes, np.array(sector_latitudes, dtype=float)])))
    ax.set_aspect(1 / max(0.01, math.cos(math.radians(mean_lat))))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"contours | alt={altitude:g} | ts={timestamp}")
    fig.colorbar(filled, ax=ax, label="Cost")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create contour-based CONTRA polygons and PNGs from a case-specific CSV grid."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--sector-geojson", type=Path, default=DEFAULT_SECTOR_GEOJSON)
    parser.add_argument("--fig-root", type=Path, default=DEFAULT_FIG_ROOT)
    parser.add_argument("--json-root", type=Path, default=DEFAULT_JSON_ROOT)
    parser.add_argument("--levels", type=str, default=None, help="Comma-separated contour levels, e.g. 0.2,0.4,0.6,0.8")
    parser.add_argument("--round-precision", type=int, default=DEFAULT_ROUND_PREC)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--cmap", type=str, default=DEFAULT_CMAP)
    return parser.parse_args()


def main() -> None:
    if CASE not in CASE_CONFIG:
        raise ValueError(f"Unsupported CASE={CASE}. Expected one of: {sorted(CASE_CONFIG)}")

    args = parse_args()
    levels = parse_levels(args.levels)

    if not args.input.exists():
        raise FileNotFoundError(f"CSV file not found: {args.input}")
    if not args.sector_geojson.exists():
        raise FileNotFoundError(f"Sector geojson not found: {args.sector_geojson}")

    sector_latitudes, sector_longitudes = load_sector_boundary(args.sector_geojson)
    level_name = levels_token(levels)
    fig_root = args.fig_root / level_name
    json_root = args.json_root / level_name
    fig_root.mkdir(parents=True, exist_ok=True)
    if CREATE_JSON:
        json_root.mkdir(parents=True, exist_ok=True)

    table, timestamp_key, valid = load_input_table(args.input, args.round_precision)
    timestamp_values = timestamp_key.loc[valid].drop_duplicates().tolist()
    altitude_values = table.loc[valid, "altitude"].drop_duplicates().tolist()

    print(f"Case: {CASE_CONFIG[CASE]['label']}")
    print(f"Contour levels: {levels}")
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

        feature_count = 0
        for timestamp in timestamp_values:
            pair_count += 1
            filtered = table.loc[valid & (table["altitude"] == altitude) & (timestamp_key == timestamp)].copy()
            if filtered.empty:
                continue

            latitudes, longitudes, values = build_grid(filtered)
            x_grid, y_grid = np.meshgrid(longitudes, latitudes)
            fig_tmp, ax_tmp = plt.subplots()
            contour_set = ax_tmp.contourf(x_grid, y_grid, np.ma.masked_invalid(values), levels=levels, cmap=args.cmap)
            features = extract_band_features(contour_set, levels)
            plt.close(fig_tmp)
            feature_count += len(features)

            ts_name = sanitize_token(str(timestamp))
            base_name = f"{level_name}__{alt_name}__ts_{ts_name}"
            if CREATE_JSON:
                write_geojson(json_alt_dir / f"{base_name}.geojson", name=base_name, features=features)
            plot_contours(
                fig_alt_dir / f"{base_name}.png",
                longitudes=longitudes,
                latitudes=latitudes,
                values=values,
                levels=levels,
                sector_latitudes=sector_latitudes,
                sector_longitudes=sector_longitudes,
                altitude=float(altitude),
                timestamp=str(timestamp),
                cmap=args.cmap,
                dpi=args.dpi,
            )
            made_count += 1

            if pair_count % 25 == 0:
                print(f"Processed {pair_count} / {total_pairs} pairs; created {made_count} PNG outputs.")

        print(f"Altitude {float(altitude):g}: total contour features across all timestamps = {feature_count}")

    print(f"Done. Created {made_count} PNG outputs.")
    if CREATE_JSON:
        print("GeoJSON export enabled.")
    else:
        print("GeoJSON export disabled.")


if __name__ == "__main__":
    main()
