from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label
from shapely.geometry import MultiPoint, Polygon


@dataclass
class Aircraft:
    id: str
    wp: np.ndarray


@dataclass
class CostObstacle:
    polygon: Polygon
    altitude_ft: float
    points: np.ndarray


def _component_to_polygon(rr: np.ndarray, cc: np.ndarray, lats: np.ndarray, lons: np.ndarray) -> Polygon | None:
    pts = np.array([(float(lons[c]), float(lats[r])) for r, c in zip(rr, cc)], dtype=float)
    pts = np.unique(pts, axis=0)
    if pts.shape[0] < 3:
        return None

    hull = MultiPoint(pts).convex_hull
    if hull.is_empty:
        return None
    if hull.geom_type == "Polygon":
        poly = hull
    elif hull.geom_type == "MultiPolygon":
        poly = max(hull.geoms, key=lambda p: p.area)
    else:
        return None

    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return None
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda p: p.area)
    return poly if poly.area > 0 else None


def load_geojson_feature(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "features" not in payload or not payload["features"]:
        raise ValueError(f"Invalid GeoJSON: {path}")
    return payload["features"][0]


def build_main_sector(data_dir: Path, target_fl: int, sector_filename: str) -> list[list[dict]]:
    feature = load_geojson_feature(data_dir / sector_filename)
    feature["properties"]["LOWER_LIMIT_VALUE"] = target_fl - 5
    feature["properties"]["UPPER_LIMIT_VALUE"] = target_fl + 5
    return [[feature]]


def build_adjacent_sectors(data_dir: Path, filenames: tuple[str, ...]) -> list[list[dict]]:
    return [[load_geojson_feature(data_dir / name)] for name in filenames]


def read_trajectories(data_dir: Path, trajectory_filename: str) -> list[Aircraft]:
    path = data_dir / trajectory_filename
    df = pd.read_csv(path, sep=r"\s+", dtype=str)

    required = {"id", "timestamp", "latitude", "longitude", "altitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Trajectory file missing columns: {sorted(missing)}")

    for col in ["timestamp", "latitude", "longitude", "altitude"]:
        df[col] = pd.to_numeric(df[col].str.replace(",", ".", regex=False), errors="coerce")

    df = df.dropna(subset=["id", "timestamp", "latitude", "longitude", "altitude"]).copy()

    aircraft: list[Aircraft] = []
    for ac_id, g in df.groupby("id", sort=False):
        g2 = g.sort_values("timestamp")
        wp = np.column_stack(
            [
                g2["timestamp"].to_numpy(float),
                g2["longitude"].to_numpy(float),
                g2["latitude"].to_numpy(float),
                g2["altitude"].to_numpy(float) / 100.0,
            ]
        )
        aircraft.append(Aircraft(id=str(ac_id), wp=wp))

    return aircraft


def _time_key_utc(ts: datetime) -> str:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)
    return ts.strftime("%Y-%m-%d %H:%M:%S+00:00")


def _hourly_keys(t0: datetime, t1: datetime) -> list[str]:
    t0h = t0.replace(minute=0, second=0, microsecond=0)
    t1h = t1.replace(minute=0, second=0, microsecond=0)
    keys: list[str] = []
    cur = t0h
    while cur <= t1h:
        keys.append(_time_key_utc(cur))
        cur = (pd.Timestamp(cur) + pd.Timedelta(hours=1)).to_pydatetime()
    return keys


def get_contrail_polygons(
    lower_fl: int,
    upper_fl: int,
    t0: datetime,
    t1: datetime,
    data_dir: Path,
    cost_filename: str,
    threshold: float,
) -> list[list[CostObstacle]]:
    path = data_dir / cost_filename
    df = pd.read_csv(path, dtype=str)

    required = {"latitude", "longitude", "cost", "altitude", "timestamp"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Cost file missing columns: {sorted(missing)}")

    for col in ["latitude", "longitude", "cost", "altitude"]:
        df[col] = pd.to_numeric(df[col].str.replace(",", ".", regex=False), errors="coerce")

    df = df.dropna(subset=["latitude", "longitude", "cost", "altitude", "timestamp"]).copy()

    lower_ft = lower_fl * 100
    upper_ft = upper_fl * 100
    df = df[(df["altitude"] >= lower_ft) & (df["altitude"] <= upper_ft)]

    keys = _hourly_keys(t0, t1)
    steps = max(0, len(keys) - 1)
    out: list[list[CostObstacle]] = [[] for _ in range(steps)]

    for i in range(steps):
        key = keys[i]
        g = df[df["timestamp"] == key]
        if g.empty:
            continue

        for alt_ft, g_alt in g.groupby("altitude"):
            lats = np.sort(g_alt["latitude"].unique())
            lons = np.sort(g_alt["longitude"].unique())
            if len(lats) == 0 or len(lons) == 0:
                continue

            lat_to_idx = {v: idx for idx, v in enumerate(lats)}
            lon_to_idx = {v: idx for idx, v in enumerate(lons)}

            grid = np.zeros((len(lats), len(lons)), dtype=bool)
            hot = g_alt[g_alt["cost"] > threshold]
            for row in hot.itertuples(index=False):
                grid[lat_to_idx[row.latitude], lon_to_idx[row.longitude]] = True

            if not grid.any():
                continue

            structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
            labels, num = label(grid, structure=structure)

            for comp in range(1, num + 1):
                rr, cc = np.where(labels == comp)
                if len(rr) < 3:
                    continue

                poly = _component_to_polygon(rr, cc, lats, lons)
                if poly is None or poly.area <= 0:
                    continue

                pts = np.array([(float(lons[c]), float(lats[r])) for r, c in zip(rr, cc)], dtype=float)
                out[i].append(CostObstacle(polygon=poly, altitude_ft=float(alt_ft), points=pts))

    return out
