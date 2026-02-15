
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union


@dataclass
class Flow:
    triplet: tuple[int, int, int]
    S: np.ndarray
    D: np.ndarray
    T: np.ndarray
    B: np.ndarray
    omincut: float


def polygon_from_feature(feature: dict) -> Polygon:
    coords = feature["geometry"]["coordinates"]
    ring = np.asarray(coords[0], dtype=float)
    return Polygon(ring)


def sector_polygon_at_band(sector_features: list[dict], altitude_band: float) -> Polygon | None:
    polys: list[Polygon] = []
    for feat in sector_features:
        props = feat["properties"]
        if props["LOWER_LIMIT_VALUE"] < altitude_band < props["UPPER_LIMIT_VALUE"]:
            polys.append(polygon_from_feature(feat))

    if not polys:
        return None

    merged = unary_union(polys)
    if merged.geom_type == "Polygon":
        return merged
    if merged.geom_type == "MultiPolygon":
        return max(merged.geoms, key=lambda g: g.area)
    return None


def sector_and_adjacent_polygons(
    main_sectors: list[list[dict]],
    adjacent_sectors: list[list[dict]],
    altitude_band: float,
) -> tuple[list[Polygon | None], list[Polygon | None]]:
    sectors = [sector_polygon_at_band(sec, altitude_band) for sec in main_sectors]
    adj = [sector_polygon_at_band(sec, altitude_band) for sec in adjacent_sectors]
    return sectors, adj


def polygon_vertices(poly: Polygon) -> np.ndarray:
    return np.asarray(poly.exterior.coords[:-1], dtype=float)


def create_edge(vertices: np.ndarray, index: np.ndarray) -> np.ndarray:
    if not np.any(index):
        return np.empty((0, 2), dtype=float)

    idx = np.asarray(index, dtype=bool)
    n = len(idx)

    if idx[0] and idx[-1] and n > 1:
        # MATLAB equivalent:
        # index2 = [find(diff(index)==1):n, 1:find(diff(index)==-1)]
        starts = np.where(np.diff(idx.astype(int)) == 1)[0]
        ends = np.where(np.diff(idx.astype(int)) == -1)[0]
        if len(starts) > 0 and len(ends) > 0:
            s = int(starts[0])  # keep MATLAB's first-match behavior
            e = int(ends[0])
            order = np.r_[np.arange(s, n), np.arange(0, e + 1)]
            return vertices[order]

    return vertices[idx]


def top_bottom_index(index_s: np.ndarray, index_d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(index_s)
    t_index = np.zeros(n, dtype=bool)
    b_index = np.zeros(n, dtype=bool)

    diff_s = np.diff(index_s.astype(int))
    diff_d = np.diff(index_d.astype(int))

    ini_t = np.where(diff_s == -1)[0]
    ini_t = int(ini_t[0]) if len(ini_t) else n - 1
    fin_t = np.where(diff_d == 1)[0]
    fin_t = int(fin_t[0] + 1) if len(fin_t) else 0

    if ini_t <= fin_t:
        t_index[ini_t : fin_t + 1] = True
    else:
        t_index[: fin_t + 1] = True
        t_index[ini_t:] = True

    ini_b = np.where(diff_d == -1)[0]
    ini_b = int(ini_b[0]) if len(ini_b) else n - 1
    fin_b = np.where(diff_s == 1)[0]
    fin_b = int(fin_b[0] + 1) if len(fin_b) else 0

    if ini_b <= fin_b:
        b_index[ini_b : fin_b + 1] = True
    else:
        b_index[: fin_b + 1] = True
        b_index[ini_b:] = True

    return t_index, b_index

def line_intersection_points(a: np.ndarray, b: np.ndarray) -> list[tuple[float, float]]:
    if len(a) < 2 or len(b) < 2:
        return []

    la = LineString(a)
    lb = LineString(b)
    inter = la.intersection(lb)

    if inter.is_empty:
        return []

    if inter.geom_type == "Point":
        return [(inter.x, inter.y)]
    if inter.geom_type == "MultiPoint":
        return [(p.x, p.y) for p in inter.geoms]
    if inter.geom_type == "LineString":
        coords = list(inter.coords)
        return [coords[0], coords[-1]]

    pts: list[tuple[float, float]] = []
    if hasattr(inter, "geoms"):
        for g in inter.geoms:
            if g.geom_type == "Point":
                pts.append((g.x, g.y))
            elif g.geom_type == "LineString":
                cs = list(g.coords)
                pts.extend([cs[0], cs[-1]])
    return pts


def intersection_distance_to_start(line: np.ndarray, point: tuple[float, float]) -> float:
    p0 = line[0]
    return float(np.linalg.norm(np.asarray(point) - p0))


def all_triplets(flows_j: list[list[Flow]]) -> list[tuple[int, int, int]]:
    uniq: list[tuple[int, int, int]] = []
    seen = set()
    for flow_band in flows_j:
        for flow in flow_band:
            if flow.triplet not in seen:
                seen.add(flow.triplet)
                uniq.append(flow.triplet)
    return uniq


def edge_membership(vertices: np.ndarray, poly: Polygon | None) -> np.ndarray:
    if poly is None:
        return np.zeros(len(vertices), dtype=bool)
    out = np.zeros(len(vertices), dtype=bool)
    bnd = poly.boundary
    tol = 1e-9
    for i, (x, y) in enumerate(vertices):
        pt = Point(x, y)
        # Match MATLAB edge logic more closely: edges are shared boundaries,
        # not arbitrary points inside neighboring sectors.
        out[i] = bnd.distance(pt) <= tol
    return out


def combinations2(items: Iterable[int]) -> list[tuple[int, int]]:
    return list(combinations(items, 2))
