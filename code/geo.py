from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import linemerge, unary_union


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


def active_features_at_band(sector_features: list[dict], altitude_band: float) -> list[dict]:
    active: list[dict] = []
    for feat in sector_features:
        props = feat["properties"]
        if props["LOWER_LIMIT_VALUE"] < altitude_band < props["UPPER_LIMIT_VALUE"]:
            active.append(feat)
    return active


def feature_boundary_segment_coords(feature: dict) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    coords = feature["geometry"]["coordinates"]
    geom_type = feature["geometry"].get("type", "Polygon")
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    rings = []
    if geom_type == "Polygon":
        rings = [coords[0]]
    elif geom_type == "MultiPolygon":
        rings = [poly[0] for poly in coords if poly]
    for ring in rings:
        for idx in range(len(ring) - 1):
            segments.append(
                (
                    (float(ring[idx][0]), float(ring[idx][1])),
                    (float(ring[idx + 1][0]), float(ring[idx + 1][1])),
                )
            )
    return segments


def shared_boundary_segments_from_features(
    sector_features: list[dict],
    other_features: list[dict],
    altitude_band: float,
) -> list[LineString]:
    sector_active = active_features_at_band(sector_features, altitude_band)
    other_active = active_features_at_band(other_features, altitude_band)
    if not sector_active or not other_active:
        return []

    sector_segments = set()
    for feat in sector_active:
        sector_segments.update(feature_boundary_segment_coords(feat))
    sector_segments_reversed = {(end, start) for start, end in sector_segments}

    shared: list[LineString] = []
    for feat in other_active:
        for seg_coords in feature_boundary_segment_coords(feat):
            if seg_coords in sector_segments or seg_coords in sector_segments_reversed:
                shared.append(LineString(seg_coords))
    return shared


def polygon_vertices(poly: Polygon) -> np.ndarray:
    return np.asarray(poly.exterior.coords[:-1], dtype=float)


def create_edge(vertices: np.ndarray, index: np.ndarray) -> np.ndarray:
    if not np.any(index):
        return np.empty((0, 2), dtype=float)

    idx = np.asarray(index, dtype=bool)
    n = len(idx)

    if idx[0] and idx[-1] and n > 1:
        starts = np.where(np.diff(idx.astype(int)) == 1)[0]
        ends = np.where(np.diff(idx.astype(int)) == -1)[0]
        if len(starts) > 0 and len(ends) > 0:
            s = int(starts[0])
            e = int(ends[0])
            order = np.r_[np.arange(s, n), np.arange(0, e + 1)]
            return vertices[order]

    return vertices[idx]


def _geom_to_coords(geom) -> np.ndarray:
    if geom.is_empty:
        return np.empty((0, 2), dtype=float)
    if isinstance(geom, LineString):
        return np.asarray(geom.coords, dtype=float)
    if isinstance(geom, MultiLineString):
        merged = linemerge(geom)
        if isinstance(merged, LineString):
            return np.asarray(merged.coords, dtype=float)
        geoms = list(merged.geoms) if hasattr(merged, 'geoms') else list(geom.geoms)
        if not geoms:
            return np.empty((0, 2), dtype=float)
        longest = max(geoms, key=lambda g: g.length)
        return np.asarray(longest.coords, dtype=float)
    return np.empty((0, 2), dtype=float)


def shared_boundary_edge(sector_poly: Polygon, other_poly: Polygon | None) -> np.ndarray:
    if other_poly is None:
        return np.empty((0, 2), dtype=float)
    inter = sector_poly.boundary.intersection(other_poly.boundary)
    return _geom_to_coords(inter)


def shared_boundary_edges_from_features(
    sector_features: list[dict],
    other_features: list[dict],
    altitude_band: float,
) -> list[np.ndarray]:
    shared_lines = shared_boundary_segments_from_features(sector_features, other_features, altitude_band)
    if not shared_lines:
        return []

    merged_input = unary_union(shared_lines)
    if isinstance(merged_input, LineString):
        edges = [np.asarray(merged_input.coords, dtype=float)]
    else:
        merged = linemerge(merged_input)
        if isinstance(merged, LineString):
            edges = [np.asarray(merged.coords, dtype=float)]
        elif isinstance(merged, MultiLineString):
            edges = [np.asarray(line.coords, dtype=float) for line in merged.geoms if len(line.coords) >= 2]
        else:
            edges = []

    edges.sort(key=lambda arr: (-float(np.mean(arr[:, 1])), float(np.mean(arr[:, 0]))))
    return edges


def shared_boundary_edge_from_features(
    sector_features: list[dict],
    other_features: list[dict],
    altitude_band: float,
) -> np.ndarray:
    edges = shared_boundary_edges_from_features(sector_features, other_features, altitude_band)
    if not edges:
        return np.empty((0, 2), dtype=float)
    if len(edges) == 1:
        return edges[0]
    return max(edges, key=lambda arr: LineString(arr).length)


def _ordered_mask_indices(index: np.ndarray) -> np.ndarray:
    idx = np.asarray(index, dtype=bool)
    if not np.any(idx):
        return np.empty(0, dtype=int)

    n = len(idx)
    true_idx = np.flatnonzero(idx)
    if idx[0] and idx[-1] and n > 1:
        starts = np.where(np.diff(idx.astype(int)) == 1)[0] + 1
        ends = np.where(np.diff(idx.astype(int)) == -1)[0]
        if len(starts) > 0 and len(ends) > 0:
            s = int(starts[0])
            e = int(ends[0])
            return np.r_[np.arange(s, n), np.arange(0, e + 1)]
    return true_idx


def _boundary_arc(vertices: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
    n = len(vertices)
    if n == 0:
        return np.empty((0, 2), dtype=float)
    if start_idx <= end_idx:
        return vertices[start_idx : end_idx + 1]
    return np.vstack([vertices[start_idx:], vertices[: end_idx + 1]])


def geographic_top_bottom_edges(sector_poly: Polygon, s_edge: np.ndarray, d_edge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vertices = polygon_vertices(sector_poly)
    if len(s_edge) == 0 or len(d_edge) == 0 or len(vertices) == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)

    s_line = LineString(s_edge)
    d_line = LineString(d_edge)
    tol = 1e-9
    s_mask = np.array([s_line.distance(Point(float(x), float(y))) <= tol for x, y in vertices], dtype=bool)
    d_mask = np.array([d_line.distance(Point(float(x), float(y))) <= tol for x, y in vertices], dtype=bool)

    s_idx = _ordered_mask_indices(s_mask)
    d_idx = _ordered_mask_indices(d_mask)
    if len(s_idx) == 0 or len(d_idx) == 0:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)

    arc1 = _boundary_arc(vertices, int(s_idx[-1]), int(d_idx[0]))
    arc2 = _boundary_arc(vertices, int(d_idx[-1]), int(s_idx[0]))

    arcs = [arc for arc in (arc1, arc2) if len(arc) >= 2]
    if len(arcs) != 2:
        return arc1, arc2

    mean_lat_0 = float(np.mean(arcs[0][:, 1]))
    mean_lat_1 = float(np.mean(arcs[1][:, 1]))
    if mean_lat_0 >= mean_lat_1:
        return arcs[0], arcs[1]
    return arcs[1], arcs[0]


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
        out[i] = bnd.distance(pt) <= tol
    return out


def combinations2(items: Iterable[int]) -> list[tuple[int, int]]:
    return list(combinations(items, 2))
