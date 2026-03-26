from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Point

from .io_data import Aircraft
from .geo import (
    Flow,
    all_triplets,
    combinations2,
    geographic_top_bottom_edges,
    sector_and_adjacent_polygons,
    shared_boundary_edges_from_features,
)
from .mincut import omincut


def _feature_name(features: list[dict], fallback: str) -> str:
    if not features:
        return fallback
    props = features[0].get("properties", {})
    return str(props.get("DESIGNATOR") or fallback)


def flows_sector_k(k: int, main_sectors: list[list[dict]], adjacent_sectors: list[list[dict]]) -> tuple[list, list[list[tuple[str, object]]], np.ndarray, list[list[Flow]]]:
    sector_k = main_sectors[k]
    low_lim = min(f["properties"]["LOWER_LIMIT_VALUE"] for f in sector_k)
    upp_lim = max(f["properties"]["UPPER_LIMIT_VALUE"] for f in sector_k)

    a_band = np.arange(0, 601, 10)
    a_band = a_band[(a_band > low_lim) & (a_band < upp_lim)]

    n_sec = len(main_sectors)
    n_adj = len(adjacent_sectors)
    sector_ab: list = [None for _ in range(len(a_band))]
    adjacent_ab: list[list[tuple[str, object]]] = [[] for _ in range(len(a_band))]
    flows_j: list[list[Flow]] = [[] for _ in range(len(a_band))]

    adjacent_names = [
        _feature_name(features, f"adjacent_{idx + 1}")
        for idx, features in enumerate(adjacent_sectors)
    ]

    for i, band in enumerate(a_band):
        sectors_pgon, adj_pgon = sector_and_adjacent_polygons(main_sectors, adjacent_sectors, float(band))
        sector_poly = sectors_pgon[k]
        sector_ab[i] = sector_poly
        if sector_poly is None:
            continue

        adjacent_ab[i] = [
            (adjacent_names[n], adj_pgon[n])
            for n in range(n_adj)
            if adj_pgon[n] is not None
        ]

        edge_geoms: dict[int, np.ndarray] = {}
        next_edge_id = 1
        for n in range(n_sec):
            if n == k:
                continue
            for edge in shared_boundary_edges_from_features(main_sectors[k], main_sectors[n], float(band)):
                if len(edge) >= 2:
                    edge_geoms[next_edge_id] = edge
                    next_edge_id += 1
        for n in range(n_adj):
            for edge in shared_boundary_edges_from_features(main_sectors[k], adjacent_sectors[n], float(band)):
                if len(edge) >= 2:
                    edge_geoms[next_edge_id] = edge
                    next_edge_id += 1

        all_edges = sorted(edge_geoms)
        if len(all_edges) < 2:
            continue

        forward_flows: list[Flow] = []
        reverse_flows: list[Flow] = []
        for e1, e2 in combinations2(all_edges):
            s_edge = edge_geoms[e1]
            d_edge = edge_geoms[e2]
            t_edge, b_edge = geographic_top_bottom_edges(sector_poly, s_edge, d_edge)

            om = omincut(sector_poly, t_edge, b_edge)
            triplet_f = (k + 1, e1, e2)
            triplet_r = (k + 1, e2, e1)

            forward_flows.append(Flow(triplet=triplet_f, S=s_edge, D=d_edge, T=t_edge, B=b_edge, omincut=om))
            reverse_flows.append(Flow(triplet=triplet_r, S=d_edge, D=s_edge, T=b_edge, B=t_edge, omincut=om))

        flows_j[i] = forward_flows + reverse_flows

    return sector_ab, adjacent_ab, a_band, flows_j


def wij_ini(flows_j: list[list[Flow]]) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    triplets = all_triplets(flows_j)
    nab = len(flows_j)
    ntri = len(triplets)
    wij = np.ones((nab, ntri), dtype=float)

    for i, band_flows in enumerate(flows_j):
        if not band_flows:
            wij[i, :] = 0.0
            continue
        band_trips = {f.triplet for f in band_flows}
        for j, tri in enumerate(triplets):
            if tri not in band_trips:
                wij[i, j] = 0.0

    s = float(np.sum(wij))
    if s > 0:
        wij /= s
    return wij, triplets


def _edge_intersection(line: LineString, edge: np.ndarray, p0: np.ndarray):
    if len(edge) == 0:
        return None
    if len(edge) == 1:
        pt = np.array(edge[0], dtype=float)
        return pt if line.distance(Point(float(pt[0]), float(pt[1]))) < 1e-8 else None
    inter = line.intersection(LineString(edge))
    if inter.is_empty:
        return None
    pts: list[np.ndarray] = []
    if inter.geom_type == "Point":
        pts.append(np.array([inter.x, inter.y], dtype=float))
    elif inter.geom_type == "MultiPoint":
        pts.extend(np.array([p.x, p.y], dtype=float) for p in inter.geoms)
    elif inter.geom_type == "LineString":
        coords = list(inter.coords)
        pts.append(np.array(coords[0], dtype=float))
        pts.append(np.array(coords[-1], dtype=float))
    elif hasattr(inter, "geoms"):
        for g in inter.geoms:
            if g.geom_type == "Point":
                pts.append(np.array([g.x, g.y], dtype=float))
            elif g.geom_type == "LineString":
                coords = list(g.coords)
                pts.append(np.array(coords[0], dtype=float))
                pts.append(np.array(coords[-1], dtype=float))

    if not pts:
        return None
    d = [float(np.linalg.norm(pt - p0)) for pt in pts]
    return pts[int(np.argmin(d))]


def _find_ac_triplet(p_in: np.ndarray, p_out: np.ndarray, a_band: np.ndarray, flows_j: list[list[Flow]]):
    h = 0.5 * (p_in[3] + p_out[3])
    idx = np.where((a_band >= (h - 5)) & (a_band <= (h + 5)))[0]
    if len(idx) == 0:
        return None

    i_band = int(idx[0])
    flow = flows_j[i_band]
    if not flow:
        return None

    lon_in = float(p_in[1])
    lat_in = float(p_in[2])
    lon_out = float(p_out[1])
    lat_out = float(p_out[2])

    if abs(lon_out - lon_in) < 1e-9:
        x = np.array([lon_in, lon_in], dtype=float)
        y = np.array([lat_in, lat_out], dtype=float)
    else:
        a = (lat_out - lat_in) / (lon_out - lon_in)
        b = lat_in - a * lon_in
        x = np.array([0.0, 30.0], dtype=float)
        y = a * x + b

    line = LineString(np.column_stack([x, y]))
    half = len(flow) // 2
    p0 = np.array([lon_in, lat_in], dtype=float)

    for j in range(half):
        ps = _edge_intersection(line, flow[j].S, p0)
        if ps is None:
            continue
        pd = _edge_intersection(line, flow[j].D, p0)
        if pd is None:
            continue

        tri_idx = j if np.linalg.norm(ps - p0) < np.linalg.norm(pd - p0) else j + half
        return i_band, flow[tri_idx].triplet

    pin_pt = Point(lon_in, lat_in)
    pout_pt = Point(lon_out, lat_out)
    best_idx = None
    best_cost = float("inf")

    for idx_flow, f in enumerate(flow):
        if len(f.S) == 0 or len(f.D) == 0:
            continue

        if len(f.S) == 1:
            ds = pin_pt.distance(Point(float(f.S[0, 0]), float(f.S[0, 1])))
        else:
            ds = pin_pt.distance(LineString(f.S))

        if len(f.D) == 1:
            dd = pout_pt.distance(Point(float(f.D[0, 0]), float(f.D[0, 1])))
        else:
            dd = pout_pt.distance(LineString(f.D))

        cost = float(ds + dd)
        if cost < best_cost:
            best_cost = cost
            best_idx = idx_flow

    if best_idx is not None:
        return i_band, flow[best_idx].triplet

    return None


def trajectories_for_triplet(
    t_ini: float,
    t_fin: float,
    p_in: np.ndarray,
    p_out: np.ndarray,
    aircraft_in: list[Aircraft],
    a_band: np.ndarray,
    flows_j: list[list[Flow]],
    target_triplet: tuple[int, int, int],
) -> list[np.ndarray]:
    if len(p_in) == 0 or not aircraft_in:
        return []

    ac_idx = (t_ini <= p_out[:, 0]) & (t_fin >= p_in[:, 0])
    p_in_t = p_in[ac_idx]
    p_out_t = p_out[ac_idx]
    ac_t = [aircraft_in[i] for i, keep in enumerate(ac_idx) if keep]

    trajectories: list[np.ndarray] = []
    for row_in, row_out, ac in zip(p_in_t, p_out_t, ac_t):
        found = _find_ac_triplet(row_in, row_out, a_band, flows_j)
        if found is None:
            continue
        _, tri = found
        if tri != target_triplet:
            continue

        wp = ac.wp
        inside = wp[(wp[:, 0] > row_in[0]) & (wp[:, 0] < row_out[0]), 1:3]
        segment = np.vstack([row_in[1:3], inside, row_out[1:3]])
        if len(segment) >= 2:
            dedup = [segment[0]]
            for pt in segment[1:]:
                if not np.allclose(pt, dedup[-1], atol=1e-9):
                    dedup.append(pt)
            if len(dedup) >= 2:
                trajectories.append(np.asarray(dedup, dtype=float))

    return trajectories


def wj(
    t_ini: float,
    t_fin: float,
    p_in: np.ndarray,
    p_out: np.ndarray,
    a_band: np.ndarray,
    flows_j: list[list[Flow]],
    triplets: list[tuple[int, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    triplets_ref = triplets if triplets is not None else all_triplets(flows_j)
    ntri = len(triplets_ref)
    nab = len(a_band)
    wij = np.zeros((nab, ntri), dtype=float)

    if len(p_in) == 0:
        return np.zeros(ntri, dtype=float), wij, 0

    ac_idx = (t_ini <= p_out[:, 0]) & (t_fin >= p_in[:, 0])
    p_in_t = p_in[ac_idx]
    p_out_t = p_out[ac_idx]

    for row_in, row_out in zip(p_in_t, p_out_t):
        found = _find_ac_triplet(row_in, row_out, a_band, flows_j)
        if found is None:
            continue
        i_band, tri = found
        if tri in triplets_ref:
            tri_idx = triplets_ref.index(tri)
            wij[i_band, tri_idx] += 1.0

    total_ac = int(np.sum(wij))
    if total_ac == 0:
        return np.zeros(ntri, dtype=float), wij, 0

    wj_vec = np.sum(wij, axis=0) / total_ac
    wij = wij / total_ac
    return wj_vec, wij, total_ac
