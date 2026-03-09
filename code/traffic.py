from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .io_data import Aircraft


@dataclass
class EntryExit:
    p_in: np.ndarray
    p_out: np.ndarray


def _inside_sector(lon: float, lat: float, fl: float, sector_ab: list[Polygon | None], a_band: np.ndarray) -> bool:
    if fl <= (a_band[0] - 5) or fl > (a_band[-1] + 5):
        return False
    idx = np.where((a_band - 5 <= fl) & (a_band + 5 > fl))[0]
    if len(idx) == 0:
        return False
    poly = sector_ab[int(idx[0])]
    if poly is None:
        return False
    pt = Point(lon, lat)
    return poly.contains(pt) or poly.touches(pt)


def _interp(p1: np.ndarray, p2: np.ndarray, a: float) -> np.ndarray:
    return p1 + a * (p2 - p1)


def _find_transition(p1: np.ndarray, p2: np.ndarray, sector_ab: list[Polygon | None], a_band: np.ndarray, target_inside: bool) -> np.ndarray:
    lo = 0.0
    hi = 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        pm = _interp(p1, p2, mid)
        in_mid = _inside_sector(pm[1], pm[2], pm[3], sector_ab, a_band)
        if in_mid == target_inside:
            hi = mid
        else:
            lo = mid
    return _interp(p1, p2, hi)


def _entry_exit_for_wp(wp: np.ndarray, sector_ab: list[Polygon | None], a_band: np.ndarray) -> EntryExit | None:
    dense = [wp[0]]
    for i in range(len(wp) - 1):
        p1 = wp[i]
        p2 = wp[i + 1]
        for a in np.linspace(0.05, 0.95, 19):
            dense.append(_interp(p1, p2, float(a)))
        dense.append(p2)

    dense_arr = np.vstack(dense)
    states = np.array([_inside_sector(p[1], p[2], p[3], sector_ab, a_band) for p in dense_arr], dtype=bool)

    if not states.any() or states[0] or states[-1]:
        return None

    idx_in = None
    for i in range(len(states) - 1):
        if (not states[i]) and states[i + 1]:
            idx_in = i
            break
    if idx_in is None:
        return None

    p_in = _find_transition(dense_arr[idx_in], dense_arr[idx_in + 1], sector_ab, a_band, target_inside=True)

    idx_out = None
    for i in range(idx_in + 1, len(states) - 1):
        if states[i] and (not states[i + 1]):
            idx_out = i
            break
    if idx_out is None:
        return None

    p_out = _find_transition(dense_arr[idx_out], dense_arr[idx_out + 1], sector_ab, a_band, target_inside=False)
    return EntryExit(p_in=p_in, p_out=p_out)


def p_in_out(aircraft: list[Aircraft], sector_ab: list[Polygon | None], a_band: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[Aircraft]]:
    sector_polys = [p for p in sector_ab if p is not None]
    if not sector_polys:
        return np.empty((0, 4)), np.empty((0, 4)), []

    sector_big = unary_union(sector_polys)

    candidates: list[Aircraft] = []
    for ac in aircraft:
        line = LineString(ac.wp[:, 1:3])
        ok_horizontal = sector_big.intersects(line)
        max_alt = float(np.max(ac.wp[:, 3]))
        min_alt = float(np.min(ac.wp[:, 3]))
        ok_vertical = not ((max_alt <= (a_band[0] - 5)) or (min_alt > (a_band[-1] + 5)))
        if ok_horizontal and ok_vertical:
            candidates.append(ac)

    p_in_rows: list[np.ndarray] = []
    p_out_rows: list[np.ndarray] = []
    ac_in: list[Aircraft] = []

    for ac in candidates:
        ex = _entry_exit_for_wp(ac.wp, sector_ab, a_band)
        if ex is None:
            continue
        p_in_rows.append(ex.p_in)
        p_out_rows.append(ex.p_out)
        ac_in.append(ac)

    if not p_in_rows:
        return np.empty((0, 4)), np.empty((0, 4)), []

    return np.vstack(p_in_rows), np.vstack(p_out_rows), ac_in
