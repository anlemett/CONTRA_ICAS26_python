from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from .config import Settings
from .flows import Flow, flows_sector_k, wij_ini, wj
from .io_data import build_adjacent_sectors, build_main_sector, get_contrail_polygons, read_trajectories
from .mincut import wmincut_wrapper
from .traffic import p_in_out


def _ascr_k(
    sector_ab: list,
    flows_j: list[list[Flow]],
    weather_polygons_t,
    wij: np.ndarray,
    a_band: np.ndarray,
    t_index: int,
    settings: Settings,
    triplets: list[tuple[int, int, int]],
) -> float:
    m = np.full_like(wij, np.nan, dtype=float)

    for i in range(wij.shape[0]):
        if np.sum(wij[i, :]) <= 0 or not flows_j[i] or sector_ab[i] is None:
            continue

        h = a_band[i]
        for j in np.where(wij[i, :] > 0)[0]:
            flow_match = None
            for f in flows_j[i]:
                if f.triplet == triplets[j]:
                    flow_match = f
                    break
            if flow_match is None:
                continue

            if weather_polygons_t:
                polys = [w.polygon for w in weather_polygons_t]
                wmin = wmincut_wrapper(
                    sector_polygon=sector_ab[i],
                    t_edge=flow_match.T,
                    b_edge=flow_match.B,
                    cost_polygons=polys,
                    h=float(h),
                    t_index=t_index + 1,
                    plot_mincut=settings.plot_mincut,
                    plot_mincut_fl=settings.plot_mincut_fl,
                    output_root=settings.output_root,
                    nowcast=settings.nowcast,
                )
                afcr = wmin / flow_match.omincut if flow_match.omincut > 0 else np.nan
            else:
                afcr = 1.0

            m[i, j] = afcr * wij[i, j]

    return float(np.nansum(m))


def run_main(settings: Settings):
    t0 = datetime(2024, 1, 28, 18, 0, 0, tzinfo=timezone.utc)
    minute_vec = [0, 60]

    t_vec_ini = [t0 + timedelta(minutes=m) for m in minute_vec]
    t_vec_fin = [t + timedelta(hours=1) for t in t_vec_ini]

    main_sectors = build_main_sector(settings.data_dir, settings.target_fl)
    sector_names = [main_sectors[0][0]["properties"].get("DESIGNATOR", "ESMM31")]
    sector_time = [1, 2]
    sector_data = [main_sectors[0], main_sectors[0]]

    adjacent_sectors = build_adjacent_sectors(settings.data_dir)
    weather = get_contrail_polygons(settings.target_fl, settings.target_fl, t0, t_vec_fin[-1], settings.data_dir)
    aircraft = read_trajectories(settings.data_dir)

    n_t = len(weather)
    ascr = [np.full((n_t, 1), np.nan)]

    sectors_t = 0
    wij_prev: np.ndarray | None = None
    triplets: list[tuple[int, int, int]] = []

    sector_ab = []
    a_band = np.array([])
    flows_j: list[list[Flow]] = []
    p_in = np.empty((0, 4))
    p_out = np.empty((0, 4))

    for t in range(n_t):
        hour_slot = sector_time[min(t, len(sector_time) - 1)]
        if hour_slot != sectors_t:
            sectors_t = hour_slot
            sector_data_t = [sector_data[sectors_t - 1]]
            sector_ab, a_band, flows_j = flows_sector_k(0, sector_data_t, adjacent_sectors)
            p_in, p_out, _ = p_in_out(aircraft, sector_ab, a_band)

            if not triplets:
                wij_prev, triplets = wij_ini(flows_j)

        _, wij, total_ac = wj(
            t_vec_ini[min(t, len(t_vec_ini) - 1)].timestamp(),
            t_vec_fin[min(t, len(t_vec_fin) - 1)].timestamp(),
            p_in,
            p_out,
            a_band,
            flows_j,
            triplets=triplets,
        )

        if total_ac == 0 and wij_prev is not None:
            wij = wij_prev

        if triplets:
            ascr[0][t, 0] = _ascr_k(
                sector_ab=sector_ab,
                flows_j=flows_j,
                weather_polygons_t=weather[t],
                wij=wij,
                a_band=a_band,
                t_index=t,
                settings=settings,
                triplets=triplets,
            )
        else:
            ascr[0][t, 0] = np.nan

        wij_prev = wij

    return ascr, sector_names, sector_time, sector_data

