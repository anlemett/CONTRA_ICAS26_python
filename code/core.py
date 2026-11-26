from __future__ import annotations

from datetime import timedelta

import numpy as np

from .config import Settings
from .flows import Flow, flows_sector_k, trajectories_for_triplet, wij_ini, wj
from .io_data import build_adjacent_sectors, build_main_sector, get_contrail_polygons, read_trajectories
from .mincut import wmincut_wrapper
from .traffic import p_in_out


def _ascr_k(
    sector_ab: list,
    adjacent_ab: list[list[tuple[str, object]]],
    flows_j: list[list[Flow]],
    weather_polygons_t,
    wij: np.ndarray,
    p_in: np.ndarray,
    p_out: np.ndarray,
    aircraft_in,
    a_band: np.ndarray,
    t_index: int,
    time_label: str,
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

            flow_trajectories = []
            if settings.plot_mincut and settings.plot_mincut_trajectories:
                flow_trajectories = trajectories_for_triplet(
                    t_ini=settings.analysis_start_utc.timestamp() + settings.minute_offsets[t_index] * 60,
                    t_fin=(settings.analysis_start_utc.timestamp() + settings.minute_offsets[t_index] * 60) + 3600,
                    p_in=p_in,
                    p_out=p_out,
                    aircraft_in=aircraft_in,
                    a_band=a_band,
                    flows_j=flows_j,
                    target_triplet=flow_match.triplet,
                )

            wmin = wmincut_wrapper(
                sector_polygon=sector_ab[i],
                adjacent_sectors=adjacent_ab[i],
                t_edge=flow_match.T,
                b_edge=flow_match.B,
                cost_obstacles=weather_polygons_t,
                flow_trajectories=flow_trajectories,
                h=float(h),
                t_index=t_index + 1,
                time_label=time_label,
                plot_mincut=settings.plot_mincut,
                plot_mincut_fl=settings.plot_mincut_fl,
                plot_mincut_trajectories=settings.plot_mincut_trajectories,
                plot_contrail_dots=settings.plot_contrail_dots,
                plot_t_b_mincut=settings.plot_t_b_mincut,
                plot_adj_sectors=settings.plot_adj_sectors,
                output_root=settings.output_root,
                nowcast=settings.nowcast,
            )
            afcr = wmin / flow_match.omincut if flow_match.omincut > 0 else np.nan
            m[i, j] = afcr * wij[i, j]

    return float(np.nansum(m))


def run_main(settings: Settings):
    t_vec_ini = [settings.analysis_start_utc + timedelta(minutes=m) for m in settings.minute_offsets]
    t_vec_fin = [t + timedelta(hours=1) for t in t_vec_ini]

    main_sectors = build_main_sector(settings.data_dir, settings.target_fl, settings.main_sector_filename)
    sector_names = [main_sectors[0][0]["properties"].get("DESIGNATOR", settings.main_sector_filename.replace('.geojson', ''))]
    sector_time = settings.sector_time
    sector_data = [main_sectors[0] for _ in sector_time]

    adjacent_sectors = build_adjacent_sectors(settings.data_dir, settings.adjacent_sector_filenames)
    weather = get_contrail_polygons(
        settings.target_fl,
        settings.target_fl,
        settings.analysis_start_utc,
        t_vec_fin[-1],
        settings.data_dir,
        settings.cost_filename,
        settings.cost_threshold,
    )
    aircraft = read_trajectories(settings.data_dir, settings.trajectory_filename)

    n_t = len(weather)
    ascr = [np.full((n_t, 1), np.nan)]

    sectors_t = 0
    wij_prev: np.ndarray | None = None
    triplets: list[tuple[int, int, int]] = []

    sector_ab = []
    adjacent_ab: list[list[tuple[str, object]]] = []
    a_band = np.array([])
    flows_j: list[list[Flow]] = []
    p_in = np.empty((0, 4))
    p_out = np.empty((0, 4))
    ac_in = []

    time_labels = [
        f"{t_vec_ini[i].strftime('%H%M')}-{t_vec_fin[i].strftime('%H%M')}UTC"
        for i in range(len(t_vec_ini))
    ]

    for t in range(n_t):
        hour_slot = sector_time[min(t, len(sector_time) - 1)]
        if hour_slot != sectors_t:
            sectors_t = hour_slot
            sector_data_t = [sector_data[sectors_t - 1]]
            sector_ab, adjacent_ab, a_band, flows_j = flows_sector_k(0, sector_data_t, adjacent_sectors)
            p_in, p_out, ac_in = p_in_out(aircraft, sector_ab, a_band)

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
                adjacent_ab=adjacent_ab,
                flows_j=flows_j,
                weather_polygons_t=weather[t],
                wij=wij,
                p_in=p_in,
                p_out=p_out,
                aircraft_in=ac_in,
                a_band=a_band,
                t_index=t,
                time_label=time_labels[t],
                settings=settings,
                triplets=triplets,
            )
        else:
            ascr[0][t, 0] = np.nan

        wij_prev = wij

    return ascr, sector_names, sector_time, sector_data
