from __future__ import annotations

import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path


def _threshold_folder_name(threshold: float) -> str:
    text = format(threshold, "g")
    return f"threshold_{text.replace('.', 'p')}"


@dataclass(frozen=True)
class Settings:
    case_name: str
    data_dir: Path
    output_root: Path
    target_fl: int
    target_fls: tuple[int, ...]
    analysis_start_utc: datetime
    plot_mincut: bool = True
    plot_mincut_fl: int | None = None
    plot_mincut_trajectories: bool = False
    plot_contrail_dots: bool = True
    plot_t_b_mincut: bool = True
    plot_adj_sectors: bool = True
    nowcast: bool = True
    main_sector_filename: str = ""
    adjacent_sector_filenames: tuple[str, ...] = ()
    trajectory_filename: str = ""
    cost_filename: str = ""
    cost_threshold: float = 0.0
    minute_offsets: tuple[int, ...] = (0, 60)

    @property
    def sector_time(self) -> list[int]:
        return list(range(1, len(self.minute_offsets) + 1))

    def for_target_fl(self, target_fl: int) -> "Settings":
        plot_mincut_fl = self.plot_mincut_fl
        if len(self.target_fls) > 1 and plot_mincut_fl is None:
            plot_mincut_fl = target_fl
        return replace(self, target_fl=target_fl, plot_mincut_fl=plot_mincut_fl)

    @staticmethod
    def from_project_root(project_root: Path) -> "Settings":
        case_name = os.getenv("CONTRA_CASE", "SOUTH").upper()
        supported_cases = {"SOUTH", "NORTH"}
        if case_name not in supported_cases:
            raise ValueError(
                f"Unsupported CONTRA_CASE '{case_name}'. Expected one of: {sorted(supported_cases)}"
            )

        env_data_dir = os.getenv("CONTRA_DATA_DIR")
        default_data_dir = project_root / "code_input" / case_name
        data_dir = Path(env_data_dir) if env_data_dir else default_data_dir
        case_output_root = project_root / "figures" / "mincut" / case_name

        case_defaults = {
            "SOUTH": {
                "target_fls": (380,),
                "plot_mincut_fl": None,
                "main_sector_filename": "ESMM31.geojson",
                "adjacent_sector_filenames": (
                    "ESMM41.geojson",
                    "ESMM53.geojson",
                    "ESMM54.geojson",
                    "ESMM61.geojson",
                    "ESMM91.geojson",
                    "ESMMW1.geojson",
                    "KOBENHAVN_UA.geojson",
                    "KOBENHAVN_UC.geojson",
                    "KOBENHAVN_UV.geojson",
                ),
                "trajectory_filename": "original_all_flights_in_ESMM31_day28_extended.csv",
                "cost_filename": "grid_era5_smoothed_day28_ESMM31.csv",
                "cost_threshold": 0.7, #default: 0.7
                "analysis_start_utc": datetime(2024, 1, 28, 18, 0, 0, tzinfo=timezone.utc),
                "minute_offsets": (0, 60),
            },
            "NORTH": {
                "target_fls": (200, 210, 220, 230, 240, 250, 260, 270, 280, 290, 300, 310, 320, 330, 340, 350, 360),
                "plot_mincut_fl": None,
                "main_sector_filename": "ESOS_K1.geojson",
                "adjacent_sector_filenames": (
                    "POLARIS_CTA_3.geojson",
                    "POLARIS_CTA_23.geojson",
                    "POLARIS_CTA_17.geojson",
                    "POLARIS_CTA_15.geojson",
                    "Silver1.geojson",
                    "Silver2.geojson",
                    "ESOS_F1.geojson",
                    "ESOS_N1.geojson",
                    "EF_ACC_G.geojson",
                    "EF_ACC_H.geojson",
                    "EF_ACC_J.geojson",
                    "EF_ACC_V.geojson",
                ),
                "trajectory_filename": "original_all_flights_in_ESOSK1_day21.csv",
                "cost_filename": "grid_era5_day21_ESOSK1_smooth.csv",
                "cost_threshold": 0.2, #default: 0.2
                "analysis_start_utc": datetime(2024, 1, 21, 11, 0, 0, tzinfo=timezone.utc),
                "minute_offsets": (0, 60),
            },
        }
        defaults = case_defaults[case_name]

        env_target_fls = os.getenv("CONTRA_TARGET_FLS")
        if env_target_fls:
            target_fls = tuple(int(x.strip()) for x in env_target_fls.split(",") if x.strip())
        else:
            target_fls = defaults["target_fls"]
        if not target_fls:
            raise ValueError("CONTRA_TARGET_FLS must define at least one flight level")

        default_plot_mincut_fl = defaults["plot_mincut_fl"]
        env_plot_mincut_fl = os.getenv("CONTRA_PLOT_MINCUT_FL")
        plot_mincut_fl = default_plot_mincut_fl if env_plot_mincut_fl is None else int(env_plot_mincut_fl)

        env_target_fl = os.getenv("CONTRA_TARGET_FL")
        target_fl = int(env_target_fl) if env_target_fl else int(target_fls[0])

        cost_threshold = float(os.getenv("CONTRA_COST_THRESHOLD", str(defaults["cost_threshold"])))
        output_root = case_output_root / _threshold_folder_name(cost_threshold)

        return Settings(
            case_name=case_name,
            data_dir=data_dir,
            output_root=output_root,
            target_fl=target_fl,
            target_fls=target_fls,
            plot_mincut=os.getenv("CONTRA_PLOT_MINCUT", "1") not in {"0", "false", "False"},
            plot_mincut_fl=plot_mincut_fl,
            plot_mincut_trajectories=os.getenv("CONTRA_PLOT_MINCUT_TRAJECTORIES", "0") in {"1", "true", "True"},
            plot_contrail_dots=os.getenv("CONTRA_PLOT_CONTRAIL_DOTS", "1") in {"1", "true", "True"},
            plot_t_b_mincut=os.getenv("CONTRA_PLOT_T_B_MINCUT", "1") in {"1", "true", "True"},
            plot_adj_sectors=os.getenv("CONTRA_PLOT_ADJ_SECTORS", "1") in {"1", "true", "True"},
            nowcast=os.getenv("CONTRA_NOWCAST", "1") in {"1", "true", "True"},
            main_sector_filename=defaults["main_sector_filename"],
            adjacent_sector_filenames=defaults["adjacent_sector_filenames"],
            trajectory_filename=defaults["trajectory_filename"],
            cost_filename=defaults["cost_filename"],
            cost_threshold=cost_threshold,
            analysis_start_utc=defaults["analysis_start_utc"],
            minute_offsets=defaults["minute_offsets"],
        )


