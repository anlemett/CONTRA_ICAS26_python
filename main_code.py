from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
from code.config import Settings
from code.core import run_main

#CONTRA_CASE = "SOUTH"
#LOWER_FL = 380 #370
#UPPER_FL = 380 #410
CONTRA_CASE = "NORTH"
LOWER_FL = 330 #200
UPPER_FL = 330 #400
PLOT_MINCUT_TRAJECTORIES = False
PLOT_CONTRAIL_DOTS = False
PLOT_T_B_MINCUT = True
PLOT_ADJ_SECTORS = False

def main() -> None:
    os.environ["CONTRA_CASE"] = CONTRA_CASE
    os.environ["CONTRA_PLOT_MINCUT_TRAJECTORIES"] = "1" if PLOT_MINCUT_TRAJECTORIES else "0"
    os.environ["CONTRA_PLOT_CONTRAIL_DOTS"] = "1" if PLOT_CONTRAIL_DOTS else "0"
    os.environ["CONTRA_PLOT_T_B_MINCUT"] = "1" if PLOT_T_B_MINCUT else "0"
    os.environ["CONTRA_PLOT_ADJ_SECTORS"] = "1" if PLOT_ADJ_SECTORS else "0"
    if LOWER_FL is not None or UPPER_FL is not None:
        if LOWER_FL is None or UPPER_FL is None:
            raise ValueError("Set both LOWER_FL and UPPER_FL, or leave both as None.")
        if LOWER_FL > UPPER_FL:
            raise ValueError("LOWER_FL must be less than or equal to UPPER_FL.")
        if LOWER_FL % 10 != 0 or UPPER_FL % 10 != 0:
            raise ValueError("LOWER_FL and UPPER_FL must be multiples of 10.")
        fl_values = ",".join(str(fl) for fl in range(LOWER_FL, UPPER_FL + 10, 10))
        os.environ["CONTRA_TARGET_FLS"] = fl_values
    settings = Settings.from_project_root(PROJECT_ROOT)

    rows: list[list[float]] = []
    index: list[str] = []
    columns: list[str] | None = None

    for fl in settings.target_fls:
        fl_settings = settings.for_target_fl(fl)
        ascr, sector_names, sector_time, _ = run_main(fl_settings)
        rows.append(ascr[0][:, 0].tolist())
        if len(settings.target_fls) == 1:
            index.append(sector_names[0])
        else:
            index.append(f"{sector_names[0]} FL{fl}")
        if columns is None:
            columns = [str(t) for t in sector_time]

    table = pd.DataFrame(rows, index=index, columns=columns)
    print(table)


if __name__ == "__main__":
    main()
