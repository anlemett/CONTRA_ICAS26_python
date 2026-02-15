from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    output_root: Path
    target_fl: int = 380
    plot_mincut: bool = True
    plot_mincut_fl: int | None = 380
    nowcast: bool = True

    @staticmethod
    def from_project_root(project_root: Path) -> "Settings":
        env_data_dir = os.getenv("CONTRA_DATA_DIR")
        default_data_dir = project_root / "code_input"
        data_dir = Path(env_data_dir) if env_data_dir else default_data_dir
        output_root = project_root / "figures" / "mincut"

        return Settings(
            data_dir=data_dir,
            output_root=output_root,
            target_fl=int(os.getenv("CONTRA_TARGET_FL", "380")),
            plot_mincut=os.getenv("CONTRA_PLOT_MINCUT", "1") not in {"0", "false", "False"},
            plot_mincut_fl=int(os.getenv("CONTRA_PLOT_MINCUT_FL", "380")),
            nowcast=os.getenv("CONTRA_NOWCAST", "1") in {"1", "true", "True"},
        )
