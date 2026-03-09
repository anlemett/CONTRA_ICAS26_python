from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
from code.config import Settings
from code.core import run_main


def main() -> None:
    settings = Settings.from_project_root(PROJECT_ROOT)

    ascr, sector_names, sector_time, _ = run_main(settings)

    table = pd.DataFrame(
        [ascr[0][:, 0]],
        index=sector_names,
        columns=[str(t) for t in sector_time],
    )
    print(table)


if __name__ == "__main__":
    main()
