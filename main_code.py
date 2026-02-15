from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_ROOT / "code"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from config import Settings
from core import run_main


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
