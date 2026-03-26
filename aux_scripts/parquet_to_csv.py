from __future__ import annotations

import argparse
from pathlib import Path

try:
    import pandas as pd
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "pandas is required. Install it in your environment before running this script."
    ) from exc


# DEFAULT_INPUT = Path("data_raw/grid_era5_day21_ESOSK1_smooth.parquet")
# DEFAULT_OUTPUT = Path("data_raw/grid_era5_day21_ESOSK1_smooth.csv")
DEFAULT_INPUT = Path("data_raw/grid_era5_smoothed_day28_ESMM31.parquet")
DEFAULT_OUTPUT = Path("data_raw/grid_era5_smoothed_day28_ESMM31.csv")


def convert_parquet_to_csv(input_path: Path, output_path: Path) -> None:
    table = pd.read_parquet(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert the ESMM31 day-28 ERA5 parquet grid to CSV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input parquet file. Default: data_raw/grid_era5_smoothed_day28_ESMM31.parquet",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output CSV file. Default: data_raw/grid_era5_smoothed_day28_ESMM31.csv",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    convert_parquet_to_csv(args.input, args.output)
    print(f"Converted {args.input} -> {args.output}")


if __name__ == "__main__":
    main()
