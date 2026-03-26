from __future__ import annotations

import argparse
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "matplotlib is required. Install it in your conda environment."
    ) from exc

try:
    import pandas as pd
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "pandas is required. Install it in your conda environment."
    ) from exc


DEFAULT_INPUT = Path("data_raw/grid_era5_smoothed_day28_ESMM31.parquet")
NUMERIC_COLUMNS = ("latitude", "longitude", "cost", "altitude")


def read_input_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, dtype={"timestamp": "string"})
    raise ValueError(f"Unsupported input format: {path.suffix}")


def to_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(series.astype("string").str.replace(",", ".", regex=False), errors="coerce")


def build_cost_matrix(table: pd.DataFrame) -> tuple[pd.DataFrame, str, float]:
    required_columns = {"timestamp", *NUMERIC_COLUMNS}
    missing_columns = sorted(required_columns.difference(table.columns))
    if missing_columns:
        missing_str = ", ".join(missing_columns)
        raise ValueError(f"Missing required columns: {missing_str}")

    working = table.copy()
    working["timestamp"] = working["timestamp"].astype("string")
    for column in NUMERIC_COLUMNS:
        working[column] = to_numeric(working[column])

    valid = working["timestamp"].notna()
    for column in NUMERIC_COLUMNS:
        valid &= working[column].notna()

    filtered = working.loc[valid].copy()
    if filtered.empty:
        raise ValueError("No valid rows remained after filtering timestamp/latitude/longitude/cost/altitude.")

    ts0 = filtered["timestamp"].drop_duplicates().iloc[0]
    alt0 = filtered["altitude"].drop_duplicates().iloc[0]

    selected = filtered.loc[
        (filtered["timestamp"] == ts0) & (filtered["altitude"] == alt0),
        ["latitude", "longitude", "cost"],
    ].copy()
    if selected.empty:
        raise ValueError("No rows matched the first valid timestamp and altitude.")

    all_latitudes = sorted(selected["latitude"].drop_duplicates().tolist())
    all_longitudes = sorted(selected["longitude"].drop_duplicates().tolist())

    cost_matrix = selected.pivot(index="latitude", columns="longitude", values="cost")
    cost_matrix = cost_matrix.reindex(index=all_latitudes, columns=all_longitudes)

    return cost_matrix, str(ts0), float(alt0)


def plot_cost_matrix(cost_matrix: pd.DataFrame, *, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    image = ax.imshow(
        cost_matrix.to_numpy(),
        origin="lower",
        aspect="auto",
        extent=[
            float(cost_matrix.columns.min()),
            float(cost_matrix.columns.max()),
            float(cost_matrix.index.min()),
            float(cost_matrix.index.max()),
        ],
        cmap="viridis",
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Cost")
    fig.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and plot a CONTRA cost matrix.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input CSV or Parquet file. Default: data_raw/grid_era5_smoothed_day28_ESMM31.parquet",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    table = read_input_table(args.input)

    print("Columns:")
    for column in table.columns:
        print(column)
    if not table.empty:
        print("\nFirst row:")
        print(table.iloc[0])

    cost_matrix, ts0, alt0 = build_cost_matrix(table)
    print(f"\nSelected timestamp: {ts0}")
    print(f"Selected altitude: {alt0}")
    print(f"Cost matrix shape: {cost_matrix.shape}")

    plot_cost_matrix(
        cost_matrix,
        title=f"Cost Matrix Heatmap (timestamp={ts0}, altitude={alt0:g})",
    )


if __name__ == "__main__":
    main()
