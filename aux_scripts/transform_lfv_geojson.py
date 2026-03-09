from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

UNL_DEFAULT_FL = 660
DEFAULT_SECTORS = ("ESOS_K1", "ESOS_F1", "ESOS_N1")


def parse_fl(value: object, *, unl_default: int = UNL_DEFAULT_FL) -> int:
    if value is None:
        raise ValueError("Missing altitude limit value")

    text = str(value).strip().upper()
    if text in {"GND", "SFC", "GROUND", "SURFACE"}:
        return 0
    if text in {"UNL", "UNLIMITED"}:
        return int(unl_default)

    # Handles values like "195", "FL195", "F195".
    m = re.search(r"(\d+)", text)
    if m:
        return int(m.group(1))

    raise ValueError(f"Cannot parse flight level from value: {value!r}")


def to_designator(raw_props: dict, fallback: str) -> str:
    source = raw_props.get("NAMEOFAREA") or raw_props.get("POSITIONINDICATOR") or fallback
    text = str(source).strip().upper()
    text = re.sub(r"[^A-Z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    text = re.sub(r"(?<=[A-Z])_(?=\d)", "", text)
    return text or fallback


def transform_feature(raw_feature: dict, fallback_designator: str, unl_default: int) -> dict:
    if "geometry" not in raw_feature:
        raise ValueError("Raw feature is missing geometry")

    raw_props = raw_feature.get("properties", {})
    lower = parse_fl(raw_props.get("LOWER"), unl_default=unl_default)
    upper = parse_fl(raw_props.get("UPPER"), unl_default=unl_default)

    if lower >= upper:
        raise ValueError(f"Invalid altitude range: LOWER={lower}, UPPER={upper}")

    return {
        "type": "Feature",
        "properties": {
            "DESIGNATOR": to_designator(raw_props, fallback_designator),
            "LOWER_LIMIT_VALUE": lower,
            "UPPER_LIMIT_VALUE": upper,
        },
        "geometry": raw_feature["geometry"],
    }


def to_pretty_geojson_with_compact_pairs(payload: dict) -> str:
    text = json.dumps(payload, indent=2)
    # Collapse 2-number arrays (GeoJSON coordinate pairs) into one line: [lon, lat].
    pair_pattern = re.compile(
        r"\[\s*\n\s*"
        r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*\n\s*"
        r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\n\s*\]"
    )
    return pair_pattern.sub(r"[\1, \2]", text)


def transform_file(input_path: Path, output_path: Path, fallback_designator: str, unl_default: int) -> None:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    features = payload.get("features")
    if not features:
        raise ValueError(f"Input GeoJSON has no features: {input_path}")

    transformed = {
        "type": "FeatureCollection",
        "features": [
            transform_feature(
                features[0],
                fallback_designator=fallback_designator,
                unl_default=unl_default,
            )
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(to_pretty_geojson_with_compact_pairs(transformed), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert raw ESOS sector GeoJSON files to the simplified code_input schema."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data_raw"),
        help="Directory containing raw GeoJSON files (default: data_raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code_input/NORTH"),
        help="Directory for transformed GeoJSON files (default: code_input/NORTH).",
    )
    parser.add_argument(
        "--sectors",
        default=",".join(DEFAULT_SECTORS),
        help="Comma-separated sector names to transform (default: ESOS_K1,ESOS_F1,ESOS_N1).",
    )
    parser.add_argument(
        "--unl-default",
        type=int,
        default=UNL_DEFAULT_FL,
        help="Flight level to use when raw limit is UNL (default: 660).",
    )
    args = parser.parse_args()

    sectors = [s.strip().upper() for s in args.sectors.split(",") if s.strip()]
    if not sectors:
        raise ValueError("No sectors requested. Provide at least one value in --sectors.")

    for sector in sectors:
        input_path = args.input_dir / f"{sector}_raw.geojson"
        output_path = args.output_dir / f"{sector}.geojson"
        if not input_path.exists():
            raise FileNotFoundError(f"Missing input file: {input_path}")
        transform_file(
            input_path=input_path,
            output_path=output_path,
            fallback_designator=sector,
            unl_default=args.unl_default,
        )
        print(f"Converted {input_path} -> {output_path}")


if __name__ == "__main__":
    main()
