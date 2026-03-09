from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import requests


URL = "https://raw.githubusercontent.com/relet/pg-xc/master/geojson/luftrom.geojson"


def get_name(feature: dict) -> str:
    props = feature.get("properties", {})
    return str(props.get("name") or props.get("airname") or "").strip()


def is_cta_feature(feature: dict) -> bool:
    name = get_name(feature).upper()
    return "CTA" in name


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Avinor/Norway airspace GeoJSON and extract all CTA features.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("code_input/norway_requests/norway_cta_from_requests.geojson"),
        help="Output GeoJSON file for all CTA features.",
    )
    args = parser.parse_args()

    resp = requests.get(URL, timeout=30)
    resp.raise_for_status()
    gj = resp.json()
    features = gj.get("features", [])
    if not features:
        raise ValueError("No features in downloaded GeoJSON.")

    print(f"Downloaded features: {len(features)}")

    cta_features = [f for f in features if is_cta_feature(f)]
    cta_names = sorted({get_name(f) for f in cta_features if get_name(f)})

    payload = {"type": "FeatureCollection", "features": cta_features}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"CTA features: {len(cta_features)}")
    print(f"Unique CTA names: {len(cta_names)}")
    for n in cta_names:
        print(f" - {n}")
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
