from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader

TARGET_SECTORS = {
    "EF_ACC_SECT_G",
    "EF_ACC_SECT_H",
    "EF_ACC_SECT_J",
    "EF_ACC_SECT_V",
}

SECTOR_NAME_PATTERN = re.compile(
    r"\b("
    r"ESMM[A-Z0-9_]*|"
    r"ESOS[A-Z0-9_]*|"
    r"KOBENHAVN[A-Z0-9_\- ]*|"
    r"EF\s+ACC\s+SECT\s+[A-Z0-9]+|"
    r"HELSINKI\s+FIR"
    r")\b",
    re.IGNORECASE,
)

# 612345N 0241234E (compact DMS)
PATTERN_COMPACT_DMS = re.compile(
    r"(?P<latd>\d{2})(?P<latm>\d{2})(?P<lats>\d{2}(?:\.\d+)?)\s*(?P<lath>[NS])"
    r"\s*[,;/ ]*\s*"
    r"(?P<lond>\d{3})(?P<lonm>\d{2})(?P<lons>\d{2}(?:\.\d+)?)\s*(?P<lonh>[EW])",
    re.IGNORECASE,
)

# 61 23 45 N 024 12 34 E (spaced DMS)
PATTERN_SPACED_DMS = re.compile(
    r"(?P<latd>\d{2})\D+"
    r"(?P<latm>\d{2})\D+"
    r"(?P<lats>\d{2}(?:\.\d+)?)\D*"
    r"(?P<lath>[NS])\D+"
    r"(?P<lond>\d{2,3})\D+"
    r"(?P<lonm>\d{2})\D+"
    r"(?P<lons>\d{2}(?:\.\d+)?)\D*"
    r"(?P<lonh>[EW])",
    re.IGNORECASE,
)

# 6123N 02412E (compact DM)
PATTERN_COMPACT_DM = re.compile(
    r"(?P<latd>\d{2})(?P<latm>\d{2}(?:\.\d+)?)\s*(?P<lath>[NS])"
    r"\s*[,;/ ]*\s*"
    r"(?P<lond>\d{3})(?P<lonm>\d{2}(?:\.\d+)?)\s*(?P<lonh>[EW])",
    re.IGNORECASE,
)


@dataclass
class Coord:
    lon: float
    lat: float
    page: int
    line: int
    raw: str


def dms_to_decimal(deg: str, minute: str, second: str, hemi: str) -> float:
    value = float(deg) + float(minute) / 60.0 + float(second) / 3600.0
    if hemi.upper() in {"S", "W"}:
        value = -value
    return value


def dm_to_decimal(deg: str, minute: str, hemi: str) -> float:
    value = float(deg) + float(minute) / 60.0
    if hemi.upper() in {"S", "W"}:
        value = -value
    return value


def find_sector_name(text: str) -> str | None:
    m = SECTOR_NAME_PATTERN.search(text)
    if not m:
        return None
    return m.group(1).strip().upper().replace(" ", "_")


def find_sector_name_before_area(lines: list[str], area_line_idx_1based: int) -> str | None:
    start = max(1, area_line_idx_1based - 15)
    for i in range(area_line_idx_1based - 1, start - 1, -1):
        cand = find_sector_name(lines[i - 1])
        if cand:
            return cand
    return None


def extract_line_coords(line_text: str) -> list[tuple[float, float, str]]:
    out: list[tuple[float, float, str]] = []
    spans: set[tuple[int, int]] = set()

    for pat in (PATTERN_COMPACT_DMS, PATTERN_SPACED_DMS):
        for m in pat.finditer(line_text):
            span = m.span()
            if span in spans:
                continue
            spans.add(span)
            lat = dms_to_decimal(m.group("latd"), m.group("latm"), m.group("lats"), m.group("lath"))
            lon = dms_to_decimal(m.group("lond"), m.group("lonm"), m.group("lons"), m.group("lonh"))
            out.append((lon, lat, m.group(0)))

    for m in PATTERN_COMPACT_DM.finditer(line_text):
        span = m.span()
        if any(not (span[1] <= s0 or span[0] >= s1) for (s0, s1) in spans):
            continue
        lat = dm_to_decimal(m.group("latd"), m.group("latm"), m.group("lath"))
        lon = dm_to_decimal(m.group("lond"), m.group("lonm"), m.group("lonh"))
        out.append((lon, lat, m.group(0)))

    return out


def maybe_close_ring(coords: list[list[float]]) -> list[list[float]]:
    if len(coords) < 3:
        return coords
    first = coords[0]
    last = coords[-1]
    if first[0] != last[0] or first[1] != last[1]:
        return coords + [first]
    return coords


def to_pretty_json_with_compact_pairs(payload: object) -> str:
    text = json.dumps(payload, indent=2)
    pair_pattern = re.compile(
        r"\[\s*\n\s*"
        r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*\n\s*"
        r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\n\s*\]"
    )
    return pair_pattern.sub(r"[\1, \2]", text)


def to_code_input_style_filename(designator: str) -> str:
    name = str(designator).strip().upper()
    name = re.sub(r"[^A-Z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    name = re.sub(r"(?<=[A-Z])_(?=\d)", "", name)
    return f"{name or 'SECTOR'}.geojson"


def extract_pdf(pdf_path: Path) -> dict:
    reader = PdfReader(str(pdf_path))
    grouped: dict[str, list[Coord]] = defaultdict(list)
    current_sector = f"UNKNOWN_{pdf_path.stem.upper()}"

    for pidx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        lines = text.splitlines()
        lidx = 1
        while lidx <= len(lines):
            line = lines[lidx - 1]
            sector = find_sector_name(line)
            if sector:
                current_sector = sector

            if "Area bounded by lines joining points" not in line:
                lidx += 1
                continue

            sector_from_context = find_sector_name_before_area(lines, lidx)
            if not sector_from_context:
                # Skip blocks without a resolvable sector label nearby.
                lidx += 1
                continue
            block_sector = sector_from_context

            # Parse coordinates only inside this area-definition block.
            j = lidx + 1
            while j <= len(lines):
                block_line = lines[j - 1]
                matches = extract_line_coords(block_line)
                for lon, lat, raw in matches:
                    grouped[block_sector].append(Coord(lon=lon, lat=lat, page=pidx, line=j, raw=raw))

                # End of current block.
                if "to point of origin" in block_line:
                    break
                # Safety: if another area block starts unexpectedly, stop current block.
                if "Area bounded by lines joining points" in block_line:
                    j -= 1
                    break
                j += 1

            lidx = j + 1

    sectors_payload = []
    geojson_features = []
    for sector_name, coords in grouped.items():
        if sector_name not in TARGET_SECTORS:
            continue
        coord_pairs = [[c.lon, c.lat] for c in coords]
        sectors_payload.append(
            {
                "sector": sector_name,
                "count": len(coords),
                "coordinates": coord_pairs,
                "points_meta": [{"page": c.page, "line": c.line, "raw": c.raw} for c in coords],
            }
        )

        if len(coord_pairs) >= 3:
            ring = maybe_close_ring(coord_pairs)
            geojson_features.append(
                {
                    "type": "Feature",
                    "properties": {"DESIGNATOR": sector_name},
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )

    return {
        "pdf": str(pdf_path),
        "sectors": sectors_payload,
        "geojson": {"type": "FeatureCollection", "features": geojson_features},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract sector coordinates from PDF files in data_raw."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data_raw"),
        help="Directory containing PDF files (default: data_raw).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("code_input/NORTH/pdf_sector_coordinates.json"),
        help="Output JSON summary file (default: code_input/NORTH/pdf_sector_coordinates.json).",
    )
    parser.add_argument(
        "--output-geojson-dir",
        type=Path,
        default=Path("code_input/NORTH"),
        help="Output directory for extracted GeoJSON files (default: code_input/NORTH).",
    )
    args = parser.parse_args()

    pdfs = sorted(args.input_dir.glob("*.pdf"))
    if not pdfs:
        raise ValueError(f"No PDF files found in {args.input_dir}")

    extracted = [extract_pdf(p) for p in pdfs]

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(to_pretty_json_with_compact_pairs(extracted), encoding="utf-8")

    args.output_geojson_dir.mkdir(parents=True, exist_ok=True)
    used_names: dict[str, int] = {}
    for item in extracted:
        for feature in item["geojson"]["features"]:
            designator = feature.get("properties", {}).get("DESIGNATOR", "SECTOR")
            base_name = to_code_input_style_filename(str(designator))
            if base_name in used_names:
                used_names[base_name] += 1
                out_name = base_name.replace(".geojson", f"_{used_names[base_name]}.geojson")
            else:
                used_names[base_name] = 1
                out_name = base_name

            out_path = args.output_geojson_dir / out_name
            payload = {"type": "FeatureCollection", "features": [feature]}
            out_path.write_text(to_pretty_json_with_compact_pairs(payload), encoding="utf-8")

    print(f"Processed {len(extracted)} PDF file(s)")
    print(f"Summary JSON: {args.output_json}")
    print(f"GeoJSON dir: {args.output_geojson_dir}")


if __name__ == "__main__":
    main()
