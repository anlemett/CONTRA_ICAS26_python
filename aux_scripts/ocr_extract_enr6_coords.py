from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR


LAT_TOKEN = re.compile(r"\b(?P<d>\d{2})\s*(?P<m>\d{2})\s*(?P<s>\d{2})\s*(?P<h>[NS])\b", re.IGNORECASE)
LON_TOKEN = re.compile(r"\b(?P<d>\d{3})\s*(?P<m>\d{2})\s*(?P<s>\d{2})\s*(?P<h>[EW])\b", re.IGNORECASE)
LAT_DEG = re.compile(r"(?<!\d)(?P<deg>\d{1,2})\s*[^0-9A-Z]{0,3}\s*(?P<h>[NS])(?![A-Z])", re.IGNORECASE)
LON_DEG = re.compile(r"(?<!\d)(?P<deg>\d{1,3})\s*[^0-9A-Z]{0,3}\s*(?P<h>[EW])(?![A-Z])", re.IGNORECASE)


@dataclass
class OCRHit:
    page: int
    text: str
    score: float
    dms_coordinates: list[list[float]]
    degree_coordinates: list[list[float]]
    lat_degree_labels: list[float]
    lon_degree_labels: list[float]


def dms_to_decimal(deg: str, minute: str, second: str, hemi: str) -> float:
    value = float(deg) + float(minute) / 60.0 + float(second) / 3600.0
    if hemi.upper() in {"S", "W"}:
        value = -value
    return value


def extract_pairs_from_text(text: str) -> list[list[float]]:
    clean = text.upper().replace("O", "0")
    lat_matches = list(LAT_TOKEN.finditer(clean))
    lon_matches = list(LON_TOKEN.finditer(clean))
    if not lat_matches or not lon_matches:
        return []

    pairs: list[list[float]] = []
    # Pair by order of appearance; keep only physically plausible coords for EN area.
    for lat_m, lon_m in zip(lat_matches, lon_matches):
        lat = dms_to_decimal(lat_m.group("d"), lat_m.group("m"), lat_m.group("s"), lat_m.group("h"))
        lon = dms_to_decimal(lon_m.group("d"), lon_m.group("m"), lon_m.group("s"), lon_m.group("h"))
        if 52.0 <= lat <= 82.0 and -10.0 <= lon <= 40.0:
            pairs.append([round(lon, 8), round(lat, 8)])
    return pairs


def extract_degree_labels(text: str) -> tuple[list[float], list[float]]:
    clean = text.upper().replace("O", "0")
    lat_vals = []
    lon_vals = []
    for m in LAT_DEG.finditer(clean):
        deg = int(m.group("deg"))
        hemi = m.group("h")
        value = -float(deg) if hemi == "S" else float(deg)
        if 50.0 <= value <= 85.0:
            lat_vals.append(value)
    for m in LON_DEG.finditer(clean):
        deg = int(m.group("deg"))
        hemi = m.group("h")
        value = -float(deg) if hemi == "W" else float(deg)
        if -20.0 <= value <= 50.0:
            lon_vals.append(value)

    return lat_vals, lon_vals


def parse_pages_arg(pages: str, max_pages: int) -> list[int]:
    if pages.lower() == "all":
        return list(range(1, max_pages + 1))
    out: list[int] = []
    for part in pages.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            s, e = part.split("-", 1)
            start = int(s)
            end = int(e)
            out.extend(range(start, end + 1))
        else:
            out.append(int(part))
    return sorted({p for p in out if 1 <= p <= max_pages})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OCR ENR-6 charts PDF and extract coordinate-like DMS pairs."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("data_raw/EN-ENR-6-en_charts.pdf"),
        help="Input charts PDF path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("aux_scripts/enr6_ocr_coordinates.json"),
        help="Output JSON path.",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default="all",
        help='Pages to scan, e.g. "all", "1-5", "1,3,7-10".',
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.5,
        help="PDF render scale (higher = slower, better OCR).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.30,
        help="Minimum OCR confidence score to keep text line.",
    )
    args = parser.parse_args()

    if not args.pdf.exists():
        raise FileNotFoundError(f"Missing PDF: {args.pdf}")

    doc = pdfium.PdfDocument(str(args.pdf))
    pages = parse_pages_arg(args.pages, len(doc))
    if not pages:
        raise ValueError("No pages selected.")

    engine = RapidOCR()
    hits: list[OCRHit] = []

    for page_num in pages:
        page = doc[page_num - 1]
        bitmap = page.render(scale=args.scale)
        pil_image = bitmap.to_pil()
        image = np.array(pil_image)

        result, _ = engine(image)
        if not result:
            continue

        for item in result:
            # item: [box, text, score]
            if len(item) < 3:
                continue
            text = str(item[1]).strip()
            score = float(item[2])
            if not text or score < args.min_score:
                continue
            dms_coords = extract_pairs_from_text(text)
            lat_deg, lon_deg = extract_degree_labels(text)
            deg_coords: list[list[float]] = []
            if lat_deg and lon_deg:
                for lat, lon in zip(lat_deg, lon_deg):
                    deg_coords.append([lon, lat])

            if not dms_coords and not lat_deg and not lon_deg:
                continue
            hits.append(
                OCRHit(
                    page=page_num,
                    text=text,
                    score=score,
                    dms_coordinates=dms_coords,
                    degree_coordinates=deg_coords,
                    lat_degree_labels=lat_deg,
                    lon_degree_labels=lon_deg,
                )
            )

    payload = {
        "source_pdf": str(args.pdf),
        "pages_scanned": pages,
        "num_hits": len(hits),
        "num_dms_hits": sum(1 for h in hits if h.dms_coordinates),
        "num_degree_hits": sum(1 for h in hits if h.degree_coordinates),
        "num_lat_degree_labels": sum(len(h.lat_degree_labels) for h in hits),
        "num_lon_degree_labels": sum(len(h.lon_degree_labels) for h in hits),
        "hits": [
            {
                "page": h.page,
                "text": h.text,
                "score": round(h.score, 4),
                "dms_coordinates": h.dms_coordinates,
                "degree_coordinates": h.degree_coordinates,
                "lat_degree_labels": h.lat_degree_labels,
                "lon_degree_labels": h.lon_degree_labels,
            }
            for h in hits
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Scanned pages: {len(pages)}")
    print(f"Coordinate hits: {len(hits)}")
    print(f"DMS hits: {sum(1 for h in hits if h.dms_coordinates)}")
    print(f"Degree-label hits: {sum(1 for h in hits if h.degree_coordinates)}")
    print(f"Latitude degree labels: {sum(len(h.lat_degree_labels) for h in hits)}")
    print(f"Longitude degree labels: {sum(len(h.lon_degree_labels) for h in hits)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
