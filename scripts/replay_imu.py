"""Replay a selected series, or the first N contiguous CSV series, against the API."""

import argparse
import csv
import json
from itertools import groupby, islice
from pathlib import Path
from urllib.request import Request, urlopen

from imu_surface.data_contract import CHANNELS, SCHEMA_VERSION, canonical_window


def request_body(samples, *, compatible: bool = True) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "channels": list(CHANNELS),
        "source_compatible": compatible,
        "measurements": [
            {"measurement_number": index, "values": values} for index, values in samples
        ],
    }


def send_window(url: str, body: dict) -> dict:
    request = Request(
        f"{url.rstrip('/')}/predict",
        data=json.dumps(body, allow_nan=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=3) as response:
        return json.load(response)


def indexed_rows(rows):
    return [
        (int(row["measurement_number"]), [float(row[name]) for name in CHANNELS]) for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, default=1)
    selection.add_argument("--series-id", type=int)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    with args.csv.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if args.series_id is None:
            series = islice(groupby(rows, key=lambda row: row["series_id"]), args.limit)
        else:
            series = [
                (
                    str(args.series_id),
                    (row for row in rows if int(row["series_id"]) == args.series_id),
                )
            ]
        for series_id, measurements in series:
            samples = indexed_rows(measurements)
            canonical_window(samples)
            result = send_window(args.url, request_body(samples))
            print(json.dumps({"series_id": series_id, **result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
