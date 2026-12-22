"""Compare saved HMM7 and HMM20 routes against manual pickup intervals."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np


REQUIRED = {"episode", "start", "end_exclusive", "fine_lo", "fine_hi"}


def read_reference(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        absent = REQUIRED - set(reader.fieldnames or ())
        if absent:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(absent))}")
        for row in reader:
            if not row["fine_lo"].strip() and not row["fine_hi"].strip():
                continue
            episode = row["episode"].strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]+", episode):
                raise ValueError(f"Invalid episode ID on CSV line {reader.line_num}: {episode!r}")
            try:
                bounds = tuple(int(row[key]) for key in ("start", "end_exclusive", "fine_lo", "fine_hi"))
            except ValueError as error:
                raise ValueError(f"Expected four integer frame indices on CSV line {reader.line_num}") from error
            yield episode, *bounds


def read_mode(path):
    with np.load(path, allow_pickle=False) as data:
        mode = data["mode"]
    if mode.ndim != 1 or not np.isin(mode, (0, 1)).all():
        raise ValueError(f"Expected one binary mode per frame in {path}")
    return mode


def evaluate(fine, start, lo, hi):
    indices = np.flatnonzero(fine)
    if not len(indices):
        return None, "missing", None
    first = start + int(indices[0])
    offset = first - min(max(first, lo), hi)
    return first, "early" if offset < 0 else "late" if offset > 0 else "hit", offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--hmm7", type=Path, default=Path("hmm7_expanded"))
    parser.add_argument("--hmm20", type=Path, default=Path("hmm20_full_expanded"))
    parser.add_argument("--out", type=Path, default=Path("hmm20_full_expanded/boundary_semantics_audit.csv"))
    args = parser.parse_args()

    records = []
    for episode, start, stop, lo, hi in read_reference(args.reference):
        baseline = read_mode(args.hmm7 / f"{episode}.npz")
        current = read_mode(args.hmm20 / f"{episode}.npz")
        if len(baseline) != len(current) or not 0 <= start <= lo <= hi < stop <= len(current):
            raise ValueError(f"Invalid interval or mismatched frame counts in {episode}")
        routes = {
            "HMM7": baseline[start:stop] == 1,
            "HMM20": current[start:stop] == 1,
            "HMM20_swapped_diagnostic": current[start:stop] == 0,
        }
        for method, fine in routes.items():
            first, status, offset = evaluate(fine, start, lo, hi)
            records.append(dict(episode=episode, method=method, start=start, end_exclusive=stop,
                                fine_lo=lo, fine_hi=hi, fine_at_window_start=int(fine[0]),
                                first_fine=first, status=status, signed_error_frames=offset,
                                absolute_error_frames=abs(offset) if offset is not None else None))
    if not records:
        raise ValueError("No labeled boundary intervals in the supplied CSV")

    with args.out.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    for name in ("HMM7", "HMM20", "HMM20_swapped_diagnostic"):
        rows = [row for row in records if row["method"] == name]
        counts = " ".join(f"{status}={sum(row['status'] == status for row in rows)}"
                          for status in ("hit", "early", "late", "missing"))
        errors = [row["absolute_error_frames"] for row in rows if row["absolute_error_frames"] is not None]
        median = f"{np.median(errors):g}" if errors else "NA"
        print(f"{name}: n={len(rows)} {counts} median_abs_error_detected_frames={median}")
    print(f"Saved: {args.out.resolve()}")


if __name__ == "__main__":
    main()
