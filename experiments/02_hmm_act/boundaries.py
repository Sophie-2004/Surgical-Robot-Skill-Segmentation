"""Score online first-fine detection on independently annotated pickup clips."""
import argparse
import csv
from pathlib import Path

import numpy as np

from prepare import HERE, load_catalog


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, default=HERE / "prepared")
    p.add_argument("--hmm", type=Path, default=HERE / "hmm7")
    p.add_argument("--reference", type=Path, required=True,
                   help="CSV with episode,start,end_exclusive,fine_lo,fine_hi")
    args = p.parse_args()
    meta = {ep["key"]: ep for ep in load_catalog(args.prepared)["episodes"]}
    results, seen = [], set()
    with args.reference.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["fine_lo"] == r["fine_hi"] == "":
                continue
            key = r["episode"]
            start, end, lo, hi = [int(r[k]) for k in ("start", "end_exclusive", "fine_lo", "fine_hi")]
            if key in seen or not 0 <= start <= lo <= hi < end <= meta[key]["frames"]:
                raise ValueError(f"Invalid or duplicate pickup boundary: {key}")
            seen.add(key)
            with np.load(args.hmm / f"{key}.npz") as data:
                active = np.flatnonzero(data["mode"][start:end] == 1)
            first = start + int(active[0]) if len(active) else None
            verdict, shift = "missing", None
            if first is not None:
                if first < lo:
                    verdict, shift = "early", first - lo
                elif first > hi:
                    verdict, shift = "late", first - hi
                else:
                    verdict, shift = "hit", 0
            results.append([key, meta[key]["split"], lo, hi, first, verdict, shift,
                            None if shift is None else shift * 1000 / meta[key]["fps"]])
    if not results:
        p.error("No annotated pickup boundaries found.")
    out = args.hmm / "pickup_boundary_scores.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(("episode", "split", "fine_lo", "fine_hi", "first_fine", "status",
                    "signed_error_frames", "signed_error_ms"))
        w.writerows(results)
    print(out)


if __name__ == "__main__":
    main()
