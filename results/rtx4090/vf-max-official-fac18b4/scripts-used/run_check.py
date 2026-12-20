#!/usr/bin/env python3
"""VF-MAX-OFFICIAL: checks the four CSVs of one window run of vf_max_speedup_cu (VFMAX_TIME=1, all 11 points, 3 sides). CPU only.

usage: run_check.py <run folder> <fused-first|unfused-first> <repo commit>

Prints one summary line. Exit 1 (with the reason) unless:
  - every CSV is there, complete (no "# INCOMPLETE"), with no nan field, and carries "# repo: fkl-benchmarks <repo commit>";
  - checks: 55 rows = 11 points x (3 checks with pass 1 + 2 comparisons with pass -1); no pass 0;
  - timing: 33 rows = 11 points x the sides fused, unfused, opencv_unfused, each 5 repetitions with finite, positive times; the positions
    are those of the order (fused first: fused 1, unfused 2, opencv_unfused 3; unfused first: unfused 1, opencv_unfused 2, fused 3);
  - speedup: 22 rows = 11 points x 2 unfused sides, finite and positive;
  - reps: 165 rows = 33 x 5, finite and positive, and they agree with the timing rows' counts;
  - the notes say VFMAX_TIME=1 and the order.
"""
import csv
import math
import os
import sys

POINTS = [2, 102, 502, 1002, 2002, 3002, 5002, 7002, 9002, 12002, 15002]
SIDES = ["fused", "unfused", "opencv_unfused"]
POSITIONS = {"fused-first": {"fused": 1, "unfused": 2, "opencv_unfused": 3},
             "unfused-first": {"unfused": 1, "opencv_unfused": 2, "fused": 3}}
ORDER_NOTE = {"fused-first": "order: fused first", "unfused-first": "order: unfused sides first"}


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def load(path, repo):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        fail(f"{os.path.basename(path)} is missing or empty")
    lines = open(path).read().splitlines()
    comments = [l for l in lines if l.startswith("#")]
    if any(l.startswith("# INCOMPLETE") for l in comments):
        fail(f"{os.path.basename(path)} is INCOMPLETE")
    if f"# repo: fkl-benchmarks {repo}" not in comments:
        fail(f"{os.path.basename(path)} does not carry '# repo: fkl-benchmarks {repo}'")
    rows = list(csv.DictReader(l for l in lines if not l.startswith("#")))
    for r in rows:
        for k, v in r.items():
            if v is not None and v.strip().lower() in ("nan", "+nan", "-nan"):
                fail(f"{os.path.basename(path)}: nan in {k}")
    return comments, rows


def pos(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and x > 0


def main():
    d, order, repo = sys.argv[1], sys.argv[2], sys.argv[3]
    if order not in POSITIONS:
        fail(f"unknown order {order}")
    arch = "GPU_NVIDIA"
    cc, checks = load(f"{d}/vf_max_speedup_checks_{arch}.csv", repo)
    tc, timing = load(f"{d}/vf_max_speedup_{arch}.csv", repo)
    _, speed = load(f"{d}/vf_max_speedup_speedup_{arch}.csv", repo)
    _, reps = load(f"{d}/vf_max_speedup_reps_{arch}.csv", repo)
    notes = " ".join(l for l in tc if l.startswith("# notes:"))
    if "VFMAX_TIME=1" not in notes or ORDER_NOTE[order] not in notes:
        fail(f"the notes do not say VFMAX_TIME=1 and '{ORDER_NOTE[order]}'")
    # checks
    if len(checks) != 55:
        fail(f"checks: {len(checks)} rows, expected 55")
    passes = [r["pass"] for r in checks]
    if passes.count("1") != 33 or passes.count("-1") != 22 or "0" in passes:
        fail(f"checks: pass 1 x {passes.count('1')}, -1 x {passes.count('-1')}, 0 x {passes.count('0')} (expected 33, 22, 0)")
    if sorted({int(r["num_ops"]) for r in checks}) != POINTS:
        fail("checks: not the 11 points")
    # timing
    if len(timing) != 33:
        fail(f"timing: {len(timing)} rows, expected 33")
    seen = set()
    for r in timing:
        n, side = int(r["num_ops"]), r["side"]
        seen.add((n, side))
        if side not in SIDES:
            fail(f"timing: side {side}")
        if int(r["position"]) != POSITIONS[order][side]:
            fail(f"timing: N {n} {side} at position {r['position']}, expected {POSITIONS[order][side]} ({order})")
        if r["reps"] != "5":
            fail(f"timing: N {n} {side} has {r['reps']} repetitions")
        for k in ("median_ms", "mean_ms", "min_ms", "max_ms", "gbps_median"):
            if not pos(r[k]):
                fail(f"timing: N {n} {side} {k} = {r[k]}")
        want_calls = 1 if side == "fused" else n
        if int(r["calls_per_rep"]) != want_calls:
            fail(f"timing: N {n} {side} calls_per_rep {r['calls_per_rep']}, expected {want_calls}")
    if seen != {(n, s) for n in POINTS for s in SIDES}:
        fail("timing: not every point and side")
    # speedup
    if len(speed) != 22 or {(int(r["num_ops"]), r["against"]) for r in speed} != {(n, s) for n in POINTS for s in SIDES[1:]}:
        fail(f"speedup: {len(speed)} rows, not the 22 of 11 points x 2 unfused sides")
    for r in speed:
        for k in ("speedup_median", "speedup_low", "speedup_high", "fused_median_ms", "unfused_median_ms"):
            if not pos(r[k]):
                fail(f"speedup: N {r['num_ops']} {r['against']} {k} = {r[k]}")
    # reps
    if len(reps) != 165:
        fail(f"reps: {len(reps)} rows, expected 165")
    count = {}
    for r in reps:
        if not pos(r["ms"]):
            fail(f"reps: N {r['num_ops']} {r['side']} rep {r['rep']} ms = {r['ms']}")
        count[(int(r["num_ops"]), r["side"])] = count.get((int(r["num_ops"]), r["side"]), 0) + 1
    if any(count.get(k, 0) != 5 for k in seen):
        fail("reps: not 5 repetitions for every point and side")
    print(f"ok: {order}; checks 33 pass + 22 data, 0 fail; timing 33 rows (positions of {order}); speedup 22 rows; reps 165")


if __name__ == "__main__":
    main()
