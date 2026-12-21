#!/usr/bin/env python3
"""E21-NCU: each kernel's share of a call's kernel time, from the official windows' nsys traces exported to SQLite (CPU only; the databases
are opened read-only).
  e21_ncu_shares.py --out <CSV> <label>=<sqlite> [<label>=<sqlite> ...]
The calls and their GPU operations are attributed exactly as cross-library/e21_nsys_calls.py does (main 721c9c9): every NVTX range
"call:<row>:<N>:P<p>" is a call; a host API call (runtime or driver, any thread) belongs to the call whose range contains its start; a GPU
operation belongs to the call of the API call that launched it (correlation id; graph nodes carry their graph launch's id).
Only the P0 calls are used (ncu profiles one P0 call). The kernels of a call are put in the order of their GPU start time; position i of the
call is "kernel i". Per (row, N) and kernel position, over the P0 calls of every database given (50 per process and run):
  kernel_mean_us     the mean duration of kernel i
  share              sum over the calls of kernel i's duration / sum over the calls of the durations of all the call's kernels
                     (kernels only: memory copies and sets are not in the denominator)
  name               nsys's demangled name and mangled name (StringIds of the KERNEL table); every call must have the same names at every
                     position, or the script stops (exit 1)
  calls              the number of P0 calls used
"""
import argparse
import bisect
import collections
import csv
import re
import sqlite3
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("dbs", nargs="+")
a = ap.parse_args()
RANGE = re.compile(r"^call:([a-z_]+):(\d+):P([01])$")
acc = {}   # (row, n) -> {"names": tuple, "dur": [sum per position], "calls": int, "sources": set}
problems = []
for spec in a.dbs:
    label, db = spec.split("=", 1)
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True).cursor()
    tables = {r[0] for r in c.execute("select name from sqlite_master where type = 'table'")}
    names = dict(c.execute("select id, value from StringIds"))
    calls = []
    for text, tid, s, e in c.execute("select text, textId, start, end from NVTX_EVENTS where start is not null and end is not null order by start"):
        t = text if text is not None else names.get(tid)
        m = RANGE.match(t or "")
        if m:
            calls.append((s, e, m.group(1), int(m.group(2)), int(m.group(3))))
    calls.sort()
    starts = [x[0] for x in calls]

    def call_of(t):
        i = bisect.bisect_right(starts, t) - 1
        return i if i >= 0 and calls[i][0] <= t <= calls[i][1] else None

    corr_call = {}
    for tab in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if tab in tables:
            for corr, s in c.execute(f"select correlationId, start from {tab}"):
                i = call_of(s)
                if i is not None:
                    corr_call[corr] = i
    kern = collections.defaultdict(list)
    for s, e, corr, dn, mn in c.execute("select start, end, correlationId, demangledName, mangledName from CUPTI_ACTIVITY_KIND_KERNEL"):
        i = corr_call.get(corr)
        if i is None:
            continue
        if s < calls[i][0] or e > calls[i][1]:
            problems.append(f"{label}: a kernel of {calls[i][2]} N {calls[i][3]} lies outside its call's range")
        kern[i].append((s, e, names.get(dn), names.get(mn)))
    used = collections.Counter()
    for i, (s, e, row, n, p) in enumerate(calls):
        if p != 0:
            continue
        ks = sorted(kern.get(i, []))
        if not ks:
            problems.append(f"{label}: a P0 call of {row} N {n} has no kernel")
            continue
        nm = tuple((k[2], k[3]) for k in ks)
        d = acc.setdefault((row, n), {"names": nm, "dur": [0] * len(nm), "calls": 0, "sources": collections.Counter()})
        if d["names"] != nm:
            problems.append(f"{label}: a P0 call of {row} N {n} has other kernels ({len(nm)}) than the first ({len(d['names'])})")
            continue
        for j, k in enumerate(ks):
            d["dur"][j] += k[1] - k[0]
        d["calls"] += 1
        d["sources"][label] += 1
        used[(row, n)] += 1
    print(f"{label}: {db}: P0 calls used " + ", ".join(f"{r}:{n}={v}" for (r, n), v in sorted(used.items())))
with open(a.out, "w", newline="") as f:
    f.write("# experiment: E21-NCU's e21_ncu_shares.py, unchanged but for this line and the share's precision (6 significant digits), run by E21-OCV-NPP: each kernel's share of the call's kernel time (P0 calls) from the official window's nsys traces: "
            + " ".join(a.dbs) + "\n")
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["row", "n", "kernel", "nsys_demangled_name", "nsys_mangled_name", "kernel_mean_us", "share", "calls", "sources"])
    for (row, n), d in sorted(acc.items()):
        tot = sum(d["dur"])
        for j, (dn, mn) in enumerate(d["names"]):
            # E21-OCV-NPP: the share with 6 significant digits (E21-NCU: 4 decimals); a kernel's share at N = 150 is about 0.0008
            w.writerow([row, n, j, dn, mn, f"{d['dur'][j] / d['calls'] / 1e3:.3f}", f"{d['dur'][j] / tot:.6g}", d["calls"],
                        ";".join(f"{k}:{v}" for k, v in sorted(d["sources"].items()))])
print("problems: " + ("none" if not problems else "; ".join(problems[:10])))
sys.exit(1 if problems else 0)
