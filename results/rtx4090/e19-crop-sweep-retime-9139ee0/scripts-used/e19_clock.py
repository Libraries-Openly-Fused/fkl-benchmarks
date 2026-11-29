#!/usr/bin/env python3
"""WIN-4090: the SM clock during the runs of an E19 window, per sweep, from its gpu_clocks.csv (nvidia-smi every 100 ms) and every run's
load.txt (start and end, to the second). CPU only, reads files. For every sweep folder: the readings inside its runs, the SM clocks seen
(MHz: readings), the share at the highest, and the runs whose readings were not all at the highest.
  clock.py <window folder> <sweep> [<sweep> ...]"""
import collections, datetime, glob, os, re, sys
win, sweeps = sys.argv[1], sys.argv[2:]
rd = []
for l in open(os.path.join(win, "gpu_clocks.csv")):
    p = [x.strip() for x in l.split(",")]
    if len(p) < 2 or not p[1].endswith("MHz"): continue
    rd.append((datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f"), int(p[1].split()[0])))
def t(s): return datetime.datetime.fromisoformat(s).replace(tzinfo=None)
allc = collections.Counter()
for sw in sweeps:
    c = collections.Counter(); low = []
    for d in sorted(glob.glob(os.path.join(win, sw, "N*"))):
        L = open(os.path.join(d, "load.txt")).read()
        s = t(re.search(r"start (\S+?)(;|$)", L, re.M).group(1)); e = t(re.search(r"end (\S+)", L).group(1)) + datetime.timedelta(seconds=1)
        cc = collections.Counter(m for ts, m in rd if s <= ts < e); c += cc
        low.append((os.path.basename(d), dict(sorted(cc.items()))))
    allc += c; hi = max(c); n = sum(c.values())
    print(f"{sw}: {n} readings; SM clock (MHz: readings) {dict(sorted(c.items()))}; {100.0 * c[hi] / n:.1f} % at {hi} MHz")
    print("   runs with readings below it: " + ("; ".join(f"{k} {v}" for k, v in low if any(m < hi for m in v)) or "none"))
hi = max(allc); n = sum(allc.values())
print(f"all: {n} readings; {dict(sorted(allc.items()))}; {100.0 * allc[hi] / n:.1f} % at {hi} MHz")
