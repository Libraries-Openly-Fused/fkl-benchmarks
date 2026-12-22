#!/usr/bin/env python3
# usage: gpu_check_compare.py <results/rtx4090 of the tree> <output folder with e16/e16_attention.csv and e20/>: the rows of the GPU check against the records.
import csv, glob, sys
res, out = sys.argv[1], sys.argv[2]
def rows(f): return list(csv.DictReader(l for l in open(f) if not l.startswith("#")))
bad = 0
# E16: every row of the record's 3 runs of side B (printed 089338f3); the values as printed in the CSV, character by character
K = ("variant", "d", "seq", "bh", "causal")
COLS = ("kernels", "block_q", "block_kv", "num_warps", "split_kv", "schedule", "max_abs_err", "mean_abs_err")
rec = [{tuple(r[k] for k in K): r for r in rows(f)} for f in sorted(glob.glob(res + "/e16-retime-ad1dbbb/B/e16-summary/run?/e16_attention.csv"))]
assert len(rec) == 3 and all(len(x) == 152 and x.keys() == rec[0].keys() for x in rec)
assert all(rec[0][k][c] == x[k][c] for x in rec for k in x for c in COLS), "the record's runs differ among themselves"
new = {tuple(r[k] for k in K): r for r in rows(out + "/e16/e16_attention.csv")}
print(f"E16: rows here {len(new)}, record {len(rec[0])}; only here {len(new.keys() - rec[0].keys())}, only in the record {len(rec[0].keys() - new.keys())}")
bad += new.keys() != rec[0].keys()
both = [k for k in rec[0] if k in new]
for c in COLS:
    d = [k for k in both if new[k][c] != rec[0][k][c]]
    bad += len(d)
    print(f"  {c:13} equal in {len(both) - len(d)} of {len(both)} rows" + "".join(f"\n    DIFFERENT {' '.join(k)}: {new[k][c]} here, {rec[0][k][c]} in the record" for k in d[:20]))
v = {}
for k in both: v[k[0]] = v.get(k[0], 0) + 1
print("  rows per variant: " + ", ".join(f"{a} {n}" for a, n in v.items()) + f"; configurations of the tensor-core rows: {len({k[1:] for k in both if k[0] != 'simt_raw'})}")
# E20: the program's own checks, and the same lines of the record
txt = open(out + "/e20/stdout.txt").read()
ok = "E20 reductions checks passed" in txt and all(f"N {n}: checks passed" in txt for n in (10, 150)) and "CHECK FAILED" not in txt
bad += not ok
print("E20: the program says " + ("checks passed, at N = 10 and 150" if ok else "NOT PASSED"))
kk = ("crops", "frame", "version", "sampling", "statistic", "compared_with")
r20 = {tuple(r[k] for k in kk): r for r in rows(res + "/e20-reductions/window/quiet-run1/e20_reductions_checks.csv") if r["version"] == "fkl" and r["crops"] in ("10", "150")}
n20 = {tuple(r[k] for k in kk): r for r in rows(out + "/e20/e20_reductions_checks.csv")}
d = [k for k in r20 if k not in n20 or n20[k] != r20[k]] + [k for k in n20 if k not in r20]
bad += len(d) + (not r20)
print(f"  check lines: {len(n20)} here, {len(r20)} in the record; every column equal in {len(r20) - len([k for k in d if k in r20])}; all ok=yes: {all(r['ok'] == 'yes' for r in n20.values())}")
bad += not all(r["ok"] == "yes" for r in n20.values())
for k in d[:20]: print("    DIFFERENT", " ".join(k))
print("GPU CHECK: " + ("every row equals the record" if not bad else f"{bad} DIFFERENCE(S)"))
sys.exit(1 if bad else 0)
