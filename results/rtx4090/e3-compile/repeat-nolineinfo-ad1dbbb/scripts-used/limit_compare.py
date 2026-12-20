#!/usr/bin/env python3
"""limit_compare.py <new folder> <earlier folder> <repository> <out prefix>

Variant B at N = 3,847 and 3,848: the new compiles (no -lineinfo, FKL ad1dbbb; <new folder>/e3_limit_B_<N>.csv and nvcc-stderr-B_<N>.txt) against the
earlier limit record (with -lineinfo, FKL 38c4f32; <earlier folder>/e3_limit_B_<N>.csv). param_space_bytes is scripts/e3_table.py:param_space of
<repository> (the formula the earlier record's tables used). The error text: the new one complete (from the stderr file), the earlier one as stored
(the sweep's first_error: the first error line cut at 300 characters); kernel names are shown as <kernel> with their length. Writes <out prefix>.csv
and <out prefix>.md.
"""
import csv
import os
import re
import sys

new_dir, old_dir, repo, prefix = sys.argv[1:5]
sys.path.insert(0, os.path.join(repo, "scripts"))
import e3_table  # noqa: E402

KERNEL = re.compile(r"_ZN2fk[0-9]+launch[A-Za-z]*DPP_Kernel[A-Za-z0-9_]*")


def row(path):
    rows = [r for r in csv.DictReader(line for line in open(path) if not line.startswith("#"))]
    assert len(rows) == 1, path
    return rows[0]


def mask(text):
    return KERNEL.sub(lambda m: f"<kernel, {len(m.group(0))} characters>", text)


def full_error(path):
    lines = [line for line in open(path).read().splitlines() if not line.startswith("=====") and line.strip()]
    return " | ".join(mask(line.strip()) for line in lines)


out = []
FIELDS = ["status", "cuda_wall_s", "cuda_peak_rss_mb", "registers", "spill_stores", "spill_loads", "stack_bytes", "cmem0_bytes", "sass_instructions", "text_bytes", "cubin_bytes"]
for n in (3847, 3848):
    new, old = row(os.path.join(new_dir, f"e3_limit_B_{n}.csv")), row(os.path.join(old_dir, f"e3_limit_B_{n}.csv"))
    rec = {"n": n, "param_space_bytes": e3_table.param_space("B", n), "param_space_hex": hex(e3_table.param_space("B", n))}
    for k in FIELDS:
        rec[f"new_{k}"], rec[f"earlier_{k}"] = new[k], old[k]
    rec["same_status"] = "yes" if new["status"] == old["status"] else "no"
    rec["new_error_complete"] = full_error(os.path.join(new_dir, f"nvcc-stderr-B_{n}.txt")) if new["status"] != "ok" else ""
    rec["earlier_error_as_stored"] = mask(old["why"])
    rec["earlier_error_stored_characters"] = len(old["why"])
    out.append(rec)
with open(prefix + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)
md = ["# Variant B at the kernel-parameter limit: without -lineinfo (FKL ad1dbbb) against the earlier limit record (with -lineinfo, FKL 38c4f32)", "",
      "written by limit_compare.py; param_space_bytes = scripts/e3_table.py:param_space('B', N); kernel names masked as <kernel, length>; times as data only.", "",
      "| quantity | N = 3,847 new | N = 3,847 earlier | N = 3,848 new | N = 3,848 earlier |", "|---|---|---|---|---|"]
md.append(f"| param_space_bytes | {out[0]['param_space_bytes']} ({out[0]['param_space_hex']}) | same formula | {out[1]['param_space_bytes']} ({out[1]['param_space_hex']}) | same formula |")
for k in FIELDS:
    md.append(f"| {k} | {out[0]['new_' + k]} | {out[0]['earlier_' + k]} | {out[1]['new_' + k]} | {out[1]['earlier_' + k]} |")
md += ["", "## The error of N = 3,848", "", f"- new, complete (2 lines of nvcc's stderr): `{out[1]['new_error_complete']}`",
       f"- earlier, as stored ({out[1]['earlier_error_stored_characters']} characters, the sweep's first_error cuts at 300): `{out[1]['earlier_error_as_stored']}`", ""]
open(prefix + ".md", "w").write("\n".join(md))
print("\n".join(md))
