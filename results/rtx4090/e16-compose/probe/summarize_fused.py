#!/usr/bin/env python3
"""E16-COMPOSE probe: summary of a probe_cudnn CSV for the fused graphs (run 3: all 20 configurations).
Per graph: the outcome of heuristics mode A in every configuration (the failed step, or built with its plan), then every distinct refusal verbatim
(graph, heuristics, step, message) with the configurations that gave it. A fused graph (sdpa_*fused*, with or without _composite) that builds in any configuration is reported
as FUSED GRAPH BUILT and the script exits 2; a fused graph without a heuristics-A row in one of the 20 configurations is reported as MISSING (exit 1).
Usage: summarize_fused.py <probe CSV> <output folder>  (writes summary.txt and refusals-verbatim.txt; neither may exist)"""
import collections
import csv
import os
import sys

CONFIGS = [f"D={d} S={s} BH={max(4, 262144 // s)} causal={c}" for d in (64, 128) for s in (512, 1024, 2048, 4096, 8192) for c in (0, 1)]
FUSED = ("sdpa_affine_fused", "sdpa_affine_fused_bf16o", "sdpa_fp8kv_fused", "sdpa_affine_fused_composite", "sdpa_affine_fused_bf16o_composite", "sdpa_fp8kv_fused_composite")


def main():
    src, out = sys.argv[1], sys.argv[2]
    paths = [os.path.join(out, "summary.txt"), os.path.join(out, "refusals-verbatim.txt")]
    for p in paths:
        if os.path.exists(p):
            sys.exit(f"{p} exists")
    with open(src, newline="") as f:
        header = [line for line in f if line.startswith("#")]
    with open(src, newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    graphs = list(dict.fromkeys(r["graph"] for r in rows))
    summary = [f"source: {src} ({len(rows)} rows)", *[h.rstrip("\n") for h in header], ""]
    status = 0
    for g in graphs:
        a = {r["config"]: r for r in rows if r["graph"] == g and r["heuristics"] == "A"}
        fb = {r["config"]: r for r in rows if r["graph"] == g and r["heuristics"] == "A+FALLBACK"}
        outcome = collections.Counter(a[c]["step"] for c in a)
        summary.append(f"{g}: heuristics A in {len(a)} configuration(s): " + ", ".join(f"{k} {v}" for k, v in sorted(outcome.items()))
                       + (f"; A+FALLBACK in {len(fb)}: " + ", ".join(f"{k} {v}" for k, v in sorted(collections.Counter(r['step'] for r in fb.values()).items())) if fb else ""))
        if g in FUSED:
            missing = [c for c in CONFIGS if c not in a]
            if missing:
                status = max(status, 1)
                summary.append(f"  MISSING heuristics-A rows: {missing}")
            built = [r for r in rows if r["graph"] == g and r["step"] == "built"]
            for r in built:
                status = 2
                summary.append(f"  FUSED GRAPH BUILT: {r['config']} heuristics {r['heuristics']} plan {r['plan']} execute '{r['execute']}' max_abs_err {r['max_abs_err']} kernels {r['kernels']} {r['kernel_facts'][:200]}")
        for c in CONFIGS:
            if c in a:
                r = a[c]
                first = r["message"].strip().splitlines()[0] if r["message"].strip() else ""
                summary.append(f"  {c}: A {r['step']}" + (f" plan {r['plan']}" if r["step"] == "built" else f" | {first[:160]}")
                               + (f" | A+FALLBACK {fb[c]['step']}" if c in fb else ""))
    groups = collections.OrderedDict()
    for r in rows:
        if r["step"] != "built":
            groups.setdefault((r["graph"], r["heuristics"], r["step"], r["message"]), []).append(r["config"])
    verb = [f"Every distinct cuDNN refusal in {src}, verbatim, per (graph, heuristics, step, message), with the configurations that gave it.",
            "The message is the frontend's error_t (code, then message) as returned by the failed step.", ""]
    for (g, h, step, msg), cfgs in groups.items():
        verb.append(f"################ {g} | heuristics {h} | step {step} | {len(cfgs)} configuration(s): {'; '.join(cfgs)}")
        verb.append(msg.rstrip("\n"))
        verb.append("")
    summary.append("")
    summary.append({0: "RESULT: no fused graph built; every fused graph has a heuristics-A row in all 20 configurations",
                    1: "RESULT: MISSING rows (see above)", 2: "RESULT: FUSED GRAPH BUILT (see above)"}[status])
    with open(paths[0], "w") as f:
        f.write("\n".join(summary) + "\n")
    with open(paths[1], "w") as f:
        f.write("\n".join(verb) + "\n")
    print(summary[-1])
    sys.exit(status)


if __name__ == "__main__":
    main()
