#!/usr/bin/env python3
"""The tables of a record of the step clusters, and whether the record is complete.

  python3 clusters_table.py <record> <rounds> [probes] [compare]      (default: both parts)

compare: from compare/round<r>/d<D>/clusters_d<D>.csv, the files clusters.csv (one line per row and configuration) and clusters.md. A ratio is time / time of another row of the same process, in every round,
then the median of the rounds: below 1 is faster. There are two of them, because the cluster kernels do not ask whether a block-sparse mask skips a tile and the library does:
  /library   against FKL's own kernel
  /like      against the same kernel without this question ("library without the mask question"): what the clusters alone do
probes: from probes/multicast/clusters_multicast.csv, the rate of a multicast against the best way by which every block loads alone.
Exit 1 if a run is missing or does not count, a time is missing, or an output was wrong. The line of the problem says which one."""
import collections
import csv
import os
import statistics
import sys

record, rounds, parts = sys.argv[1], int(sys.argv[2]), sys.argv[3:] or ["probes", "compare"]
SEQS, CONFIGS = (512, 1024, 2048, 4096, 8192), [(c, s) for c in (0, 1) for s in (512, 1024, 2048, 4096, 8192)]
LIBRARY, LIKE, ROWS = "library", "library without the mask question", 17
problems, text = [], []


def stopped(folder):   # clusters.sh writes this file when it stops a run
    path = os.path.join(record, folder, "stopped.txt")
    if os.path.exists(path):
        problems.append(f"{folder} {open(path).read().strip()}")


def rows(path):
    name = os.path.relpath(path, record)
    stopped(os.path.dirname(name))
    if not os.path.exists(path):
        problems.append(f"{name} is missing")
        return []
    if os.path.exists(os.path.join(os.path.dirname(path), "does-not-count")):
        problems.append(f"{name} does not count: another program ran beside it")
        return []
    table = list(csv.DictReader(x for x in open(path) if not x.startswith("#")))
    if any(None in x.values() for x in table):
        problems.append(f"{name} ends inside a line")
    return [x for x in table if None not in x.values()]


def compare():
    out = []
    for d in (64, 128):
        ms, info, names = collections.defaultdict(dict), {}, []
        for r in range(rounds):
            table = rows(os.path.join(record, f"compare/round{r}/d{d}/clusters_d{d}.csv"))
            for x in table:
                key = (x["row"], int(x["causal"]), int(x["seq"]))
                where = f"round {r}, D {d}, {'causal' if key[1] else 'dense'}, S {key[2]}, {x['row']}"
                if x["row"] not in names:
                    names.append(x["row"])
                info[key] = x
                if x["check"] == "WRONG":
                    problems.append(f"{where}: wrong output, {x['values_not_as_library']} values differ")
                elif not float(x["ms_median"]) > 0:
                    problems.append(f"{where}: no time")
                else:
                    ms[key][r] = float(x["ms_median"])
            if table and collections.Counter((int(x["causal"]), int(x["seq"])) for x in table) != {c: ROWS for c in CONFIGS}:
                problems.append(f"round {r}, D {d}: not {ROWS} rows in each of the ten configurations")

        def ratios(row, base, c, s):
            a, b = ms[row, c, s], ms[base, c, s]
            return [a[r] / b[r] for r in sorted(a) if r in b]
        for c, s in CONFIGS:
            for n in names:
                x, lib, like = info.get((n, c, s)), ratios(n, LIBRARY, c, s), ratios(n, LIKE, c, s)
                if x and lib and like:
                    out.append([d, c, s, n, x["kind"], x["cluster"], x["check"], len(lib), f"{statistics.median(ms[n, c, s].values()):.5f}", f"{statistics.median(lib):.4f}", f"{min(lib):.4f}", f"{max(lib):.4f}",
                                f"{statistics.median(like):.4f}", f"{min(like):.4f}", f"{max(like):.4f}", x["active_blocks"], x["registers"], x["local_bytes"]])
        cell = lambda v: f"{statistics.median(v):.3f}" if v else "-"
        head = "| " + " | ".join(["row", "output"] + [f"dense {s}" for s in SEQS] + [f"causal {s}" for s in SEQS] + ["blocks at a time", "registers + spilled bytes"]) + " |"
        for base, title in ((LIBRARY, "time / time of the library"), (LIKE, "time / time of the library without the mask question")):
            text.extend(["", f"## D {d}: {title}", "", head, "|" + "---|" * 14])
            if base == LIBRARY:
                text.append(f"| *library, ms* | | " + " | ".join(cell(list(ms[LIBRARY, c, s].values())) for c, s in CONFIGS) + " | | |")
            for n in names:
                i = [info[n, c, 8192] for c in (0, 1) if (n, c, 8192) in info]
                text.append(f"| {n} | {', '.join(sorted({info[k]['check'] for k in info if k[0] == n}))} | " + " | ".join(cell(ratios(n, base, c, s)) for c, s in CONFIGS)
                            + " | " + ", ".join(dict.fromkeys(x["active_blocks"] for x in i)) + " | " + ", ".join(dict.fromkeys(f"{x['registers']} + {x['local_bytes']}" for x in i)) + " |")
        real = [n for n in names if n.startswith("clusters ")]
        for base, title in ((LIBRARY, "the library"), (LIKE, "the library without the mask question")):
            best = [(min(((statistics.median(v), n) for n in real if (v := ratios(n, base, c, s))), default=None), c, s) for c, s in CONFIGS]
            if all(b[0] for b in best):
                print(f"  D {d}, the fastest cluster kernel / {title}: dense " + " ".join(f"{b[0][0]:.3f}" for b in best[:5]) + ", causal " + " ".join(f"{b[0][0]:.3f}" for b in best[5:]) + " (S 512 to 8192)")
    with open(os.path.join(record, "clusters.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("d,causal,seq,row,kind,cluster,check,rounds,ms,over_library,over_library_min,over_library_max,over_like,over_like_min,over_like_max,active_blocks,registers,local_bytes".split(","))
        w.writerows(out)


def probes():
    for m in ("ask", "look", "barrier", "pass", "rate"):
        path = os.path.join(record, "probes", m, "stdout.txt")
        stopped(f"probes/{m}")
        if not os.path.exists(path) or f"{m}: complete" not in open(path, errors="replace").read().splitlines():
            problems.append(f"probes/{m} is missing or not complete")
        elif os.path.exists(os.path.join(os.path.dirname(path), "does-not-count")):
            problems.append(f"probes/{m} does not count: another program ran beside it")
    said = os.path.join(record, "probes/multicast/stdout.txt")
    last = ([""] + open(said, errors="replace").read().split("\n") if os.path.exists(said) else ["it did not run"])
    last = next((x for x in reversed(last) if x.strip()), "it printed nothing")
    if last != "multicast: complete":
        problems.append(f"probes/multicast did not end: {last[:200]}")
    table = rows(os.path.join(record, "probes/multicast/clusters_multicast.csv"))
    if table and (len(table) % 60 or any(x["check"] == "WRONG" for x in table)):
        problems.append("probes/multicast: a wrong output, or not 60 rows for each size of the data")
    groups = collections.defaultdict(dict)
    for x in table:
        groups[int(x["data_mib"]), int(x["tile_bytes"]), int(x["slots"]), int(x["group"])][x["way"]] = x
    text.extend(["", "## One load of a K and a V tile for all blocks of a cluster (multicast), against the same load by every block alone", "",
                 "tiles per us on the whole GPU; in brackets the cycles per tile of one group alone. Last column: multicast / the best of the other four", "",
                 "| data, MiB | tile, B | tiles on their way | blocks | small, no clusters | bulk, no clusters | small, clusters | bulk, clusters | multicast | multicast / best alone |", "|" + "---|" * 10])
    gain, ways = {}, ["small", "bulk", "small launched as clusters", "bulk launched as clusters", "multicast"]
    for (mib, tile, slots, n), g in sorted(groups.items()):
        v = [float(g[w]["tiles_per_us"]) if w in g else 0.0 for w in ways]
        cells = [f"{float(g[w]['tiles_per_us']):.1f} ({float(g[w]['alone_cycles_per_tile']):.0f})" if w in g and x > 0 else g[w]["check"] if w in g else "-" for w, x in zip(ways, v)]
        gain[mib, tile, slots, n] = f"{v[4] / max(v[:4]):{'.2f' if v[4] > 0.1 * max(v[:4]) else '.4f'}}" if v[4] > 0 and max(v[:4]) > 0 else "-"
        text.append(f"| {mib} | {tile} | {slots} | {n} | " + " | ".join(cells) + f" | {gain[mib, tile, slots, n]} |")
    for mib in sorted({k[0] for k in groups}):
        for tile in (4096, 8192):
            print(f"  multicast / the best way alone, {mib} MiB, tiles of {tile} B: " + "; ".join(f"{s} on the way: " + " ".join(gain.get((mib, tile, s, n), "-") for n in (2, 4, 8)) for s in (1, 2)) + " (clusters of 2, 4, 8)")


if "compare" in parts:
    compare()
if "probes" in parts:
    probes()
with open(os.path.join(record, "clusters.md"), "w") as f:
    f.write("# Thread block clusters: the record's tables (clusters_table.py)\n\n" + ("COMPLETE\n" if not problems else "NOT COMPLETE:\n" + "".join(f"- {p}\n" for p in problems)) + "\n".join(text) + "\n")
for p in problems[:20]:
    print("  " + p)
if len(problems) > 20:
    print(f"  {len(problems)} problems in all (clusters.md)")
sys.exit(1 if problems else 0)
