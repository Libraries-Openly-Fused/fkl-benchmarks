#!/usr/bin/env python3
"""The tables of a record of the step clusters, and whether the record is complete.

  python3 clusters_table.py <record> <starts> [probes] [compare] [reduce]      (default: all three parts)

compare: from compare/whole<r>/d<D> (the whole call) and compare/gpu<r>/d<D> (the GPU time), the files clusters.csv (one line per row and configuration) and clusters.md. Every row has 20 repetitions in each start.
A row with a wrong output in a start for the whole call is in no table at this configuration, and one with a wrong output only with the GPU time is not in the tables of the GPU time.
A ratio is repetition i of a row / repetition i of another row in the same start, and the tables show the mean of all these ratios, 100 with five starts: below 1 is faster. ms is the mean of the 100 times.
_min and _max are the smallest and the largest mean of one start. There are two kinds of ratios, because the cluster kernels do not ask whether a block-sparse mask skips a tile and the library does:
  /library   against FKL's own kernel
  /like      against the same kernel without this question ("library without the mask question"): what the clusters alone do
probes: from probes/multicast/clusters_multicast.csv, the rate of a multicast against the best way by which every block loads alone.
reduce: ReduceDPP, from reduce/whole<r> (the whole call), reduce/gpu<r> (the GPU time) and reduce/check (what the driver launched). clusters_reduce.csv and a part of clusters.md:
  /reduce    the mean of the ratios with the row reduce, which ran in turn with every row, and the geometric mean over the 16 N
  /control   the mean time of a cluster row / the mean time of the row with the same blocks without clusters: what the clusters alone do. The two rows did not run in turn
  The answer. Clusters help if one cluster row fulfils two conditions for the whole call: (1) its geometric mean against reduce is below 1 by more than its starts differ (the largest minus the smallest geometric
  mean of one start), and (2) the same holds against its control. For (2) every start gives one value, the geometric mean of row / reduce divided by the one of control / reduce, and their mean counts.
  With (1) alone the gain can come from the number of its blocks. The rule was fixed before there was any number of a data-center GPU. The answer has three forms:
    CLUSTERS HELP   a judged row fulfils both conditions
    no              all four cluster rows were judged, and none does
    OPEN            every other case, with the reason for each row that could not be judged
  Judged: the driver's record proves the clusters of the row, and the row, its control and reduce have no wrong value in any start, and all times of the whole call in five starts at all 16 N.
  A row with a wrong value at any N, in any start, is in no table. A cluster row without the proof, or with other clusters than its name says, is in none either.
Exit 1 if a run is missing or does not count, a time is missing, or an output was wrong. The line of the problem says which one."""
import collections
import csv
import os
import statistics
import sys

record, starts, parts = sys.argv[1], int(sys.argv[2]), sys.argv[3:] or ["probes", "compare", "reduce"]
SEQS, CONFIGS = (512, 1024, 2048, 4096, 8192), [(c, s) for c in (0, 1) for s in (512, 1024, 2048, 4096, 8192)]
LIBRARY, LIKE, ROWS, REPETITIONS = "library", "library without the mask question", 17, 20
TIMES = {"whole": "the whole call", "gpu": "the GPU time"}
problems, text = [], []


def stopped(folder):   # clusters.sh writes this file when it stops a run
    path = os.path.join(record, folder, "stopped.txt")
    if os.path.exists(path):
        problems.append(f"{folder} {open(path).read().strip()}")


def rows(path, alone=True):   # alone=False: a run without times, to which another program does no harm
    name = os.path.relpath(path, record)
    stopped(os.path.dirname(name))
    if not os.path.exists(path):
        problems.append(f"{name} is missing")
        return []
    if alone and os.path.exists(os.path.join(os.path.dirname(path), "does-not-count")):
        problems.append(f"{name} does not count: another program ran beside it")
        return []
    table = list(csv.DictReader(x for x in open(path) if not x.startswith("#")))
    if any(None in x.values() for x in table):
        problems.append(f"{name} ends inside a line")
    return [x for x in table if None not in x.values()]


def repetitions(path):   # {(version, causal, S): [20 times]}. clusters_compare.cu writes the name of a row as a version: without colons, with _ for a blank
    out = collections.defaultdict(list)
    for x in rows(path):
        _, c, s = x["point"].split("_")
        if int(x["repetition"]) == len(out[x["version"], int(c[1:]), int(s[1:])]):
            out[x["version"], int(c[1:]), int(s[1:])].append(float(x["time_ms"]))
    return out


def compare():
    out, kinds = [], ("whole", "gpu")
    for d in (64, 128):
        ms, info, names, wrong = {k: collections.defaultdict(dict) for k in kinds}, {}, [], collections.defaultdict(set)
        for kind in kinds:
            for r in range(1, starts + 1):
                f = f"compare/{kind}{r}/d{d}"
                table = rows(os.path.join(record, f, f"clusters_d{d}.csv"))
                each = repetitions(os.path.join(record, f, f"clusters_d{d}{'_gpu' if kind == 'gpu' else ''}_repetitions.csv")) if table else {}
                for x in table:
                    key = (x["row"], int(x["causal"]), int(x["seq"]))
                    where = f"{kind}{r}, D {d}, {'causal' if key[1] else 'dense'}, S {key[2]}, {x['row']}"
                    times = each.get((x["row"].replace(":", "").replace(" ", "_"), *key[1:]), [])
                    if x["row"] not in names:
                        names.append(x["row"])
                    if key not in info or x["check"] == "WRONG":
                        info[key] = x
                    if x["check"] == "WRONG":
                        problems.append(f"{where}: wrong output, {x['values_not_as_library']} values differ")
                        wrong[key].add(kind)
                    elif len(times) != REPETITIONS or not min(times) > 0:
                        problems.append(f"{where}: {len(times)} times, not {REPETITIONS} above zero{': ' + x['note'] if x['note'] else ''}")
                    else:
                        ms[kind][key][r] = times
                if table and collections.Counter((int(x["causal"]), int(x["seq"])) for x in table) != {c: ROWS for c in CONFIGS}:
                    problems.append(f"{kind}{r}, D {d}: not {ROWS} rows in each of the ten configurations")
        for key, where in wrong.items():   # wrong in a start for the whole call: in no table. Wrong only with the GPU time: not in the tables of the GPU time
            for kind in kinds if "whole" in where else ("gpu",):
                ms[kind].pop(key, None)

        def ratios(kind, row, base, c, s):   # one list for each start
            a, b = ms[kind].get((row, c, s), {}), ms[kind].get((base, c, s), {})
            return [[x / y for x, y in zip(a[r], b[r])] for r in sorted(a) if r in b]

        def mean(series):   # of all values of all starts
            return statistics.fmean(x for one in series for x in one)
        for c, s in CONFIGS:
            for n in names:
                x, line = info.get((n, c, s)), []
                for kind in kinds:
                    lib, like = ratios(kind, n, LIBRARY, c, s), ratios(kind, n, LIKE, c, s)
                    line += [len(lib), sum(map(len, lib)), f"{mean(ms[kind][n, c, s].values()):.5f}", *(f"{y:.4f}" for v in (lib, like) for y in (mean(v), min(map(statistics.fmean, v)), max(map(statistics.fmean, v))))] if lib and like else [""] * 9
                if x and any(line):
                    out.append([d, c, s, n, x["kind"], x["cluster"], x["check"], *line, x["active_blocks"], x["registers"], x["local_bytes"]])
        cell = lambda v: f"{mean(v):.3f}" if v else "-"
        head = "| " + " | ".join(["row", "output"] + [f"dense {s}" for s in SEQS] + [f"causal {s}" for s in SEQS] + ["blocks at a time", "registers + spilled bytes"]) + " |"
        for kind in kinds:
            for base, title in ((LIBRARY, "time / time of the library"), (LIKE, "time / time of the library without the mask question")):
                text.extend(["", f"## D {d}, {TIMES[kind]}: {title}", "", head, "|" + "---|" * 14])
                if base == LIBRARY:
                    text.append(f"| *library, ms* | | " + " | ".join(cell(list(ms[kind].get((LIBRARY, c, s), {}).values())) for c, s in CONFIGS) + " | | |")
                for n in names:
                    i = [info[n, c, 8192] for c in (0, 1) if (n, c, 8192) in info]
                    text.append(f"| {n} | {', '.join(sorted({info[k]['check'] for k in info if k[0] == n}))} | " + " | ".join(cell(ratios(kind, n, base, c, s)) for c, s in CONFIGS)
                                + " | " + ", ".join(dict.fromkeys(x["active_blocks"] for x in i)) + " | " + ", ".join(dict.fromkeys(f"{x['registers']} + {x['local_bytes']}" for x in i)) + " |")
            real = [n for n in names if n.startswith("clusters ")]
            for base, title in ((LIBRARY, "the library"), (LIKE, "the library without the mask question")):
                best = [(min(((mean(v), n) for n in real if (v := ratios(kind, n, base, c, s))), default=None), c, s) for c, s in CONFIGS]
                if all(b[0] for b in best):
                    print(f"  D {d}, {TIMES[kind]}, the fastest cluster kernel / {title}: dense " + " ".join(f"{b[0][0]:.3f}" for b in best[:5]) + ", causal " + " ".join(f"{b[0][0]:.3f}" for b in best[5:]) + " (S 512 to 8192)")
    with open(os.path.join(record, "clusters.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("d,causal,seq,row,kind,cluster,check".split(",") + [f"{k}_{x}" for k in kinds for x in "starts,repetitions,ms,over_library,over_library_min,over_library_max,over_like,over_like_min,over_like_max".split(",")]
                   + ["active_blocks", "registers", "local_bytes"])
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


# row: the blocks of its clusters, its control
REDUCE = {"reduce": (1, ""), "clusters_2": (2, "blocks_3136"), "clusters_4": (4, "blocks_3136"), "clusters_8": (8, "blocks_3136"), "blocks_3136": (1, ""), "cluster_per_crop": (8, "blocks_8"), "blocks_8": (1, "")}
POLICIES = {"reduce": "fk::ReduceDPPPolicy>", "clusters_2": "::InClusters<2", "clusters_4": "::InClusters<4", "clusters_8": "::InClusters<8", "blocks_3136": "::Blocks3136>", "cluster_per_crop": "::ClusterPerCrop>",
            "blocks_8": "::Blocks8>"}   # in the name of the kernel
CROPS, FRAMES, STATISTICS, STARTS = [1, *range(10, 151, 10)], ("probe", "frame"), 5, 5
CANDIDATES, CONTROLS = [n for n in REDUCE if REDUCE[n][0] > 1], [n for n in REDUCE if n != "reduce" and REDUCE[n][0] == 1]


def launched(plan):   # {(row, crops): record of the driver}, and {row: reason} for the rows that go out. The rows without clusters need no proof, but a record that contradicts them takes them out too
    path, bad, out = os.path.join(record, "reduce/check/clusters_launches.csv"), {}, collections.defaultdict(list)
    if os.path.exists(path):
        last = open(path).read().rstrip().split("\n")[-1]
        if not last.startswith("# ") or not last.endswith(" 0 lost"):
            problems.append(f"reduce/check/clusters_launches.csv is not complete: {last[:100]}")
        for x in csv.DictReader(y for y in open(path) if not y.startswith("#")):
            row = next((n for n, policy in POLICIES.items() if policy in (x["kernel"] or "")), None)
            if row:
                out[row, int(x["grid_z"])].append(x)
    if not out:
        problems.append(f"reduce/check/clusters_launches.csv {'has no kernel of ReduceDPP' if os.path.exists(path) else 'is missing'}: no proof of the clusters")
        return {}, {n: "no proof of its clusters" for n in CANDIDATES}
    for n in REDUCE:
        gone = []
        for c in CROPS:
            seen, want = out.get((n, c), []), plan.get((n, c))
            facts = {(max(1, int(x["cluster_x"])), int(x["cluster_y"]) <= 1 and int(x["cluster_z"]) <= 1, int(x["grid_x"]), int(x["block_x"])) for x in seen}
            if want and facts - {(REDUCE[n][0], True, int(want["blocks"]), 128)}:
                problems.append(f"reduce, N {c}, {n}: the driver launched {', '.join(f'{f[2]} blocks of {f[3]} threads per crop in clusters of {f[0]}' for f in sorted(facts))} in {len(seen)} calls"
                                f", not {want['blocks']} blocks in clusters of {REDUCE[n][0]} in {len(FRAMES)} calls")
                bad[n] = "the driver launched something else"
            elif not want or len(seen) < len(FRAMES):
                gone.append(str(c))
        if gone:
            problems.append(f"reduce, {n}: the plan or the record of the launches is not complete at N {', '.join(gone)}")
            if n in CANDIDATES:
                bad.setdefault(n, "no proof of its clusters")
    return {k: v[0] for k, v in out.items()}, bad


def reduce():
    def say(line):
        print("  " + line)
        text.append(line + "  ")

    if not os.path.isdir(os.path.join(record, "reduce")):
        problems.append("the part reduce did not run (the log of the step says why)")
        say("ReduceDPP, the answer: OPEN: the part reduce did not run")
        return
    folders = ["check"] + [f"{kind}{r}" for r in range(1, starts + 1) for kind in ("whole", "gpu")]
    out, unchecked, notes = {}, set(), []   # out: {row: reason} for the rows that are in no table. unchecked: (start, row) without all checks before the times
    for f in folders:
        checks, seen = rows(os.path.join(record, "reduce", f, "clusters_reduce_checks.csv"), f != "check"), collections.Counter()   # check times nothing
        for x in checks:
            if x["ok"] not in ("yes", "no"):   # the program was stopped while it wrote this line
                continue
            seen[x["version"], x["crops"], x["frame"]] += 1
            if x["ok"] == "no":
                problems.append(f"reduce/{f}, N {x['crops']}, {x['frame']}, {x['version']}: WRONG: {x['statistic']}, {x['differing_values']} of {x['values']} values")
                out.setdefault(x["version"], f"wrong or not run in {f}")
        gone = [n for n in REDUCE if n not in out and any(seen[n, str(c), w] != STATISTICS for c in CROPS for w in FRAMES)]
        unchecked.update((f, n) for n in gone)
        if checks and gone:
            problems.append(f"reduce/{f}: the checks are not complete for {', '.join(gone)}")
    plan = {(x["version"], int(x["crops"])): x for x in rows(os.path.join(record, "reduce/check/clusters_reduce_plan.csv"), False)}
    driver, bad = launched(plan)
    out = bad | out
    if out:
        notes.append("In no table: " + ", ".join(f"{n} ({out[n]})" for n in REDUCE if n in out) + ". The problems above have the details")
    ms = {}   # {(kind, row, crops): {start: (times of the row, times of reduce)}}
    for kind in ("whole", "gpu"):
        for r in range(1, starts + 1):
            f, each = f"reduce/{kind}{r}", collections.defaultdict(list)
            for x in rows(os.path.join(record, f, f"clusters_reduce{'_gpu' if kind == 'gpu' else ''}_repetitions.csv")):
                each[x["pair"], x["version"], int(x["point"])].append(float(x["time_ms"]))
            if not each and not any(x.startswith(f + "/") for x in problems):   # the file is there, without a time
                problems.append(f"{f}: no times (stdout.txt says why)")
            monitor = os.path.join(record, f, "monitor.txt")
            if each and os.path.exists(monitor) and os.path.getsize(monitor):
                problems.append(f"{f} does not count: another program ran beside it")
                each = {}
            for n in REDUCE:
                missing = []
                for c in CROPS if n != "reduce" and n not in out and each else []:
                    a, b = each.get((f"{n}|reduce", n, c), []), each.get((f"{n}|reduce", "reduce", c), [])
                    if len(a) == len(b) == REPETITIONS and min(a + b) > 0:
                        ms.setdefault((kind, n, c), {})[r] = (a, b)
                    else:
                        missing.append(str(c))
                if missing:
                    problems.append(f"{f}, {n}: not {REPETITIONS} times at N {', '.join(missing)} (stdout.txt says why)")
    if "reduce" in out:
        ms = {}

    def ratios(kind, n, c):   # one list for each start
        return [[x / y for x, y in zip(*v)] for _, v in sorted(ms.get((kind, n, c), {}).items())]

    def mean(kind, n, c, which=0):
        return statistics.fmean(x for v in ms[kind, n, c].values() for x in v[which])

    def means(kind, n):   # the mean ratio at every N, and the geometric mean over all N of each start. None if one is missing
        if any(len(ms.get((kind, n, c), {})) != starts for c in CROPS):
            return None
        at = [[statistics.fmean(v) for v in ratios(kind, n, c)] for c in CROPS]
        return [statistics.fmean(v) for v in at], [statistics.geometric_mean(v[r] for v in at) for r in range(starts)], [max(v) - min(v) for v in at]

    def control(kind, n, c):
        k = REDUCE[n][1]
        return mean(kind, n, c) / mean(kind, k, c) if k and len(ms.get((kind, n, c), {})) == len(ms.get((kind, k, c), {})) == starts else None   # two means: only with all starts of both

    lines = []
    for c in CROPS:
        for n in REDUCE:
            p, d = plan.get((n, c)), driver.get((n, c))
            if n in out or not p:
                continue
            line = [c, n, REDUCE[n][1], p["block_elements"], p["blocks"], p["empty_blocks"], REDUCE[n][0], p["clusters"], d["clusters_at_a_time"] if d and REDUCE[n][0] > 1 else "", p["blocks_at_a_time_without_clusters"]]
            for kind in ("whole", "gpu"):
                v = ratios(kind, n, c)
                if n == "reduce":   # the mean over all its pairs
                    all_ = [mean(kind, m, c, 1) for m in REDUCE if (kind, m, c) in ms]
                    line += ["", "", f"{statistics.fmean(all_):.6f}" if all_ else "", "", "", "", ""]
                elif v:
                    s, k = [statistics.fmean(x) for x in v], control(kind, n, c)
                    line += [len(v), sum(map(len, v)), f"{mean(kind, n, c):.6f}", f"{statistics.fmean(x for y in v for x in y):.4f}", f"{min(s):.4f}", f"{max(s):.4f}", f"{k:.4f}" if k else ""]
                else:
                    line += [""] * 7
            lines.append(line)
    with open(os.path.join(record, "clusters_reduce.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("crops,row,control,block_elements,blocks,empty_blocks,cluster,clusters,clusters_at_a_time,blocks_at_a_time_without_clusters".split(",")
                   + [f"{k}_{x}" for k in ("whole", "gpu") for x in ("starts", "repetitions", "ms", "over_reduce", "over_reduce_min", "over_reduce_max", "over_control")])
        w.writerows(lines)

    names, head = TIMES, "| row | " + " | ".join(f"N {c}" for c in CROPS)
    text.extend(["", "## ReduceDPP (E20: N crops, resized and reduced) with thread block clusters", "", *notes])
    for kind in ("whole", "gpu"):
        text.extend(["", f"### {names[kind]}: time / time of `reduce`", "", head + " | geometric mean | of one start |", "|" + "---|" * (len(CROPS) + 3)])
        base = [[mean(kind, m, c, 1) for m in REDUCE if (kind, m, c) in ms] for c in CROPS]
        text.append("| *reduce, us* | " + " | ".join(f"{1000 * statistics.fmean(v):.1f}" if v else "-" for v in base) + " | | |")
        for n in REDUCE:
            if n != "reduce" and n not in out:
                g = means(kind, n)
                text.append(f"| {n} | " + " | ".join(f"{statistics.fmean(x for y in v for x in y):.3f}" if (v := ratios(kind, n, c)) else "-" for c in CROPS)
                            + (f" | {statistics.geometric_mean(g[0]):.3f} | {min(g[1]):.3f} to {max(g[1]):.3f} |" if g else " | - | - |"))
        text.extend(["", f"### {names[kind]}: time / time of the same blocks without clusters", "", head + " | geometric mean |", "|" + "---|" * (len(CROPS) + 2)])
        for n in CANDIDATES:
            v = [control(kind, n, c) for c in CROPS]
            text.append(f"| {n} / {REDUCE[n][1]} | " + " | ".join(f"{x:.3f}" if x else "-" for x in v) + (f" | {statistics.geometric_mean(v):.3f} |" if all(v) else " | - |"))
    text.extend(["", "### What ran: blocks of a crop x elements of a block; the clusters of a crop; how many of these clusters (or blocks, without clusters) the GPU can run at a time", "", head + " |", "|" + "---|" * (len(CROPS) + 1)])
    for n in [m for m in REDUCE if m not in out]:
        cells = []
        for c in CROPS:
            p, d = plan.get((n, c)), driver.get((n, c))
            empty = f" ({p['empty_blocks']} empty)" if p and p["empty_blocks"] != "0" else ""
            cells.append("-" if not p else f"{p['blocks']} x {p['block_elements']}{empty}; " + (f"{p['clusters']} of {REDUCE[n][0]}; {d['clusters_at_a_time'] if d else '?'} clusters" if REDUCE[n][0] > 1 else f"{p['blocks_at_a_time_without_clusters']} blocks"))
        text.append(f"| {n} | " + " | ".join(cells) + " |")
    text.extend(["", "The library asks the driver in every call with clusters how large a cluster can be. This time of the CPU is in the whole call, and not in the GPU time.", ""])

    def faster(kind, n):   # (the geometric mean, whether it is below 1 by more than the starts differ, the N where the row is faster in this sense)
        g = means(kind, n)
        if not g:
            return None
        m = statistics.geometric_mean(g[0])
        return m, 1 - m > max(g[1]) - min(g[1]), [c for c, x, d in zip(CROPS, g[0], g[2]) if 1 - x > d]
    for kind in ("whole", "gpu"):
        say(f"ReduceDPP, {names[kind]}, row / reduce, geometric mean over the 16 N: " + ", ".join(f"{n} {faster(kind, n)[0]:.3f}" if faster(kind, n) else f"{n} -" for n in REDUCE if n != "reduce"))
        both = {n: [control(kind, n, c) for c in CROPS] for n in CANDIDATES}
        say(f"ReduceDPP, {names[kind]}, row / the same blocks without clusters: " + ", ".join(f"{n} {statistics.geometric_mean(v):.3f}" if all(v) else f"{n} -" for n, v in both.items()))

    def unjudged(n):   # why this cluster row cannot be judged, or ""
        three = (n, ""), (REDUCE[n][1], f"its control {REDUCE[n][1]}: "), ("reduce", "reduce: ")
        if starts < STARTS:
            return f"only {starts} of {STARTS} starts"
        for m, name in three:
            if m in out:
                return name + out[m]
        for m, name in three[:2]:   # the times of reduce stand beside the ones of every row
            gone = [f"whole{r}" for r in range(1, starts + 1) if any(r not in ms.get(("whole", m, c), {}) for c in CROPS)]
            if gone:
                return name + "not all times in " + " and ".join(gone)
        for m, name in three:
            gone = [f"whole{r}" for r in range(1, starts + 1) if (f"whole{r}", m) in unchecked]
            if gone:
                return name + "not all checks in " + " and ".join(gone)
        return ""
    why = {n: unjudged(n) for n in CANDIDATES}
    judged, open_ = [n for n in CANDIDATES if not why[n]], ", ".join(f"{n}: {why[n]}" for n in CANDIDATES if why[n])
    f, against = {n: faster("whole", n) for n in REDUCE if n != "reduce"}, {}   # condition (1), and the five values of condition (2)
    for n in judged:
        against[n], s = [a / b for a, b in zip(means("whole", n)[1], means("whole", REDUCE[n][1])[1])], means("whole", n)[1]
        say(f"ReduceDPP, the whole call over all N, {n}: / reduce {f[n][0]:.3f} (starts {min(s):.3f} to {max(s):.3f}), / {REDUCE[n][1]} {statistics.fmean(against[n]):.3f} (starts {min(against[n]):.3f} to {max(against[n]):.3f})")
    second = {n: 1 - statistics.fmean(v) > max(v) - min(v) for n, v in against.items()}
    yes = [n for n in judged if f[n][1] and second[n]]
    say("ReduceDPP, the answer: " + (f"CLUSTERS HELP on this GPU: {', '.join(yes)}" + (f". Not judged: {open_}" if open_ else "") if yes else f"OPEN: {open_}" if open_
                                     else "no, over all N no cluster row is faster than reduce and than the same blocks without clusters by more than the starts differ"))
    for n in judged:
        if f[n][1] and not second[n]:
            say(f"ReduceDPP: {n} is faster than reduce, but it is not faster than the same blocks without clusters ({REDUCE[n][1]}) by more than the starts differ")
        elif not f[n][1] and f[n][2]:
            say(f"ReduceDPP: {n} is faster than reduce only at N {', '.join(map(str, f[n][2]))}")
    for n in CONTROLS:
        if starts >= STARTS and f[n] and f[n][1]:
            say(f"ReduceDPP: {n}, which has no clusters, is faster than reduce too ({f[n][0]:.3f}): this part of a gain comes from the number of the blocks")


if "compare" in parts:
    compare()
if "probes" in parts:
    probes()
if "reduce" in parts:
    reduce()
problems = list(dict.fromkeys(problems))   # a run that was stopped is named once
with open(os.path.join(record, "clusters.md"), "w") as f:
    f.write("# Thread block clusters: the record's tables (clusters_table.py)\n\n" + ("COMPLETE\n" if not problems else "NOT COMPLETE:\n" + "".join(f"- {p}\n" for p in problems)) + "\n".join(text) + "\n")
for p in problems[:20]:
    print("  " + p)
if len(problems) > 20:
    print(f"  {len(problems)} problems in all (clusters.md)")
sys.exit(1 if problems else 0)
