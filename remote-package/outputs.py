#!/usr/bin/env python3
"""Are the outputs of the attention programs right? It reads their CSV files, <folder>/*/e16_*.csv.

  python3 outputs.py <folder>                          a line for every row, then "outputs right", "OUTPUTS WRONG: <rows>" or "NO ROWS ..."
  python3 outputs.py --scalar <record of the step b4>  the variants of the _scalar rows that b4 has to run too, one name per line; the reason goes to stderr
  python3 outputs.py --passed <record of the step b4> <row> ...   the rows of FKL that passed, one name per line; why another one did not goes to stderr
  python3 outputs.py --right <folder of one run>       the rows of this run that are right for every D that they have, one name per line; the others go to stderr

An output is right if its mean error against the fp32 reference is below 0.005 (FKL's bf16 rows on tensor memory: below 0.001, and with the affine step below 0.0015), and for the check input if every element is within 0.02 of its exact value.
A row passes the step b4 if its outputs are right in all 20 configurations of all its runs: of alone-<row> if it ran alone, else of the three rounds. The rules: AMD, 2026-12-28 (b4-day-tuning.md)."""
import csv
import glob
import os
import re
import statistics
import sys

CONFIGURATIONS = 20   # 10 for each D
VARIANTS = {"fp8": ["fkl_tmem_fp8_scalar_kv64", "fkl_tmem_fp8_scalar_pack4", "fkl_tmem_fp8_scalar_kv64_pack4"], "bf16": ["fkl_tmem_bf16_scalar_kv64", "fkl_tmem_bf16_scalar_kv128"]}


def rows(folder):
    for path in sorted(glob.glob(os.path.join(folder, "e16_*.csv"))):
        if not path.endswith("_repetitions.csv"):
            with open(path) as f:
                yield from csv.DictReader((x for x in f if not x.startswith("#")), skipinitialspace=True)


def limit(row):   # the affine step moves the outputs to about 0.5, where the rounding to bf16 alone gives a mean error of 0.0007
    return 0.005 if not row.startswith("fkl_tmem_bf16") else 0.0015 if "epilogue" in row else 0.001


def marks(x):   # what the program says about the pause before a call (the gate, see run.sh). A mark is no error
    return re.findall(r"GATE OF ITS OWN: [^;]*|NO GATE: [^;]*(?:; [^;]*CPU)?", x["note"] or "")


def judge(x):   # (is it wrong, what it is: "timed", "check input" or "not run", a text)
    time = float(x["time_ms_median"] or 0)
    said = re.search(r"should be ([0-9.]+); got (\S+) to (\S+)", x["note"].replace(",", ";"))
    if time:
        error = float(x["mean_abs_err"] or "nan")
        return not error < limit(x["variant"]), "timed", f"{time:8.4f} ms, mean error {error:.2e}, kernels {x['kernels']}" + "".join("; " + m for m in marks(x))
    if said:
        want, low, high = map(float, said.groups())
        return not (abs(low - want) < 0.02 and abs(high - want) < 0.02), "check input", f"check input: {low} to {high}, should be {want}"
    return False, "not run", x["note"][:150]   # a row that the library refuses is not a failure of the machine


def show(folder):
    wrong, count, had, without, long = [], 0, [], [], []
    for program in sorted(glob.glob(os.path.join(folder, "*/"))):
        for x in rows(program):
            bad, _, text = judge(x)
            count += 1
            wrong += [x["variant"]] * bad
            had += [x["variant"]] * any(m.startswith("GATE") for m in marks(x))
            without += [x["variant"]] * any(m.startswith("NO") for m in marks(x))
            long += [x["variant"]] * (float(x.get("gate_ms") or 0) >= 100)
            print(f"  {'WRONG ' if bad else ''}{x['variant']:28s} D{x['d']} S{x['seq']} {'causal' if x['causal'] in ('1', 'True') else 'dense'} {text}")
    for names, what in ((had, "THE PAUSE before a call: these rows had it"), (without, "THE PAUSE did not work, the time can be the one of the CPU"),
                        (long, "THE PAUSE was 100 ms or longer: the clock of the GPU can drop in it, to the disadvantage of these rows")):
        if names:
            print(f"  {what}: " + ", ".join(f"{v} ({names.count(v)})" for v in dict.fromkeys(names)))
    print("OUTPUTS WRONG: " + ", ".join(f"{v} ({wrong.count(v)})" for v in dict.fromkeys(wrong)) if wrong else "outputs right" if count else "NO ROWS: no program wrote one, so no output was checked")


def problem(folder, row):   # why a run of a row does not count
    code, command = os.path.join(folder, "exit_code.txt"), os.path.join(folder, "command.txt")
    if not os.path.exists(code) or row not in re.split("[ =,]", open(command).read()):
        return "it did not run"
    if open(code).read().strip() != "0":
        return f"ended with exit code {open(code).read().strip()}"
    mine = [(judge(x), x) for x in rows(folder) if x["variant"] == row]
    bad = [x for (wrong, _, _), x in mine if wrong]
    if bad:
        return f"{len(bad)} wrong outputs, the first one with D {bad[0]['d']}, S {bad[0]['seq']}"
    timed = {(x["d"], x["seq"], x["causal"]) for (_, what, _), x in mine if what == "timed"}
    if len(timed) != CONFIGURATIONS:
        return f"{len(timed)} configurations, not {CONFIGURATIONS}"
    return "" if "bf16" in row or any(what == "check input" for (_, what, _), _ in mine) else "no check input"


def passed(record, names):
    for row in names:
        alone = os.path.join(record, "alone-" + row)
        why = [(f, p) for f in ([alone] if os.path.isdir(alone) else [os.path.join(record, f"round{r}") for r in range(3)]) if (p := problem(f, row))]
        if why:
            print(f"  {row} DID NOT PASS: " + ("" if why[0][1] == "it did not run" else os.path.basename(why[0][0]) + ": ") + why[0][1], file=sys.stderr)
        else:
            print(row)


def right(folder):
    seen = {}
    for x in rows(folder):
        seen.setdefault(x["variant"], []).append(x)
    for row, mine in seen.items():
        bad = [x for x in mine if judge(x)[0]]
        timed = {(x["d"], x["seq"], x["causal"]) for x in mine if judge(x)[1] == "timed"}
        want = CONFIGURATIONS // 2 * len({x["d"] for x in mine})
        if bad or len(timed) != want:
            print(f"  {row} IS NOT RIGHT: " + (f"{len(bad)} wrong outputs, the first one with D {bad[0]['d']}, S {bad[0]['seq']}, mean error {bad[0]['mean_abs_err']}" if bad else f"{len(timed)} configurations, not {want}"), file=sys.stderr)
        else:
            print(row)


def scalar(record):
    for kind, variants in VARIANTS.items():
        plain, one, seen = f"fkl_tmem_{kind}", f"fkl_tmem_{kind}_scalar", {}
        for r in range(3):
            for x in rows(os.path.join(record, f"round{r}")):
                if x["variant"] in (plain, one) and judge(x)[1] == "timed":
                    seen[x["variant"], r, x["d"], x["seq"], x["causal"]] = x
        pairs = [(x, seen[one, *k[1:]]) for k, x in seen.items() if k[0] == plain and (one, *k[1:]) in seen]
        if len(pairs) != 3 * CONFIGURATIONS:
            why = f"the rule needs {3 * CONFIGURATIONS} pairs of times and has {len(pairs)}"
        else:
            ratio = statistics.median(float(a["time_ms_median"]) / float(b["time_ms_median"]) for a, b in pairs)
            errors = [(float(a[c]), float(b[c])) for a, b in pairs for c in ("max_abs_err", "mean_abs_err")]
            apart = [abs(x - y) / min(x, y) if min(x, y) > 0 else float(x != y) for x, y in errors]
            why = f"the median of the {len(pairs)} ratios is {ratio:.4f}, the errors differ by up to {100 * max(apart):.3f} %"
            if ratio <= 0.98 and all(x <= 0.001 for x in apart):   # all(): a nan is not below
                print(f"  {plain} / {one}: {why}: no more rows", file=sys.stderr)
                continue
        print(f"  {plain} / {one}: {why}: the variants of the _scalar row run too", file=sys.stderr)
        print("\n".join(variants))


if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
    show(sys.argv[1])
elif len(sys.argv) == 3 and sys.argv[1] == "--scalar":
    scalar(sys.argv[2])
elif len(sys.argv) == 3 and sys.argv[1] == "--right":
    right(sys.argv[2])
elif len(sys.argv) > 3 and sys.argv[1] == "--passed":
    passed(sys.argv[2], sys.argv[3:])
else:
    sys.exit(__doc__)
