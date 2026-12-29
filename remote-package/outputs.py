#!/usr/bin/env python3
"""Are the outputs of the attention programs right? It reads their CSV files, <folder>/*/e16_*.csv.

  python3 outputs.py <folder>                          a line for every row, then "outputs right", "OUTPUTS WRONG: <rows>" or "NO ROWS ..."
  python3 outputs.py --scalar <record of the step b4>  the variants of the _scalar rows that b4 has to run too, one name per line; the reason goes to stderr
  python3 outputs.py --passed <record of the step b4> <row> ...   the rows of FKL that passed, one name per line; why another one did not goes to stderr
  python3 outputs.py --right <folder of one run>       the rows of this run that are right for every D that they have, one name per line; the others go to stderr
  python3 outputs.py --since <record of the step smoke> <folder>   the smoke programs ran again in <folder>: what was right in the step smoke and is not right now? It goes to stderr in one line. What was not right
                                                       then either is no reason to stop, and is named on stdout. Without that record (an empty name) every failure is new. Exit code 0: nothing is new.
                                                       3: the same, but no program that allocates tensor memory was compared. 1: something is new, or no program is right
  python3 outputs.py --plans <new folder> <name of the CSV file> <folder of a pass> ...   before e16_plan_choices.py: copies of the CSV files of all complete passes, without the plans that must not be chosen: those
                                                       with a wrong output in any pass, or without a time in one. If it is the library's own choice, the whole point goes out. They are named, all of them in
                                                       <new folder>/left-out.txt. Exit code 0: nothing went out. 1: something did, or a pass does not count. 2: no complete pass, no copies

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
            with open(path, errors="replace") as f:
                for x in csv.DictReader((x for x in f if not x.startswith("#")), skipinitialspace=True):
                    if None in x or None in x.values():
                        raise ValueError(f"half a line in {os.path.basename(path)}")
                    yield x


def read(folder):   # (the rows up to the first line that cannot be read, "" or what is wrong). A program that was stopped or killed can leave half a line
    seen = []
    try:
        for x in rows(folder):
            judge(x)
            seen.append(x)
    except (KeyError, ValueError, csv.Error) as e:
        return seen, f"wrote a file that cannot be read ({type(e).__name__}: {e})"
    return seen, ""


def limit(row):   # the affine step moves the outputs to about 0.5, where the rounding to bf16 alone gives a mean error of 0.0007
    return 0.005 if not row.startswith("fkl_tmem_bf16") else 0.0015 if "epilogue" in row else 0.001


def judge(x):   # (is it wrong, what it is: "timed", "no GPU time", "check input" or "not run", a text)
    time = float(x["time_ms_median"] or 0)
    said = re.search(r"should be ([0-9.]+); got (\S+) to (\S+)", x["note"].replace(",", ";"))
    if time:
        error = float(x["mean_abs_err"] or "nan")
        return not error < limit(x["variant"]), "timed", f"{time:8.4f} ms, mean error {error:.2e}" + f", kernels {x['kernels']}" * bool(x["kernels"])   # Python counts them only in the starts with the GPU time
    if "NO GPU TIME" in x["note"]:   # it ran, and only its time is missing
        error = float(x["mean_abs_err"] or "nan")
        return not error < limit(x["variant"]), "no GPU time", f"{x['note'][:150]}, mean error {error:.2e}"
    if said:
        want, low, high = map(float, said.groups())
        return not (abs(low - want) < 0.02 and abs(high - want) < 0.02), "check input", f"check input: {low} to {high}, should be {want}"
    return False, "not run", x["note"][:150]   # a row that the library refuses is not a failure of the machine


def show(folder):
    wrong, count, again, late, without, broken = [], 0, 0, 0, [], []
    for program in sorted(glob.glob(os.path.join(folder, "*/"))):
        mine, why = read(program)
        if why:
            print(f"  WRONG {os.path.basename(program[:-1])} {why}")
            broken.append(os.path.basename(program[:-1]))
        for x in mine:
            bad, _, text = judge(x)
            count += 1
            wrong += [x["variant"]] * bad
            again += "GPU time from attempt" in x["note"]   # the records of CUPTI were not complete, and the program measured the row again: its time counts
            late += "the last records came with flush" in x["note"]   # they came late and are complete: its time counts too
            without += [x["variant"]] * ("NO GPU TIME" in x["note"])   # after the last attempt
            print(f"  {'WRONG ' if bad else ''}{x['variant']:28s} D{x['d']} S{x['seq']} {'causal' if x['causal'] in ('1', 'True') else 'dense'} {text}")
    if late:
        print(f"  GPU TIMES: {late} row{'s' * (late != 1)} with late records of CUPTI, which count like the others")
    if again or without:
        print(f"  GPU TIMES: {again} row{'s' * (again != 1)} measured again, with a GPU time now, {len(without)} {'has' if len(without) == 1 else 'have'} no GPU time" + ": " * bool(without) + ", ".join(f"{v} ({without.count(v)})" for v in dict.fromkeys(without)))
    print("OUTPUTS WRONG: " + ", ".join([f"{v} ({wrong.count(v)})" for v in dict.fromkeys(wrong)] + [f"the file of {p} cannot be read" for p in broken]) if wrong or broken else "outputs right" if count else "NO ROWS: no program wrote one, so no output was checked")


def problem(folder, row):   # why a run of a row does not count
    code, command = os.path.join(folder, "exit_code.txt"), os.path.join(folder, "command.txt")
    if not os.path.exists(code) or row not in re.split("[ =,]", open(command).read()):
        return "it did not run"
    if open(code).read().strip() != "0":
        return f"ended with exit code {open(code).read().strip()}"
    mine, why = read(folder)
    if why:
        return why
    mine = [(judge(x), x) for x in mine if x["variant"] == row]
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


def failure(folder):   # why a program did not end well, or "". run.sh writes stopped.txt if the time limit ended it, or if it gave no GPU time
    if os.path.exists(os.path.join(folder, "stopped.txt")):
        return open(os.path.join(folder, "stopped.txt")).read().strip()
    code = os.path.join(folder, "exit_code.txt")
    code = open(code).read().strip() if os.path.exists(code) else "none"
    return "" if code == "0" else "did not run" if code == "none" else f"ended with exit code {code}"


def programs(folder):   # {program: (why it failed or "", wrong rows, rows with a right output)}
    seen = {}
    for code in sorted(glob.glob(os.path.join(folder, "*", "exit_code.txt"))) if folder else []:
        here = os.path.dirname(code)
        mine, why = read(here)
        said = [(x["variant"], *judge(x)[:2]) for x in mine]
        wrong = {v for v, bad, _ in said if bad}
        seen[os.path.basename(here)] = failure(here) or why, wrong, {v for v, _, what in said if what == "timed"} - wrong
    return seen


def since(before, folder):
    old, now, new, right = programs(before), programs(folder), [], []
    for name, (why, wrong, good) in now.items():
        was, before_wrong, before_good = old.get(name, ("", set(), set()))
        if was:
            print(f"  {name} does not count here: in the step smoke it {was}")
            continue
        lost = {v for v in before_good - good if not v.endswith(("_alt", "_autotune"))}   # the choice of another plan can change from one time to the next
        if before_wrong:
            print(f"  {name}: already wrong in the step smoke: " + ", ".join(sorted(before_wrong)))
        if why:
            new.append(f"{name} {why}")
        elif wrong - before_wrong:
            new.append(f"{name} has a wrong output: " + ", ".join(sorted(wrong - before_wrong)))
        elif lost:
            new.append(f"{name} has no time any more: " + ", ".join(sorted(lost)))
        elif good:
            right.append(name)
    if new or not right:
        print(("; ".join(new) + (f". In the step {os.path.basename(before)} that was not so" if old else ". There is no step smoke to compare with")) if new else "no smoke program is right any more", file=sys.stderr)
        return 1
    return 0 if "cutlass77" in right else 3


def plans(out, name, passes):
    texts, problems = {}, []
    for folder in passes:
        path = os.path.join(folder, name)
        why = failure(folder) or ("" if os.path.exists(path) else f"wrote no {name}") or read(folder)[1]
        if why:
            problems.append(f"  {os.path.basename(folder)} does not count for the choice of the plans: it " + why)
        else:
            texts[os.path.basename(folder)] = open(path).read().splitlines()
    os.makedirs(out)
    table, error, times, gone = {}, {}, {}, {}   # point: the row of the library and the configuration. gone[point, plan]: why it is not in the choice
    for run, lines in texts.items():
        head = next((i for i, x in enumerate(lines) if x and not x.startswith("#")), len(lines))
        table[run] = lines[:head + 1], []
        for line, x in zip((y for y in lines[head + 1:] if y and not y.startswith("#")), rows(next(p for p in passes if os.path.basename(p) == run))):
            point = x["variant"].partition("@")[0], x["d"], x["seq"], x["causal"]
            table[run][1].append((line, point, x["variant"]))
            bad, what, text = judge(x)
            if bad:
                error.setdefault(x["variant"] if what == "check input" else (point, x["variant"]), f"{text.split(', kernels')[0]} in {run}")
            if what == "timed":
                times.setdefault((point, x["variant"]), set()).add(run)
    for (point, plan), had in times.items():
        if why := error.get((point, plan)) or error.get(plan):
            gone[point, plan] = "wrong output: " + why
        elif len(had) != len(texts):
            gone[point, plan] = f"a time in {len(had)} of {len(texts)} passes"
    named = [f"  NOT IN THE CHOICE: {plan} D{point[1]} S{point[2]} {'causal' if point[3] in ('1', 'True') else 'dense'}: {why}" + ("" if "@" in plan else ". It is the library's own choice, so the whole point goes out")
             for (point, plan), why in gone.items()]
    for run, (head, body) in table.items():
        with open(os.path.join(out, run + ".csv"), "w") as f:
            f.write("\n".join(head + [line for line, point, plan in body if (point, plan) not in gone and (point, point[0]) not in gone]) + "\n")
    with open(os.path.join(out, "left-out.txt"), "w") as f:
        f.writelines(x + "\n" for x in problems + named)
    print("\n".join(problems + named[:6]) + (f"\n  ... and {len(named) - 6} more (left-out.txt)" if len(named) > 6 else "") if problems or named else "", end="\n" if problems or named else "")
    return 2 if not texts else 1 if problems or named else 0


def scalar(record):
    for kind, variants in VARIANTS.items():
        plain, one, seen = f"fkl_tmem_{kind}", f"fkl_tmem_{kind}_scalar", {}
        for r in range(3):
            for x in read(os.path.join(record, f"round{r}"))[0]:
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


def main(a):
    if len(a) == 1 and not a[0].startswith("-"):
        show(a[0])
    elif len(a) == 2 and a[0] == "--scalar":
        scalar(a[1])
    elif len(a) == 2 and a[0] == "--right":
        right(a[1])
    elif len(a) == 3 and a[0] == "--since":
        return since(a[1], a[2])
    elif len(a) > 3 and a[0] == "--plans":
        return plans(a[1], a[2], a[3:])
    elif len(a) > 2 and a[0] == "--passed":
        passed(a[1], a[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":   # tables.py uses judge() and rows()
    sys.exit(main(sys.argv[1:]))
