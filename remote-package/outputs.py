#!/usr/bin/env python3
"""Are the outputs of the attention programs right? It reads their CSV files, <folder>/*/e16_*.csv.

  python3 outputs.py <folder>                          a line for every row, then "outputs right", "OUTPUTS WRONG: <rows>" or "NO ROWS ..."
  python3 outputs.py --plans <new folder> <name of the CSV file> <folder of a pass> ...   before e16_plan_choices.py: copies of the CSV files of all complete passes, without the plans that must not be chosen: those
                                                       with a wrong output in any pass, or without a time in one. If it is the library's own choice, the whole point goes out. They are named, all of them in
                                                       <new folder>/left-out.txt. Exit code 0: nothing went out. 1: something did, or a pass does not count. 2: no complete pass, no copies
  python3 outputs.py --passed <folder> ...             the new rows that may be timed, one per line: their program ended well and every output was right, in each of these folders. The check input decides nothing here
  python3 outputs.py --refused <folder of a program>   exit code 0 if the libraries refused every row of it: then it has nothing to time, and a missing GPU time is no failure
  python3 outputs.py --errors <folder>                 a table with the mean and the largest error of every row in every configuration, as the program wrote them, for the text file of hopper

An output is right if its mean error against the fp32 reference is below 0.005. FKL's new rows with wgmma have a smaller limit where the products are in bf16, 0.001, and 0.0015 with o * a + b: an output without one tile of 64 keys has an
error of only 0.0017 there. The check input tells whether a product in FP8 keeps small values. Exact is 0.57872, and a GPU that loses them gives 0.515625, as the
RTX 4090 does. So the rule of the coordinator for the H200 (2026-12-31): every element has to be from 0.4956 (0.515625 - 0.02) to 0.5987 (0.57872 + 0.02), and the mean errors have to pass too. A row outside of that
is in no table until the coordinator has decided. The values of every row are in its line."""
import csv
import glob
import os
import re
import sys

MEAN, LOW, HIGH = 0.005, 0.515625 - 0.02, 0.57872 + 0.02


ONLY_D = {"cutlass88_tma_bf16": ("64",)}   # a row that its library has for one D only


def limit(row):   # of the mean error
    return MEAN if not row.startswith("fkl_wgmma") or ("fp8" in row and "fp8kv" not in row) else 0.0015 if "epilogue" in row else 0.001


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
        return not all(LOW <= v <= HIGH for v in (low, high)), "check input", f"check input: {low} to {high}, exact is {want}, right from {LOW:.4f} to {HIGH:.4f}"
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


def failure(folder):   # why a program did not end well, or "". run.sh writes stopped.txt if the time limit ended it, or if it gave no GPU time
    if os.path.exists(os.path.join(folder, "stopped.txt")):
        return open(os.path.join(folder, "stopped.txt")).read().strip()
    code = os.path.join(folder, "exit_code.txt")
    code = open(code).read().strip() if os.path.exists(code) else "none"
    return "" if code == "0" else "did not run" if code == "none" else f"ended with exit code {code}"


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


def passed(folders):
    good = []
    for folder in folders:
        seen = {}   # row: [no wrong output, its configurations with an output]
        for program in glob.glob(os.path.join(folder, "*/")):
            mine, why = read(program)
            if why or open(os.path.join(program, "exit_code.txt")).read().strip() != "0":
                continue
            for x in mine:
                bad, what, _ = judge(x)
                row = seen.setdefault(x["variant"], [True, 0])
                row[0] &= not bad or what == "check input"
                row[1] += what in ("timed", "no GPU time")
        good.append({v for v, (right, n) in seen.items() if right and n})
    print("\n".join(sorted(set.intersection(*good))), end="\n" if set.intersection(*good) else "")


def refused(folder):   # every row has a message in place of a time, and none ran
    seen, why = read(folder)
    return bool(seen) and not why and all(judge(x)[1] == "not run" and x["note"].strip() for x in seen)


def incomplete(program, mine):   # after a crash: how far every row came that the command asked for. A row that the library refuses has its lines all the same
    asked = re.search(r"(?:E16_VARIANTS=|--rows )(\S+)", open(os.path.join(program, "command.txt")).read())
    for row in asked.group(1).split(",") if asked else ():
        there = {(x["d"], x["seq"], x["causal"] in ("1", "True")) for x in mine if x["variant"] == row and judge(x)[1] != "check input"}
        grid = [(d, s, c) for d in ONLY_D.get(row, ("64", "128")) for s in ("512", "1024", "2048", "4096", "8192") for c in (False, True)]
        missing = [p for p in grid if p not in there]
        if missing:
            d, s, c = missing[0]
            yield f"{row}: {len(grid) - len(missing)} of {len(grid)} configurations, the first one missing is D {d}, S {s}, {'causal' if c else 'dense'}"


def errors(folder):
    print("\t".join(("program", "row", "D", "S", "causal", "mean error", "largest error", "limit of the mean", "")))
    for program in sorted(glob.glob(os.path.join(folder, "*/"))):
        mine, why = read(program)
        for x in mine:
            bad, what, text = judge(x)
            print("\t".join((os.path.basename(program[:-1]), x["variant"], x["d"], x["seq"], "causal" if x["causal"] in ("1", "True") else "dense", x["mean_abs_err"], x["max_abs_err"], str(limit(x["variant"])),
                             "WRONG " * bad + ("" if what == "timed" else text))))
        if why:
            print(f"{os.path.basename(program[:-1])} {why}")
        for line in incomplete(program, mine):
            print(f"NOT COMPLETE in {os.path.basename(program[:-1])}: {line}")


def main(a):
    if len(a) == 1 and not a[0].startswith("-"):
        show(a[0])
    elif len(a) == 2 and a[0] == "--refused":
        return 0 if refused(a[1]) else 1
    elif len(a) == 2 and a[0] == "--errors":
        errors(a[1])
    elif len(a) > 1 and a[0] == "--passed":
        passed(a[1:])
    elif len(a) > 3 and a[0] == "--plans":
        return plans(a[1], a[2], a[3:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":   # tables.py uses judge() and rows()
    sys.exit(main(sys.argv[1:]))
