# Copyright 2026 Oscar Amoros Huguet
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Chooses the plans of the rows that have several, from passes of their own before the timed starts (E16_PLANS=all e16_attention_rocm_hip, where every plan is a row <row>@<plan>):

  python3 choose_plans.py -o plans.tsv <pass>/e16_attention_rocm.csv [more passes: the median counts]        then E16_PLAN_CHOICES=plans.tsv for the timed starts

A row without a choice of its own (triton*: its autotuner would time the same list) gets its fastest plan. A row with one (ck_fmha*) gets a plan, and with it the row <row>_alt, only where a plan is faster
than the library's own choice. The first five columns are those of the file of scripts/e16_plan_choices.py. The times of these passes are no results.
"""
import argparse
import csv
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("csv", nargs="+")
    a = p.parse_args()
    times = {}
    for path in a.csv:
        with open(path) as f:
            for x in csv.DictReader((line for line in f if not line.startswith("#")), skipinitialspace=True):
                row, _, plan = x["variant"].partition("@")
                if x["time_ms_median"]:
                    if float(x["max_abs_err"]) > 0.2 or x["max_abs_err"] == "nan":
                        raise SystemExit(f"{path}: the output of {x['variant']} is wrong ({x['max_abs_err']})")
                    times.setdefault((row, int(x["d"]), int(x["seq"]), int(x["causal"])), {}).setdefault(plan, []).append(float(x["time_ms_median"]))
    lines = []
    for key, plans in sorted(times.items()):
        median = {plan: statistics.median(t) for plan, t in plans.items()}
        if set(median) == {""}:
            continue
        if len({len(t) for t in plans.values()}) != 1:
            raise SystemExit(f"{key}: the plans were not timed equally often")
        best = min(median, key=median.get)
        own = median.get("")
        print(*key, f"{len(median)} plans, fastest {best or 'the own choice'} {median[best]:.4f} ms" + (f", own choice {own:.4f} ms" if own else ""))
        if best:
            lines.append("\t".join([*map(str, key), best, f"{median[best]:.6f}", f"{own:.6f}" if own else "", str(len(median)), str(len(a.csv))]) + "\n")
    with open(a.output, "w") as f:
        f.write("\t".join(["#row", "d", "seq", "causal", "plan", "plan_ms", "own_choice_ms", "plans", "passes"]) + "\n")
        f.writelines(lines)
    print(f"{len(lines)} choices in {a.output}")


if __name__ == "__main__":
    main()
