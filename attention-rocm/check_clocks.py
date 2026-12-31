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
"""Were all rows timed at the clock that this GPU keeps under load? For the output folder of run_starts.sh:

  python3 check_clocks.py <output folder>

After a pause this GPU sometimes stays far below its power limit and its usual clock for 0.3 to 0.9 s (1.9 instead of 2.4 GHz, 92 instead of 132 W), and the times of a row in this state are 15 to 20 percent too long.
The 2 s of warm-up are against that; this script shows whether they were enough. For every timed row it takes the samples of window/gpu_clocks.csv between its first and its last block and prints
  LOW POWER      the median power is below 90 percent of the median of all rows. Some rows are always like that (they wait for the memory or for the CPU), so this alone is not an error
  LOW CLOCK      the median clock is more than 5 percent below the highest one of the same row and configuration in the other starts
  MEMORY CLOCK   the share of the samples with a lowered memory clock is another one than in most starts of the same row and configuration. The GPU lowers this clock by itself during work that needs little memory; most rows
                 have it lowered in every start or in none
  SPREAD         the slowest block took more than 3 percent longer than the fastest one
It changes nothing and decides nothing.
"""
import bisect
import csv
import glob
import os
import statistics
import sys


def main():
    folder = sys.argv[1]
    with open(os.path.join(folder, "window", "gpu_clocks.csv")) as f:
        samples = [(int(x["time_ns"]) / 1e6, int(x["sclk_hz"]) / 1e6, int(x["power_uw"]) / 1e6, int(x["mclk_hz"]) / 1e6) for x in csv.DictReader(f) if x["power_uw"] and x["sclk_hz"] and x["mclk_hz"] and x["gpu_processes"]]
    times = [s[0] for s in samples]
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "*", "run*", "e16_attention_rocm.csv"))):
        with open(path) as f:
            for x in csv.DictReader((line for line in f if not line.startswith("#")), skipinitialspace=True):
                if x["time_ms_median"]:
                    s = samples[bisect.bisect_left(times, float(x["t_start_ms"])):bisect.bisect_right(times, float(x["t_end_ms"]))]
                    rows.append({"start": os.path.relpath(os.path.dirname(path), folder), "row": (x["variant"], int(x["d"]), int(x["causal"]), int(x["seq"])), "ms": float(x["time_ms_median"]),
                                 "spread": float(x["time_ms_max"]) / float(x["time_ms_min"]) - 1, "clock": statistics.median(v[1] for v in s) if s else None, "power": statistics.median(v[2] for v in s) if s else None,
                                 "memory": [round(v[3]) for v in s]})
    seen = [r for r in rows if r["clock"]]
    usual = statistics.median(r["power"] for r in seen)
    highest = {}
    lowered = {}
    top = max(s[3] for s in samples)
    for r in seen:
        r["lowered"] = sum(m < 0.95 * top for m in r["memory"]) / len(r["memory"])
        lowered.setdefault(r["row"], []).append(r["lowered"])
        highest[r["row"]] = max(highest.get(r["row"], 0), r["clock"])
    count = {"LOW POWER": 0, "LOW CLOCK": 0, "MEMORY CLOCK": 0, "SPREAD": 0}
    for r in rows:
        found = [name for name, is_so in (("LOW POWER", r["clock"] and r["power"] < 0.9 * usual), ("LOW CLOCK", r["clock"] and r["clock"] < 0.95 * highest[r["row"]]),
                                         ("MEMORY CLOCK", r["clock"] and abs(r["lowered"] - statistics.median(lowered[r["row"]])) > 0.2), ("SPREAD", r["spread"] > 0.03)) if is_so]
        for name in found:
            count[name] += 1
        if found:
            print(f"{r['start']:10s} {r['row'][0]:30s} D={r['row'][1]} causal={r['row'][2]} S={r['row'][3]}: {r['ms']:.4f} ms, blocks within {100 * r['spread']:.1f} %, " +
                  (f"{r['clock']:.0f} MHz, {r['power']:.0f} W, memory {' and '.join(map(str, sorted(set(r['memory']))))} MHz" if r["clock"] else "no sample") + "  " + ", ".join(found))
    print(f"{len(rows)} timed rows, {len(rows) - len(seen)} without a sample; median power {usual:.0f} W; " + ", ".join(f"{name}: {n}" for name, n in count.items()))


if __name__ == "__main__":
    main()
