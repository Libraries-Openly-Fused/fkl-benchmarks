#!/usr/bin/env python3
"""PART E item 1: the compile cost of one FKL call, E3's way. Compiles the translation units of fkl-self/kernel-tus/ (ten since the pin of FKL #449)
of a worktree with E3's nvcc command WITHOUT -lineinfo (results/rtx4090/e3-compile/repeat-nolineinfo-ad1dbbb: scripts/e3_sweep.py's command) plus -c
(a TU has no main, so the output is the object, not a program), one compile at a time, pinned to one core (taskset -c <core>) under GNU time -v:

  nvcc -std=c++17 -O3 -DNDEBUG --generate-code=arch=compute_89,code=[compute_89,sm_89] --threads 1 -ftemplate-depth=1000 --resource-usage
       --time <work>/<tu>.r<k>.time.csv -I <worktree>/external/fkl/include -c <worktree>/fkl-self/kernel-tus/<tu>.cu -o <work>/<tu>.r<k>.o

Rounds: every TU once per round, in the order of --tus, round 2 in the reverse order (--reverse-rounds). Per compile one CSV row: the wall time
(time.perf_counter around the run, as e3_sweep.py's cuda_wall_s) and GNU time -v's elapsed, user, system time, peak resident set (KiB and MiB), faults,
context switches and file system I/O; nvcc --time's phases (parsed by e3_sweep.py's own phase_times) and ptxas's resources (e3_sweep.py's
ptxas_resources: the first kernel's); the number of kernels ptxas reports and the registers of each, in its order
(kernels, registers_all: a unit with the short FlashAttentionMmaDPP compiles one kernel per tile); the object's size and SHA-256. GNU time -v's file, nvcc's stderr and its --time file are kept per compile in <out>/compiles/<label>/.
A compile whose status is not ok stops the run (exit 1). Nothing is executed but nvcc.
  tu_compile.py --worktree W --tus a,b,... --rounds 3 --reverse-rounds 2 --core 8 --out OUT --work WORK --csv NAME [--label L]
"""
import argparse, csv, datetime, hashlib, os, re, shutil, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--worktree", required=True)
ap.add_argument("--tus", required=True)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--reverse-rounds", default="2")
ap.add_argument("--core", type=int, default=8)
ap.add_argument("--timeout", type=int, default=3600)
ap.add_argument("--out", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--label", default="")
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.worktree, "scripts"))
import e3_sweep  # noqa: E402  (E3's own parsers: phase_times, ptxas_resources)

cuda_home = os.environ.get("FKLB_CUDA_HOME") or sys.exit("source env-cuda13.4.sh first (FKLB_CUDA_HOME)")
nvcc = os.path.join(cuda_home, "bin", "nvcc")
include = os.path.join(a.worktree, "external", "fkl", "include")
tus = a.tus.split(",")
for t in tus:
    if not os.path.isfile(os.path.join(a.worktree, "fkl-self", "kernel-tus", t + ".cu")):
        sys.exit(f"no TU {t}")
rev = {int(x) for x in a.reverse_rounds.split(",") if x}
CD = os.path.join(a.out, "compiles", a.label or "unlabelled")
os.makedirs(CD, exist_ok=True)
os.makedirs(a.work, exist_ok=True)
path = os.path.join(a.out, a.csv)
if os.path.exists(path):
    sys.exit(f"{path} exists")
TV = {"Elapsed (wall clock) time (h:mm:ss or m:ss)": "time_elapsed_s", "User time (seconds)": "user_s", "System time (seconds)": "sys_s",
      "Percent of CPU this job got": "cpu_percent", "Maximum resident set size (kbytes)": "peak_rss_kib",
      "Major (requiring I/O) page faults": "major_faults", "Minor (reclaiming a frame) page faults": "minor_faults",
      "Voluntary context switches": "voluntary_cs", "Involuntary context switches": "involuntary_cs",
      "File system inputs": "fs_inputs", "File system outputs": "fs_outputs", "Exit status": "time_exit_status"}
cols = ["label", "round", "position", "tu", "status", "why", "start", "wall_s"] + list(TV.values()) + ["peak_rss_mib", "phase_cudafe_s", "phase_cicc_s",
        "phase_ptxas_s", "phase_gcc_s", "phase_other_s", "registers", "spill_stores", "spill_loads", "stack_bytes", "cmem0_bytes", "stderr_lines",
        "object_bytes", "object_sha256", "kernels", "registers_all"]


def elapsed(s):
    parts = [float(x) for x in s.split(":")]
    v = 0.0
    for p in parts:
        v = v * 60 + p
    return v


with open(path, "w", newline="") as f:
    f.write(f"# PART E item 1: compile of the units of fkl-self/kernel-tus, E3's nvcc command without -lineinfo plus -c, --threads 1, taskset -c {a.core}, GNU time -v\n")
    f.write(f"# worktree: {a.worktree} {subprocess.run(['git', '-C', a.worktree, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}\n")
    f.write(f"# fkl include: {include} {subprocess.run(['git', '-C', os.path.join(a.worktree, 'external', 'fkl'), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}\n")
    f.write(f"# nvcc: {nvcc} ({subprocess.run([nvcc, '--version'], capture_output=True, text=True).stdout.strip().splitlines()[-2].strip()})\n")
    f.write(f"# rounds {a.rounds}, reversed rounds {sorted(rev)}, timeout {a.timeout} s; TUs in order: {a.tus}\n")
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader(); f.flush()
    for rnd in range(1, a.rounds + 1):
        order = list(reversed(tus)) if rnd in rev else tus
        for pos, tu in enumerate(order, 1):
            stem = f"{tu}.r{rnd}"
            src = os.path.join(a.worktree, "fkl-self", "kernel-tus", tu + ".cu")
            obj, timefile = os.path.join(a.work, stem + ".o"), os.path.join(a.work, stem + ".time.csv")
            tvfile = os.path.join(CD, stem + ".time-v.txt")
            for x in (obj, timefile, tvfile):
                if os.path.exists(x):
                    sys.exit(f"{x} exists")
            cmd = [nvcc, "-std=c++17", "-O3", "-DNDEBUG", "--generate-code=arch=compute_89,code=[compute_89,sm_89]", "--threads", "1",
                   "-ftemplate-depth=1000", "--resource-usage", "--time", timefile, "-I", include, "-c", src, "-o", obj]
            full = ["taskset", "-c", str(a.core), "/usr/bin/time", "-v", "-o", tvfile] + cmd
            start = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
            t0 = time.perf_counter()
            p = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True, cwd=a.worktree)
            try:
                out, err = p.communicate(timeout=a.timeout)
                status = "ok" if p.returncode == 0 else f"failed (exit {p.returncode})"
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9); out, err = p.communicate(); status = f"timeout ({a.timeout} s)"
            wall = time.perf_counter() - t0
            open(os.path.join(CD, stem + ".stderr.txt"), "w").write(err)
            if out:
                open(os.path.join(CD, stem + ".stdout.txt"), "w").write(out)
            row = dict.fromkeys(cols, "")
            row.update(label=a.label, round=rnd, position=pos, tu=tu, status=status, start=start, wall_s=f"{wall:.3f}", stderr_lines=len(err.splitlines()))
            tv = {}
            for line in (open(tvfile).read().splitlines() if os.path.exists(tvfile) else []):
                k, _, v = line.strip().rpartition(": ")
                if k in TV:
                    tv[TV[k]] = v.strip()
            if "time_elapsed_s" in tv:
                tv["time_elapsed_s"] = f"{elapsed(tv['time_elapsed_s']):.2f}"
            if "cpu_percent" in tv:
                tv["cpu_percent"] = tv["cpu_percent"].rstrip("%")
            row.update(tv)
            if tv.get("peak_rss_kib", "").isdigit():
                row["peak_rss_mib"] = f"{int(tv['peak_rss_kib']) / 1024:.1f}"
            if status == "ok" and tv.get("time_exit_status") != "0":
                status = row["status"] = f"failed (GNU time exit status {tv.get('time_exit_status')})"
            if os.path.exists(timefile):
                shutil.copyfile(timefile, os.path.join(CD, stem + ".nvcc-time.csv"))
            if status == "ok":
                ph = e3_sweep.phase_times(timefile)
                row.update(phase_cudafe_s=f"{ph.get('cudafe++', 0):.3f}", phase_cicc_s=f"{ph.get('cicc', 0):.3f}", phase_ptxas_s=f"{ph.get('ptxas', 0):.3f}",
                           phase_gcc_s=f"{sum(v for k, v in ph.items() if k == 'gcc'):.3f}",
                           phase_other_s=f"{sum(v for k, v in ph.items() if k not in ('cudafe++', 'cicc', 'ptxas', 'gcc')):.3f}")
                row.update(e3_sweep.ptxas_resources(err))
                regs = re.findall(r"ptxas info\s+: Used (\d+) registers", err)
                row.update(kernels=len(regs), registers_all=" ".join(regs))
                row["object_bytes"] = os.path.getsize(obj)
                row["object_sha256"] = hashlib.sha256(open(obj, "rb").read()).hexdigest()
            else:
                row["why"] = e3_sweep.first_error(err)
            w.writerow(row); f.flush()
            print(f"{a.label} round {rnd} #{pos:2d} {tu:42s} {status:10s} wall {wall:7.2f} s, peak RSS {row['peak_rss_mib']:>7s} MiB, "
                  f"cicc {row['phase_cicc_s']} s, ptxas {row['phase_ptxas_s']} s, kernels {row.get('kernels', '')}, regs {row.get('registers_all', '')}", flush=True)
            if status != "ok":
                sys.exit(1)
