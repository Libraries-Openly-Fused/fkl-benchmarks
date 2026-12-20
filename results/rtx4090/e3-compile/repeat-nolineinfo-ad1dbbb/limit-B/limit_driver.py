#!/usr/bin/env python3
"""limit_driver.py <stderr file> <arguments of the sweep...>

Runs main() of scripts/e3_sweep_nolineinfo.py (the window's copy, unchanged) with the given arguments, and appends the complete stderr text of every
nvcc compile to <stderr file>. The sweep itself keeps only the first error line of a failed compile, cut at 300 characters (first_error), and parses
the ptxas resource lines of an ok compile (ptxas_resources). Both functions are wrapped to write their input first and then do exactly what they did.
The nvcc command, the timing, the cubin pick and the CSV are the sweep's own.
"""
import os
import sys

W = "/home/oscar/tfkl-bench/scratch/e3-nolineinfo/fkl-bench-f737e52"
sys.path.insert(0, os.path.join(W, "scripts"))
import e3_sweep_nolineinfo as sweep  # noqa: E402

errfile = sys.argv[1]


def keep(fn, what):
    def wrapped(err):
        with open(errfile, "a") as f:
            f.write(f"===== complete nvcc stderr of the {what}: {len(err)} characters, {len(err.splitlines())} lines =====\n{err}\n===== end =====\n")
        return fn(err)
    return wrapped


sweep.ptxas_resources = keep(sweep.ptxas_resources, "ok compile (input of ptxas_resources)")
sweep.first_error = keep(sweep.first_error, "compile whose status is not ok (input of first_error)")
sys.argv = [os.path.join(W, "scripts", "e3_sweep_nolineinfo.py")] + sys.argv[2:]
sweep.main()
