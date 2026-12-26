# MOCK helpers of the E16-COMPOSE official window stubs (NO GPU, NO CUDA): every stub (the three binaries, the Python interpreter, nsys, ncu) checks
# that it runs in the right folder with the right arguments and environment, and the program stubs write a CSV with the window's row, timed-row and
# probe counts. The test's name comes from the folder (mock/out/<test>/window/...), so the stubs also work under env -i.
# Flags in mock/out/<test>/flags/ (<run> = the run folder with "/" as "-": timed-e16-cudnn-run2, nsys-e16-baselines, ncu-cudnn-tensorir):
#   fail-run-<run> (exit 1), incomplete-<run>, nan-<run>, short-<run> (one data row less), untimed-<run> (one timed row without a time),
#   timedprofile-<run> (a profile row with a time), probe-<run> (a probe line not ok), nameless-own-<run> / nameless-other-<run> (this run writes its
#   own PID / PID 1 to the flag file nameless-pid and lasts 3 s more), ptxas-own-<run> (10 s of short ptxas children), slow-<run> (6 s; writes the
#   flag file running); for the tool stubs: nsys-noreport-<run>, foreign-agent-<run> (the nsys agent names PID 1), ncu-noreport-<run>,
#   ncu-error-<run>, ncu-nokernels-<run>.
import os, random, re, subprocess, sys, time
M = "/home/oscar/tfkl-bench/scratch/blackwell/official-4090/run5050fp8-d3eee6a9/mock"
HEADER = ("gpu,variant,d,seq,bh,causal,position,blocks,calls_per_block,t_start_ms,t_end_ms,time_ms_median,time_ms_min,time_ms_max,single_ms_median,"
          "tflops_median,max_abs_err,mean_abs_err,kernels,schedule,block_q,block_kv,num_warps,split_kv,kernel_facts,note,prep_us_per_call")
MAINSHA, FKLSHA = "d3eee6a920fcb640f2e147dc461cbb21cd103d7e", "413df91ae3d67e7adf07848c7888f46b28bacb28"
PY_PROBES = ["flash", "cudnn", "efficient", "math", "flash_attn", "triton", "dequant_compiled_flash"]
PROG = {"e16-attention": ("fkl", "e16_attention.csv", 152, 152, []), "e16-cudnn": ("cudnn", "e16_cudnn.csv", 120, 120, []), "e16-cutlass": ("cutlass", "e16_cutlass.csv", 60, 60, []),
        "e16-fp8": ("fp8", "e16_fp8.csv", 61, 60, []), "e16-fp8-cutlass": ("fp8cutlass", "e16_fp8_cutlass.csv", 21, 20, []), "e16-fp8-baselines": ("fp8py", "e16_fp8_baselines.csv", 87, 84, []),
        "e16-baselines": ("pyplain", "e16_baselines.csv", 59, 59, ["flash_attn4"]), "e16-flashinfer-prims": ("fi", "e16_flashinfer_prims.csv", 84, 80, []),
        "e16-plan-check": ("check", "e16_baselines_check.csv", 880, 270, ["flash_attn4"]), "e16-fp8-plan-check": ("check8", "e16_fp8_check.csv", 820, 210, [])}
NCUROWS = {"fkl": 8, "cudnn": 6, "cutlass": 3, "fp8": 4, "fp8cutlass": 2, "fp8py": 7, "pyplain": 3, "fi": 8}
FI_KEYS = {"CUDA_HOME", "FLASHINFER_WORKSPACE_BASE", "FLASHINFER_JIT_DEBUG", "MAX_JOBS", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE"}
COMPOSE = "epilogue_flashattn,fp8dequant_flash,fp8dequant_compiled_flash,fp8dequant_flashattn,fp8dequant_compiled_flashattn"
ENVI_KEYS = {"HOME", "PATH", "LANG", "TMPDIR", "CUDA_CACHE_PATH", "XDG_CACHE_HOME", "CUDA_VISIBLE_DEVICES", "E16_ROTATE", "E16_INPUT_DIR", "E16_PROFILE", "E16_TOKENS",
             "MOCK_UNDER"}

def where():
    """(test, run folder relative to window/, flag test) of the current folder"""
    cwd = os.getcwd()
    m = re.match(re.escape(M) + r"/out/([^/]+)/window/((?:timed/e16-[a-z0-9-]+/run[123])|(?:check/check8?-pass[123])|(?:nsys/e16-[a-z0-9-]+)|(?:ncu/e16-[a-z0-9-]+))$", cwd)
    assert m, f"MOCK: not a run folder: {cwd}"
    flags = f"{M}/out/{m.group(1)}/flags"; run = m.group(2).replace("/", "-")
    return m.group(1), m.group(2), lambda f: os.path.exists(os.path.join(flags, f"{f}-{run}")), flags

def go(prog, rotate, inputs, out=None, backends=None, profile=False, tokens=None, choices=None):
    assert (tokens or os.environ.get("E16_TOKENS")) in ("65536", "262144"), "MOCK: the tokens"
    test, rel, has, flags = where()
    parts = rel.split("/")
    if parts[0] == "check": parts = ["timed", "e16-fp8-plan-check" if "check8" in parts[1] else "e16-plan-check", "run" + parts[1][-1]]
    mode = parts[0]; dirn = parts[1]; python = prog in ("pyplain", "fp8py", "check", "check8"); script = python or prog == "fi"
    p, csvname, nrows, ntimed, probes = PROG[dirn]
    assert p == prog, f"MOCK: {prog} in {rel}"
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "x") == "", "MOCK: CUDA_VISIBLE_DEVICES must be empty"
    assert os.path.realpath(inputs) == M + ("/fp8-inputs" if prog in ("fp8py", "check8", "fi") else "/inputs"), "MOCK: the input folder"
    assert os.path.realpath(os.environ["TMPDIR"]).startswith(M + "/"), "MOCK: TMPDIR"
    assert int(rotate) == (int(parts[2][3:]) - 1 if mode == "timed" else 0), f"MOCK: rotate {rotate} in {rel}"
    assert os.environ.get("MOCK_UNDER", "timed") == mode, f"MOCK: under {os.environ.get('MOCK_UNDER')} in {rel}"
    assert (os.environ.get("E16_PROFILE") == "1") == (mode == "ncu" and not script) and os.environ.get("E16_PROFILE") in (None, "1"), "MOCK: E16_PROFILE"
    assert profile == (mode == "ncu" and script), "MOCK: --profile"
    if not script:
        one = tuple(os.environ.get(k) for k in ("E16_DIMS", "E16_SEQS", "E16_CAUSAL")); bytes_run = os.getcwd().endswith("/ncu/e16-attention-bytes"); assert one == (("128", "2048", "0") if bytes_run else ("64", "512", "0") if mode == "ncu" else (None,) * 3), f"MOCK: the configurations {one}"
    assert (os.environ.get("E16_FP8_INPUT_DIR") == M + "/fp8-inputs") == (prog in ("fp8", "fp8cutlass")), "MOCK: the FP8 inputs"
    keys = set(os.environ)
    if prog in ("cudnn", "cutlass", "fp8cutlass", "fi"):
        assert keys <= (ENVI_KEYS | {"E16_DIMS", "E16_SEQS", "E16_CAUSAL"} | ({"E16_FP8_INPUT_DIR"} if prog == "fp8cutlass" else set()) if prog != "fi" else ENVI_KEYS | FI_KEYS), f"MOCK: not env -i: {sorted(keys - ENVI_KEYS)}"
        c = f"{M}/out/{test}/window/caches/{rel}"
        assert (os.environ["TMPDIR"], os.environ["CUDA_CACHE_PATH"], os.environ["XDG_CACHE_HOME"]) == (c + "/tmp", c + "/cuda", c + "/xdg"), "MOCK: the caches"
        if prog == "fi":
            assert (os.environ["PATH"].split(":")[0], os.environ["FLASHINFER_WORKSPACE_BASE"], os.environ["FLASHINFER_JIT_DEBUG"], os.environ["HOME"]) == (M + "/fi-tools", f"{M}/rec/{test}/fi-workspace", "0", c + "/home"), "MOCK: the environment of FlashInfer"
        assert (prog == "fi" or os.environ["PATH"] == "/usr/bin:/bin") and os.environ["LANG"] == "C.UTF-8", "MOCK: env -i values"
        assert all(os.path.isdir(d) and not os.listdir(d) for d in (c + "/tmp", c + "/cuda", c + "/xdg")), "MOCK: the cache folders are new"
    else:
        assert "TEST" in keys and "MOCK" in keys, "MOCK: the window's own environment"
        assert "CUDA_LAUNCH_BLOCKING" not in keys and "LD_PRELOAD" not in keys, "MOCK: CUDA_LAUNCH_BLOCKING / LD_PRELOAD"
        assert os.environ["TMPDIR"] in (f"{M}/out/{test}/scratch/window-tmp", f"{M}/out/{test}/scratch/window-4090-tmp"), "MOCK: the shared TMPDIR"
    assert (os.environ.get("MOCK_TRITON_ENV") == "1") == python, "MOCK: triton_env.sh"
    if python:
        assert out == csvname and backends == {"pyplain": "cudnn_python,flash_attn4", "check": "flash_attn4,cudnn_python", "fp8py": "cudnn_fp8_python,flashattn4_fp8in,flashattn4_fp8in_compiled", "check8": "cudnn_fp8_python,flashattn4_fp8in"}[prog], f"MOCK: --out {out} --backends {backends}"
    if prog in ("pyplain", "fp8py"):   # the file of choices of this window, as e16_plan_choices.py writes it from the mock check: 5 and 14 configurations
        assert choices == f"{M}/out/{test}/window/plan-choices{'-fp8' if prog == 'fp8py' else ''}.tsv", f"MOCK: --plan-choices {choices}"
        rows = [l.split("\t")[0] for l in open(choices) if not l.startswith("#")]
        a4, cu = ("flashattn4_fp8in", "cudnn_fp8_python") if prog == "fp8py" else ("flash_attn4", "cudnn_python"); assert (rows.count(a4), rows.count(cu), len(rows)) == (5, 14, 19), f"MOCK: the choices {len(rows)}"
    open("env-keys.txt", "w").write(" ".join(sorted(keys)) + "\n")
    for kind, pid in (("own", os.getpid()), ("other", 1)):
        if has(f"nameless-{kind}"):
            open(os.path.join(flags, "nameless-pid"), "w").write(f"{pid}\n"); time.sleep(3)
    if has("ptxas-own"):
        t = time.time(); n = 0
        while time.time() - t < 10:
            subprocess.run([M + "/bin/ptxas", f"{random.uniform(0.005, 0.12):.3f}"]); n += 1
        open(os.path.join(flags, "ptxas-count"), "w").write(f"{n}\n")
    if has("slow"):
        open(os.path.join(flags, "running"), "w").write("1\n"); time.sleep(6)
    lines = [f"# MOCK {prog} ({rel})"] + (["# program: fkl-benchmarks " + ("0" * 40 if has("wrongfkl") else MAINSHA)] if prog == "fi" else [] if script else ["# repo: fkl-benchmarks " + MAINSHA, "# fkl: " + ("0" * 40 if has("wrongfkl") else FKLSHA)]) + [f"# probe {x}: " + ("not available" if has("probe") and i == 0 else "ok") for i, x in enumerate(probes)] + [HEADER]
    if mode == "ncu": nrows = NCUROWS[prog]
    if has("compiled"): open(f"{M}/rec/{test}/fi-workspace/sm120_prims_fmha_fp8_mock/k0.o", "a").write("built again\n")
    for i in range(nrows - (1 if has("short") else 0)):
        if mode == "ncu": t = "0.3" if has("timedprofile") and i == 0 else "0"
        else: t = "" if (i >= ntimed or (has("untimed") and i == 0)) else "0.25"
        err = "nan" if has("nan") and i == 0 else "0.001"
        lines.append(",".join(["MOCK GPU", f"v{i % 5}", "64", "512", "512", str(i % 2), str(i % 3 + 1), "15", "60", "1", "2", t, t, t, t, "1.0", err, "0.0001",
                               "1", "", "0", "0", "0", "", "", "", ""]))
    if prog in ("check", "check8"):   # 20 configurations: flash_attn4 with 35 other choices (5 of them accepted with D = 64, 4 with D = 128), cudnn_python with 7 other plans; another plan is faster in 5 and 14
        lines = lines[:lines.index(HEADER) + 1]; n = 0
        for d in (64, 128):
            for s in (512, 1024, 2048, 4096, 8192):
                for c in (0, 1):
                    for row, others in ((("flash_attn4", 35), ("cudnn_python", 7)) if prog == "check" else (("flashattn4_fp8in", 35), ("cudnn_fp8_python", 4))):
                        fast = (d == 64 and c == 1) if row.startswith("flash") else n < 14
                        accepted = others if row.startswith("cudnn") else (5 if d == 64 else 4)
                        for i in range(others + 1):
                            t = "" if i > accepted else "0.25" if i == 0 else "0.20" if (i == 2 and fast) else "0.30"
                            if has("uneven") and (d, s, c, row[:5]) == (64, 512, 0, "flash") and i in (3, 6): t = "" if i == 3 else "0.30"
                            lines.append(",".join(["MOCK GPU", row + (f"@{i}" if i else ""), str(d), str(s), "128", str(c), "1", "7", "60", "1", "2", t, t, t, t, "1.0", "0.001", "0.0001", "1",
                                                   f"text | plan p{i}[A=0; B={i}]", "0", "0", "0", "", "", "" if t else "refused", ""]))
                    n += 1
        if has("short"): lines.pop()
    if has("incomplete"): lines.append("# INCOMPLETE")
    open(csvname, "w").write("\n".join(lines) + "\n")
    if prog == "cudnn": open("e16_cudnn_libraries.txt", "w").write("MOCK: no libraries\n")
    print(f"MOCK {prog}: {rel}, rotate {rotate}, {len(lines)} lines")
    sys.exit(1 if has("fail-run") else 0)
