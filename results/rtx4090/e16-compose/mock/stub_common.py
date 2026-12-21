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
M = "/home/oscar/tfkl-bench/scratch/e16-compose/official/mock"
HEADER = ("gpu,variant,d,seq,bh,causal,position,blocks,calls_per_block,t_start_ms,t_end_ms,time_ms_median,time_ms_min,time_ms_max,single_ms_median,"
          "tflops_median,max_abs_err,mean_abs_err,kernels,schedule,block_q,block_kv,num_warps,split_kv,kernel_facts,note,prep_us_per_call")
PY_PROBES = ["flash", "cudnn", "efficient", "math", "flash_attn", "triton", "dequant_compiled_flash"]
PROG = {"e16-attention": ("fkl", "e16_attention.csv", 152, 152, []), "e16-cudnn": ("cudnn", "e16_cudnn.csv", 60, 60, []),
        "e16-cutlass": ("cutlass", "e16_cutlass.csv", 60, 60, []), "e16-baselines": ("py", "e16_baselines.csv", 180, 176, PY_PROBES),
        "e16-baselines-compose": ("compose", "e16_baselines_compose.csv", 100, 100, ["fp8dequant_compiled"])}
COMPOSE = "epilogue_flashattn,fp8dequant_flash,fp8dequant_compiled_flash,fp8dequant_flashattn,fp8dequant_compiled_flashattn"
ENVI_KEYS = {"HOME", "PATH", "LANG", "TMPDIR", "CUDA_CACHE_PATH", "XDG_CACHE_HOME", "CUDA_VISIBLE_DEVICES", "E16_ROTATE", "E16_INPUT_DIR", "E16_PROFILE",
             "MOCK_UNDER"}

def where():
    """(test, run folder relative to window/, flag test) of the current folder"""
    cwd = os.getcwd()
    m = re.match(re.escape(M) + r"/out/([^/]+)/window/((?:timed/e16-[a-z-]+/run[123])|(?:nsys/e16-[a-z-]+)|(?:ncu/cudnn-tensorir))$", cwd)
    assert m, f"MOCK: not a run folder: {cwd}"
    flags = f"{M}/out/{m.group(1)}/flags"; run = m.group(2).replace("/", "-")
    return m.group(1), m.group(2), lambda f: os.path.exists(os.path.join(flags, f"{f}-{run}")), flags

def go(prog, rotate, inputs, out=None, backends=None):
    test, rel, has, flags = where()
    parts = rel.split("/")
    mode = parts[0]; dirn = "e16-cudnn" if mode == "ncu" else parts[1]
    p, csvname, nrows, ntimed, probes = PROG[dirn]
    assert p == prog, f"MOCK: {prog} in {rel}"
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "x") == "", "MOCK: CUDA_VISIBLE_DEVICES must be empty"
    assert os.path.realpath(inputs) == M + "/inputs", "MOCK: the input folder"
    assert os.path.realpath(os.environ["TMPDIR"]).startswith(M + "/"), "MOCK: TMPDIR"
    assert int(rotate) == (int(parts[2][3:]) - 1 if mode == "timed" else 0), f"MOCK: rotate {rotate} in {rel}"
    assert os.environ.get("MOCK_UNDER", "timed") == mode, f"MOCK: under {os.environ.get('MOCK_UNDER')} in {rel}"
    assert (os.environ.get("E16_PROFILE") == "1") == (mode == "ncu") and os.environ.get("E16_PROFILE") in (None, "1"), "MOCK: E16_PROFILE"
    keys = set(os.environ)
    if prog in ("cudnn", "cutlass"):
        assert keys <= ENVI_KEYS, f"MOCK: not env -i: {sorted(keys - ENVI_KEYS)}"
        c = f"{M}/out/{test}/window/caches/{rel}"
        assert (os.environ["TMPDIR"], os.environ["CUDA_CACHE_PATH"], os.environ["XDG_CACHE_HOME"]) == (c + "/tmp", c + "/cuda", c + "/xdg"), "MOCK: the caches"
        assert os.environ["PATH"] == "/usr/bin:/bin" and os.environ["LANG"] == "C.UTF-8", "MOCK: env -i values"
        assert all(os.path.isdir(d) and not os.listdir(d) for d in (c + "/tmp", c + "/cuda", c + "/xdg")), "MOCK: the cache folders are new"
    else:
        assert "TEST" in keys and "MOCK" in keys, "MOCK: the window's own environment"
        assert "CUDA_LAUNCH_BLOCKING" not in keys and "LD_PRELOAD" not in keys, "MOCK: CUDA_LAUNCH_BLOCKING / LD_PRELOAD"
        assert os.environ["TMPDIR"] in (f"{M}/out/{test}/scratch/window-tmp", f"{M}/out/{test}/scratch/window2-tmp"), "MOCK: the shared TMPDIR"
    assert (os.environ.get("MOCK_TRITON_ENV") == "1") == (prog in ("py", "compose")), "MOCK: triton_env.sh"
    if prog in ("py", "compose"):
        assert out == csvname and backends == (COMPOSE if prog == "compose" else None), f"MOCK: --out {out} --backends {backends}"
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
    lines = [f"# MOCK {prog} ({rel})"] + [f"# probe {x}: " + ("not available" if has("probe") and i == 0 else "ok") for i, x in enumerate(probes)] + [HEADER]
    for i in range(nrows - (1 if has("short") else 0)):
        if mode == "ncu": t = "0.3" if has("timedprofile") and i == 0 else "0"
        else: t = "" if (i >= ntimed or (has("untimed") and i == 0)) else "0.25"
        err = "nan" if has("nan") and i == 0 else "0.001"
        lines.append(",".join(["MOCK GPU", f"v{i % 5}", "64", "512", "512", str(i % 2), str(i % 3 + 1), "15", "60", "1", "2", t, t, t, t, "1.0", err, "0.0001",
                               "1", "", "0", "0", "0", "", "", "", ""]))
    if has("incomplete"): lines.append("# INCOMPLETE")
    open(csvname, "w").write("\n".join(lines) + "\n")
    if prog == "cudnn": open("e16_cudnn_libraries.txt", "w").write("MOCK: no libraries\n")
    print(f"MOCK {prog}: {rel}, rotate {rotate}, {len(lines)} lines")
    sys.exit(1 if has("fail-run") else 0)
