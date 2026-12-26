#!/bin/bash
# E16-COMPOSE official mock: the binary stubs bin/<set>/{e16_attention_cu,e16_cudnn_cu,e16_cutlass_cu}, each with the commits it carries
# (strings finds them), and the tool stubs bin/venv/python, bin/nsys, bin/ncu.
#   ok: all three carry d4e5f624 (and the submodules' commits), e16_attention_cu also FKL ad1dbbb
#   dirty: as ok, e16_cudnn_cu also d4e5f624-dirty
#   wrongmain: as ok, but e16_cutlass_cu carries fb7ed6a (the main before the merge) instead of d4e5f624
#   nofkl: as ok, but e16_attention_cu carries FKL 94fd215 instead of ad1dbbb
set -eu
M=/home/oscar/tfkl-bench/scratch/blackwell/official-4090/run5050fp8-d3eee6a9/mock
MAIN=d3eee6a920fcb640f2e147dc461cbb21cd103d7e; FKL=413df91ae3d67e7adf07848c7888f46b28bacb28; OLDFKL=94fd215ea83d1c598b0b0a05d1c68db3f27aa55a
OLDMAIN=57c6d2d122a5eda1431b215f0971092c1c577e9e; SUBS="6d26c65f5a5631cfcdc37c9ccde33d10d8d7c80c a1b5e245d7dd70fba23dcb51a0aea80495dbc61d"
stub() {   # stub <set> <program file> <program> <commit> ...
  local set=$1 file=$2 prog=$3; shift 3; mkdir -p $M/bin/$set; local f=$M/bin/$set/$file
  [ -e $f ] && { echo "$f exists"; exit 1; }
  { echo '#!/usr/bin/env python3'; echo "# MOCK of $file ($set): NO GPU, NO CUDA (stub_common.py). The commits it carries:"; echo 'COMMITS = """'; printf '%s\n' "$@"; echo '"""'
    echo 'import os, sys'; echo "sys.path.insert(0, \"$M\"); sys.dont_write_bytecode = True"; echo 'import stub_common'
    echo "stub_common.go(\"$prog\", os.environ[\"E16_ROTATE\"], os.environ[\"E16_INPUT_DIR\"])"; } > $f
  chmod +x $f
}
for set in ok dirty wrongmain nofkl; do
  f=$FKL; [ $set = nofkl ] && f=$OLDFKL
  c=$MAIN; [ $set = wrongmain ] && c=$OLDMAIN
  stub $set e16_attention_cu fkl $MAIN $f $SUBS
  if [ $set = dirty ]; then stub $set e16_cudnn_cu cudnn $MAIN $MAIN-dirty $FKL $SUBS; else stub $set e16_cudnn_cu cudnn $MAIN $FKL $SUBS; fi
  stub $set e16_cutlass_cu cutlass $c $FKL $SUBS
  stub $set e16_fp8_cu fp8 $MAIN $f $SUBS
done
cat > $M/bin/venv/python <<'EOF'
#!/usr/bin/env python3
# MOCK of venv-bw/bin/python running pytorch-attention/e16_baselines.py: NO GPU, no torch (stub_common.py). The window's invocations:
# --out F --rotate r [--backends B] --input-dir I [--profile]
import sys
sys.path.insert(0, "/home/oscar/tfkl-bench/scratch/blackwell/official-4090/run5050fp8-d3eee6a9/mock"); sys.dont_write_bytecode = True
import stub_common
a = sys.argv[1:]
assert a[0] == stub_common.M + "/pytorch-attention/e16_baselines.py", a
profile = a[-1] == "--profile"; a = a[:-1] if profile else a
one = ["--dims", "--seqs", "--causal"]
assert len(a) % 2 == 1 and a[1::2] == ["--out", "--rotate", "--backends", "--tokens", "--input-dir"] + (one if profile else []), a
o = dict(zip(a[1::2], a[2::2])); assert not profile or [o[k] for k in one] == ["64", "512", "0"], a
stub_common.go("py", o["--rotate"], o["--input-dir"], out=o["--out"], backends=o["--backends"], profile=profile, tokens=o["--tokens"])
EOF
cat > $M/bin/ncu <<'EOF'
#!/usr/bin/env python3
# MOCK of ncu: "<the window's options> --export <path> <command...>" runs the command as its child with MOCK_UNDER=ncu, prints ncu's lines, writes
# <path>.ncu-repz (not with ncu-noreport-<run>); ncu-error-<run> adds an ==ERROR== line, ncu-nokernels-<run> the "No kernels were profiled" warning
import os, subprocess, sys
sys.path.insert(0, "/home/oscar/tfkl-bench/scratch/blackwell/official-4090/run5050fp8-d3eee6a9/mock"); sys.dont_write_bytecode = True
import stub_common
a = sys.argv[1:]; test, rel, has, flags = stub_common.where(); base = rel.split("/")[1]
common = ["--section", "LaunchStats", "--section", "Occupancy", "--metrics", "sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum", "--cache-control", "all",
          "--clock-control", "base", "--target-processes", "all"]
if base == "e16-flashinfer": common = ["--section", "LaunchStats", "--section", "Occupancy", "--metrics", "sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum", "--cache-control", "all", "--clock-control", "base", "--target-processes", "application-only"]
own = ["--nvtx", "--nvtx-include", "regex:E16.*/"] if base in ("e16-baselines", "e16-cudnn", "e16-flashinfer") else ["--kernel-name-base", "demangled", "--kernel-name",
      "regex:launchDPP_Kernel|affineBf16|dequantKVe4m3x16|attention_kernel_batched_impl"]
if base == "e16-attention-bytes": common = ["--section", "LaunchStats", "--metrics", "dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread", "--cache-control", "all", "--clock-control", "base", "--target-processes", "all"]
want = common + own + ["--export", f"{os.getcwd()}/{base}"]
assert a[:len(want)] == want, a
print("==PROF== Connected to process 4242 (MOCK)", flush=True)
rc = subprocess.call(a[len(want):], env=dict(os.environ, MOCK_UNDER="ncu"))
if has("ncu-error"): print("==ERROR== MOCK error")
if has("ncu-nokernels"): print("==WARNING== No kernels were profiled.")
if not has("ncu-noreport"):
    open(want[-1] + ".ncu-repz", "w").write("MOCK ncu report\n"); print(f"==PROF== Report: {want[-1]}.ncu-repz")
sys.exit(rc)
EOF
chmod +x $M/bin/venv/python $M/bin/ncu
cat > $M/bin/venv-fi/python <<'EOF'
#!/usr/bin/env python3
# MOCK of venv-flashinfer/bin/python running e16_flashinfer.py: NO GPU
import sys
sys.path.insert(0, "/home/oscar/tfkl-bench/scratch/blackwell/official-4090/run5050fp8-d3eee6a9/mock"); sys.dont_write_bytecode = True
import stub_common
a = sys.argv[1:]; assert a[:3] == ["-W", "ignore", stub_common.M + "/fi-src/e16_flashinfer.py"], a; a = a[2:]
profile = a[-1] == "--profile"; a = a[:-1] if profile else a; one = ["--dims", "--seqs", "--causal"]
assert a[1::2] == ["--out", "--rows", "--rotate", "--tokens", "--input-dir"] + (one if profile else []), a
o = dict(zip(a[1::2], a[2::2])); assert (o["--out"], o["--rows"]) == ("e16_flashinfer.csv", "flashinfer,flashinfer_epilogue_fused,flashinfer_fp8kv,flashinfer_fp16") and (not profile or [o[k] for k in one] == ["64", "512", "0"]), a
stub_common.go("fi", o["--rotate"], o["--input-dir"], out=o["--out"], profile=profile, tokens=o["--tokens"])
EOF
chmod +x $M/bin/venv-fi/python
