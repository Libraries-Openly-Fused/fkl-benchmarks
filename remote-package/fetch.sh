#!/bin/bash
# The attention part of a day on a GPU with tensor memory (B300, sm_103a): fetches and prepares everything at fixed versions, in one folder, side by side.
#   bash fetch.sh <work folder> [expected download speed in MB/s, default 8]
# No root, no password, no credentials: everything is public. Nothing is written outside the work folder. A second start goes on where the first one stopped.
# Every download is checked: the toolkit and uv by SHA-256, every Python package by the hashes of its lock file, every repository by its commit.
# As soon as an item is there it is installed, while the others still download. The last lines say what is ready. Options (environment):
#   CUDA_READY=<folder>   use a CUDA 13.4 toolkit that is already on the machine: no download of it
#   ONLY="uv env"         only these items (toolkit uv env cudnn929 rows b4 cutlass frontend)
set -u
W=${1:?usage: bash fetch.sh <work folder> [MB/s]}; RATE=${2:-8}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W"/{downloads,logs,tmp,state} && W=$(cd "$W" && pwd) || { echo "cannot write to $W"; exit 1; }
ARCH=$(uname -m); case $ARCH in x86_64|aarch64) ;; *) echo "this package knows x86_64 and aarch64, not $ARCH"; exit 1;; esac
export TMPDIR=$W/tmp GIT_TERMINAL_PROMPT=0 UV_CACHE_DIR=$W/uv-cache UV_PYTHON_INSTALL_DIR=$W/python UV_NO_CONFIG=1 PYTHONNOUSERSITE=1
for t in curl git tar sha256sum awk; do command -v $t > /dev/null || { echo "missing on this machine: $t"; exit 1; }; done
# ---- what is fetched: fixed versions
if [ $ARCH = x86_64 ]; then
  TK=cuda_13.4.3_linux.run; TK_SHA=4592f8040b845166ff209a49024dd79bdd3fa157ddb76ae8f59f4f2dd2a274f0; TK_MB=4191; UV_SHA=e12c4cda2fe8c305510a78380a88f2c32a27e90cdcd123cefd2873388f0ebb5f; ENV_MB=3353; DNN_MB=557
else
  TK=cuda_13.4.3_linux_sbsa.run; TK_SHA=310bc2b79ef298f46e40e08cdd86d11565bd02a8c24aad417223bda6c67e7bcf; TK_MB=4165; UV_SHA=1873a77350f6621279ae1a0d2227f2bd8b67131598f14a7eb0ba2215d3da2c98; ENV_MB=3482; DNN_MB=639
fi
UV_V=0.11.23; PY_V=3.12.13
BENCH=https://github.com/Libraries-Openly-Fused/fkl-benchmarks.git
ROWS=41f556e362933f5daf64408caed8927e9067cc51   # the programs of the libraries and of FKL's FP8 attention
B4=8eac05d2872d1d7179172f7e318fa7b8bc01d231   # FKL's attention on tensor memory (FKL 0e17c76), in a clone of its own
B4_OLD=e12968a36dfa722d9ab9b4fef040cb9179a5486c   # its fallback (FKL d93064a), see b4-day-tuning.md
CUTLASS=0383f97e16189dd5872503395e2f9be7dcf26c3f    # v4.9.0
FRONTEND=9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef   # cudnn-frontend v1.35.1
# item | what | MB
ITEMS="toolkit|CUDA toolkit 13.4.3|$TK_MB
uv|uv $UV_V and Python $PY_V|55
env|Python packages (PyTorch 2.14.1, flash-attention 4, cuDNN 9.24 with its Python frontend) and CMake|$ENV_MB
cudnn929|cuDNN 9.29 and its NVRTC, for the C++ program|$DNN_MB
rows|fkl-benchmarks with FKL|97
b4|fkl-benchmarks with FKL, tensor-memory version|95
b4old|the same, fallback version|95
cutlass|CUTLASS 4.9.0|48
frontend|cudnn-frontend 1.35.1|47"
want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }
say() { echo "$(date +%H:%M:%S) $*"; }
echo "Everything goes to $W ($(df -PBG "$W" | awk 'NR == 2 { print $(NF - 2) }') free; about 35G are needed). Expected times at $RATE MB/s:"
printf '%s\n' "$ITEMS" | awk -F'|' -v r=$RATE -v only=" ${ONLY:-} " -v ready="${CUDA_READY:-}" '
  only != "  " && index(only, " " $1 " ") == 0 { next } { mb = ($1 == "toolkit" && ready != "") ? 0 : $3; t += mb; printf "  %-9s %5d MB  %5.1f min alone   %s\n", $1, mb, mb / r / 60, $2 }
  END { printf "  %-9s %5d MB  %5.1f min for all, side by side\n", "total", t, t / r / 60 }'
# ---- helpers: a download that can go on later, and a repository at exactly one commit
get() {   # get <url> <file> <sha256>
  [ -f "$2" ] && echo "$3  $2" | sha256sum -c --quiet > /dev/null 2>&1 && return 0
  curl -sSL --fail --retry 5 --retry-delay 5 --connect-timeout 30 -C - -o "$2" "$1" || { rm -f "$2"; curl -sSL --fail --retry 5 --connect-timeout 30 -o "$2" "$1" || return 1; }
  echo "$3  $2" | sha256sum -c --quiet || { echo "WRONG HASH: $2"; rm -f "$2"; return 1; }
}
repo() {   # repo <url> <commit> <folder> [submodule ...]
  local u=$1 c=$2 d=$3; shift 3
  if [ ! -d "$d/.git" ]; then git init -q "$d" && git -C "$d" remote add origin "$u" || return 1; fi
  [ "$(git -C "$d" rev-parse -q --verify HEAD 2>/dev/null)" = "$c" ] || { git -C "$d" fetch -q --depth 1 origin "$c" && git -C "$d" checkout -q --detach "$c" || return 1; }
  [ $# = 0 ] || git -C "$d" submodule update -q --init --depth 1 "$@" || return 1
  [ "$(git -C "$d" rev-parse HEAD)" = "$c" ] && [ -z "$(git -C "$d" status --porcelain)" ] || { echo "WRONG COMMIT or changed files in $d"; return 1; }
  git -C "$d" rev-parse HEAD; git -C "$d" submodule status "$@"
}
wait_uv() { until [ -e "$W/state/uv.ok" ] || [ -e "$W/state/uv.failed" ]; do sleep 1; done; [ -e "$W/state/uv.ok" ]; }
do_toolkit() {
  if [ -n "${CUDA_READY:-}" ]; then ln -sfn "$CUDA_READY" "$W/cuda-13.4.3"
  elif [ ! -x "$W/cuda-13.4.3/bin/nvcc" ]; then
    get https://developer.download.nvidia.com/compute/cuda/13.4.3/local_installers/$TK "$W/downloads/$TK" $TK_SHA || return 1
    sh "$W/downloads/$TK" --silent --toolkit --toolkitpath="$W/cuda-13.4.3" --no-man-page --tmpdir="$W/tmp" || return 1
  fi
  "$W/cuda-13.4.3/bin/nvcc" --version | grep -q 'V13\.4\.92' && [ -x "$W/cuda-13.4.3/bin/ncu" ] && [ -x "$W/cuda-13.4.3/bin/nsys" ] || { echo "not the CUDA 13.4 toolkit (nvcc 13.4.92 with ncu and nsys)"; return 1; }
}
do_uv() {
  get https://github.com/astral-sh/uv/releases/download/$UV_V/uv-$ARCH-unknown-linux-gnu.tar.gz "$W/downloads/uv-$ARCH.tar.gz" $UV_SHA || return 1
  mkdir -p "$W/uv" && tar -xzf "$W/downloads/uv-$ARCH.tar.gz" -C "$W/uv" --strip-components 1 && "$W/uv/uv" python install $PY_V
}
do_env() {
  wait_uv || return 1
  [ -x "$W/venv/bin/python" ] || "$W/uv/uv" venv -q --python $PY_V "$W/venv" || return 1
  "$W/uv/uv" pip sync --python "$W/venv/bin/python" --require-hashes --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match "$HERE/env-$ARCH.lock" || return 1
  CUDA_VISIBLE_DEVICES= "$W/venv/bin/python" -c 'import cudnn, torch, importlib.metadata as m; from flash_attn.cute import flash_attn_func; print("torch", torch.__version__, "cudnn", cudnn.__version__, "flash-attn-4", m.version("flash-attn-4"))'
}
do_cudnn929() {
  wait_uv || return 1
  "$W/uv/uv" pip install -q --python "$("$W/uv/uv" python find $PY_V)" --target "$W/cudnn929" --no-deps --require-hashes -r "$HERE/cudnn929-$ARCH.lock" || return 1
  [ -e "$W/cudnn929/nvidia/cudnn/lib/libcudnn.so.9" ] && [ -e "$W/cudnn929/nvidia/cu13/lib/libnvrtc.so.13" ]
}
do_rows() { repo $BENCH $ROWS "$W/fkl-benchmarks" external/fkl external/cvGPUSpeedup external/FastNPP; }
do_b4() { repo $BENCH $B4 "$W/fkl-benchmarks-b4" external/fkl; }
do_b4old() { repo $BENCH $B4_OLD "$W/fkl-benchmarks-b4-fallback" external/fkl; }
do_cutlass() { repo https://github.com/NVIDIA/cutlass.git $CUTLASS "$W/cutlass-v4.9.0"; }
do_frontend() { repo https://github.com/NVIDIA/cudnn-frontend.git $FRONTEND "$W/cudnn-frontend-v1.35.1"; }
# ---- all items side by side
T0=$(date +%s); NAMES=$(printf '%s\n' "$ITEMS" | cut -d'|' -f1); PIDS=()
trap 'echo; say "stopped; start the script again to go on"; kill "${PIDS[@]}" 2> /dev/null; exit 1' INT TERM
for i in $NAMES; do
  want $i || continue
  rm -f "$W/state/$i.failed"; [ $i = uv ] && rm -f "$W/state/uv.ok"
  ( t=$(date +%s); if do_$i > "$W/logs/$i.log" 2>&1; then echo "$(( $(date +%s) - t ))" > "$W/state/$i.ok"; say "ready: $i after $(( $(date +%s) - t )) s"
    else rm -f "$W/state/$i.ok"; : > "$W/state/$i.failed"; say "FAILED: $i (see $W/logs/$i.log): $(tail -1 "$W/logs/$i.log" | cut -c1-160)"; fi ) & PIDS+=($!)
done
wait
bad=0; for i in $NAMES; do want $i && [ ! -e "$W/state/$i.ok" ] && bad=$((bad + 1)); done
{ echo "fetched on $(date +%F) for $ARCH"; echo "toolkit $("$W/cuda-13.4.3/bin/nvcc" --version 2> /dev/null | grep -oE 'V[0-9.]+')"; echo "uv $UV_V, Python $PY_V"
  for d in fkl-benchmarks fkl-benchmarks/external/fkl fkl-benchmarks-b4 fkl-benchmarks-b4/external/fkl fkl-benchmarks-b4-fallback fkl-benchmarks-b4-fallback/external/fkl cutlass-v4.9.0 cudnn-frontend-v1.35.1; do echo "$d $(git -C "$W/$d" rev-parse HEAD 2> /dev/null)"; done
  sha256sum "$HERE"/*.lock | sed "s#$HERE/##"; } > "$W/versions.txt"
if [ $bad = 0 ]; then say "ALL READY after $(( ($(date +%s) - T0) / 60 )) min $(( ($(date +%s) - T0) % 60 )) s. Next: bash $HERE/run.sh $W"; else say "$bad item(s) not ready; start the script again to repeat only these"; exit 1; fi
