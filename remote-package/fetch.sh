#!/bin/bash
# A day on a rented H200 (compute capability 9.0): fetches and prepares everything at fixed versions, in one folder, side by side.
#   bash fetch.sh <work folder> [expected download speed in MB/s, default 8]
# No root, no password, no credentials: everything is public. Nothing is written outside the work folder: also the home folder of all programs that it starts is <work folder>/home.
# A second start goes on where the first one stopped. Every download is checked: the CUDA archives and uv by SHA-256, every Python package by the hashes of its lock file, every
# repository by its commit. The CUDA toolkit comes as NVIDIA's archives (cuda-13.4.3-<CPU>.txt), which are only unpacked: no installer runs.
# As soon as an item is there it is installed, while the others still download. The last lines say what is ready. Options (environment):
#   CUDA_READY=<folder>   use a CUDA 13.4 toolkit that is already on the machine: no download of it. It is only read, through a link. Give it again at every start in this work folder
#   FLASHINFER=0          without the item flashinfer. Nothing else needs it: if it fails, the others are ready all the same, and run.sh leaves its rows out. The same holds for the item fa3, with FA3=0, and for hopper
#   HOPPER_COMMIT=<40 digits>   for the item hopper, in place of the commit in hopper.env. Every commit gets a folder of its own, so a second one does not touch the first
#   ONLY="uv env"         only these items (toolkit uv env flashinfer fa3 hopper cudnn929 rows cutlass frontend npp opencv pipelines clusters; the application pipelines need toolkit uv env npp opencv pipelines, the step clusters only toolkit uv rows clusters)
# What was there before is never changed: the script stops at a link in the work folder, and at a folder that it did not make itself (its own ones have the file made-by-fetch.sh).
set -u
W=${1:?usage: bash fetch.sh <work folder> [MB/s]}; RATE=${2:-8}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W" && W=$(cd "$W" && pwd) || { echo "cannot write to $W"; exit 1; }
[[ $W =~ [[:space:]] ]] && { echo "STOP: the path of the work folder has white space: '$W'. Use another path"; exit 1; }   # the scripts use it without quotes, also in rm -rf
for p in "$W"/* "$W"/downloads/*; do   # to write through a link would change files outside the work folder
  [ ! -L "$p" ] && continue
  if [ "$p" != "$W/cuda-13.4.3" ]; then echo "STOP: $p is a link to $(readlink "$p"). This script writes only into its own folders: remove the link, or use another work folder"; exit 1; fi
  [ -n "${CUDA_READY:-}" ] || { echo "STOP: $p is a link to $(readlink "$p"), a toolkit that this script did not make. Start again with CUDA_READY=$(readlink "$p"), or use another work folder"; exit 1; }
done
mkdir -p "$W"/{downloads,logs,tmp,state,home} || { echo "cannot write to $W"; exit 1; }
exec 9> "$W/state/fetch.lock"; flock -n 9 || { echo "fetch.sh already runs on $W, or run.sh times the pipelines now"; exit 1; }
ARCH=$(uname -m); case $ARCH in x86_64|aarch64) ;; *) echo "this package knows x86_64 and aarch64, not $ARCH"; exit 1;; esac
unset XDG_CONFIG_HOME XDG_DATA_HOME XDG_CACHE_HOME XDG_STATE_HOME XDG_BIN_HOME
export HOME=$W/home TMPDIR=$W/tmp GIT_TERMINAL_PROMPT=0 UV_CACHE_DIR=$W/uv-cache UV_PYTHON_INSTALL_DIR=$W/python UV_PYTHON_INSTALL_BIN=0 UV_NO_CONFIG=1 PYTHONNOUSERSITE=1
for t in curl git tar xz sha256sum awk flock; do command -v $t > /dev/null || { echo "missing on this machine: $t"; exit 1; }; done
# ---- what is fetched: fixed versions
if [ $ARCH = x86_64 ]; then
  UV_SHA=e12c4cda2fe8c305510a78380a88f2c32a27e90cdcd123cefd2873388f0ebb5f; ENV_MB=3353; FI_MB=147; DNN_MB=557
  NPP=libnpp/linux-x86_64/libnpp-linux-x86_64-13.2.0.58-archive.tar.xz; NPP_SHA=6e219a5472d28d7e038e88c2a5d1ab18f936f3a13cc8dd4c62f08c0e6233780a; NPP_MB=338; OCV_MB=170   # from redistrib_13.4.3.json, as the toolkit
else
  UV_SHA=1873a77350f6621279ae1a0d2227f2bd8b67131598f14a7eb0ba2215d3da2c98; ENV_MB=3482; FI_MB=146; DNN_MB=639
  NPP=libnpp/linux-sbsa/libnpp-linux-sbsa-13.2.0.58-archive.tar.xz; NPP_SHA=64deb4d377a3a257bacfbb1aa0141461dcaade53c72ed21eb0b9b412ac7568d5; NPP_MB=296; OCV_MB=143
fi
UV_V=0.11.23; PY_V=3.12.13; TK_LIST=$HERE/cuda-13.4.3-$ARCH.txt; TK_MB=$(awk '!/^#/ { s += $3 } END { printf "%d", s / 1e6 }' "$TK_LIST")
BENCH=https://github.com/Libraries-Openly-Fused/fkl-benchmarks.git
ROWS=5a0cffabc202bb56e42d35b9bfefb29021429226   # the programs of the attention: FKL's (FKL 413df91) and those of the libraries, and the library that takes the GPU time from CUPTI
CUTLASS=0383f97e16189dd5872503395e2f9be7dcf26c3f    # v4.9.0
. "$HERE/hopper.env"; HOPPER=${HOPPER_COMMIT:-$HOPPER_DEFAULT}   # the programs of the new rows, for the step hopper
[[ $HOPPER =~ ^([0-9a-f]{40})?$ ]] || { echo "HOPPER_COMMIT is a complete commit, 40 digits from 0 to f, not '$HOPPER'"; exit 1; }
FRONTEND=9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef   # cudnn-frontend v1.35.1
FLASH3=928cdea0aaa96ea99a366109cc64d4207a69b84d     # FlashAttention-3: the folder hopper of the official repository, tag fa4-v4.0.0.beta45
OPENCV=0654a42e19215ef25b1d367d822f3c630447e7c7     # 4.14.0
CONTRIB=a8e9acd62cabd30419dba83007f2ac0d07de5e2c    # 4.14.0
IPP=8338862a733cb3980d8b51d8e14917fe0e695f71/ippicv/ippicv_2026.0.0_lnx_intel64_20260630_general.tgz   # what OpenCV 4.14.0 downloads by itself on x86-64: here with a SHA-256
PIPES=d118b425516ada590b3628b13f7c583d6b783c48   # the application pipelines (FKL 413df91)
LIBRARY=https://github.com/Libraries-Openly-Fused/FusedKernelLibrary.git; . "$HERE/clusters-library.env"   # the step clusters: the library itself, at the two commits of that file
# item | what | MB
ITEMS="toolkit|CUDA toolkit 13.4.3 (NVIDIA's archives: compiler, runtime, profilers)|$TK_MB
uv|uv $UV_V and Python $PY_V|55
env|Python packages (PyTorch 2.14.1, flash-attention 4, cuDNN 9.24 with its Python frontend) and CMake|$ENV_MB
flashinfer|FlashInfer 0.7.8, an environment of its own (after env: the large packages are the same)|$FI_MB
fa3|FlashAttention-3, the sources, with the CUTLASS that they name, ninja and wheel|80
hopper|fkl-benchmarks with FKL, the programs of the new rows|102
cudnn929|cuDNN 9.29 and its NVRTC, for the C++ program|$DNN_MB
rows|fkl-benchmarks with FKL|102
cutlass|CUTLASS 4.9.0|48
frontend|cudnn-frontend 1.35.1|47
npp|NPP 13.2.0.58, NVIDIA's archive, into the toolkit|$NPP_MB
opencv|OpenCV 4.14.0 and opencv_contrib, the sources|$OCV_MB
pipelines|fkl-benchmarks with FKL, cvGPUSpeedup and FastNPP, for the application pipelines|102
clusters|FKL at two commits, for the thread block clusters|5"
[ "${FLASHINFER:-1}" != 0 ] || ITEMS=$(printf '%s\n' "$ITEMS" | grep -v '^flashinfer|'); [ "${FA3:-1}" != 0 ] || ITEMS=$(printf '%s\n' "$ITEMS" | grep -v '^fa3|'); [ -n "$HOPPER" ] || ITEMS=$(printf '%s\n' "$ITEMS" | grep -v '^hopper|')
want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }
say() { echo "$(date +%H:%M:%S) $*"; }
echo "Everything goes to $W ($(df -PBG "$W" | awk 'NR == 2 { print $(NF - 2) }') free; about 35G are needed). Expected times at $RATE MB/s:"
printf '%s\n' "$ITEMS" | awk -F'|' -v r=$RATE -v only=" ${ONLY:-} " -v ready="${CUDA_READY:-}" '
  only != "  " && index(only, " " $1 " ") == 0 { next } { mb = ($1 == "toolkit" && ready != "") ? 0 : $3; t += mb; printf "  %-10s %5d MB  %5.1f min alone   %s\n", $1, mb, mb / r / 60, $2 }
  END { printf "  %-10s %5d MB  %5.1f min for all, side by side\n", "total", t, t / r / 60 }'
# ---- helpers: a download that can go on later, and a repository at exactly one commit
get() {   # get <url> <file> <sha256>
  [ -f "$2" ] && echo "$3  $2" | sha256sum -c --quiet > /dev/null 2>&1 && return 0
  curl -sSL --fail --retry 5 --retry-delay 5 --connect-timeout 30 -C - -o "$2" "$1" || { rm -f "$2"; curl -sSL --fail --retry 5 --connect-timeout 30 -o "$2" "$1" || return 1; }
  echo "$3  $2" | sha256sum -c --quiet || { echo "WRONG HASH: $2"; rm -f "$2"; return 1; }
}
MARK=made-by-fetch.sh
maker() {   # maker <folder> [file with the marker]: us, nobody (it is not there) or other
  if [ -L "$1" ]; then echo other; elif [ ! -e "$1" ]; then echo nobody; elif [ -f "${2:-$1/$MARK}" ] && [ ! -L "${2:-$1/$MARK}" ]; then echo us; else echo other; fi
}
foreign() { echo "$1 is there, but this script did not make it: move it away, or use another work folder"; return 1; }
part() {   # a new, empty folder next to the final one; what an interrupted start left there goes away
  case $(maker "$1.part") in us) rm -rf "$1.part";; other) foreign "$1.part"; return 1;; esac; mkdir "$1.part" && : > "$1.part/$MARK"
}
finish() { echo "$2" > "$1.part/$MARK" && [ ! -e "$1" ] && [ ! -L "$1" ] && mv -T "$1.part" "$1"; }   # finish <folder> <its contents>: only a complete folder gets the final name
same() { [ "$(cat "$1/$MARK")" = "$2" ] || { echo "$1 is from another version of this package: use another work folder"; return 1; }; }
repo() {   # repo <url> <commit> <folder> [submodule ...]
  local u=$1 c=$2 d=$3; shift 3
  case $(maker "$d" "$d/.git/$MARK") in
    us) ;; other) foreign "$d"; return 1;; nobody) git init -q "$d" && git -C "$d" remote add origin "$u" && : > "$d/.git/$MARK" || return 1;; esac
  [ "$(git -C "$d" rev-parse -q --verify HEAD 2>/dev/null)" = "$c" ] || { git -C "$d" fetch -q --depth 1 origin "$c" && git -C "$d" checkout -q --detach "$c" || return 1; }
  [ $# = 0 ] || git -C "$d" submodule update -q --init --depth 1 "$@" || return 1
  [ "$(git -C "$d" rev-parse HEAD)" = "$c" ] && [ -z "$(git -C "$d" status --porcelain)" ] || { echo "WRONG COMMIT or changed files in $d"; return 1; }
  git -C "$d" rev-parse HEAD; git -C "$d" submodule status "$@"
}
wait_uv() { until [ -e "$W/state/uv.ok" ] || [ -e "$W/state/uv.failed" ]; do sleep 1; done; [ -e "$W/state/uv.ok" ]; }
do_toolkit() {
  local C=$W/cuda-13.4.3 N p h b x d bad=0 pids=() id; id=$(sha256sum < "$TK_LIST" | cut -c1-64)
  if [ -n "${CUDA_READY:-}" ]; then
    [ ! -e "$C" ] || [ -L "$C" ] || { echo "CUDA_READY is given, but $C is a folder already: start without CUDA_READY, or use another work folder"; return 1; }
    d=$(cd "$CUDA_READY" && pwd) && [ -x "$d/bin/nvcc" ] || { echo "no toolkit in $CUDA_READY"; return 1; }
    ln -sfnT "$d" "$C" || return 1
  elif [ "$(maker "$C")" = us ]; then same "$C" "$id" || return 1
  elif [ "$(maker "$C")" = other ]; then foreign "$C"; return 1
  else
    mkdir -p "$W/downloads/toolkit" || return 1
    while read -r p h b; do case $p in ""|\#*) continue;; esac; get "https://developer.download.nvidia.com/compute/cuda/redist/$p" "$W/downloads/toolkit/${p##*/}" $h & pids+=($!); done < "$TK_LIST"
    for x in "${pids[@]}"; do wait $x || bad=1; done; [ $bad = 0 ] || return 1
    part "$C" && N=$C.part && mkdir "$N"/{nsight-compute,nsight-systems} || return 1
    while read -r p h b; do
      case $p in ""|\#*) continue;; nsight_compute/*) d=$N/nsight-compute;; nsight_systems/*) d=$N/nsight-systems;; *) d=$N;; esac
      tar -xJf "$W/downloads/toolkit/${p##*/}" -C "$d" --strip-components 1 || return 1
    done < "$TK_LIST"
    cp "$HERE/cuda-13.4.3-version.json" "$N/version.json" || return 1   # the installer writes this file; the CMake of FKL's tests reads two versions from it
    ln -s lib "$N/lib64" && ln -sfnT ../nsight-compute/ncu "$N/bin/ncu" && ln -sfnT ../nsight-systems/bin/nsys "$N/bin/nsys" && finish "$C" "$id" || return 1
  fi
  "$C/bin/nvcc" --version | grep -q 'V13\.4\.92' && "$C/bin/ncu" --version | grep -q 'Version 2026\.3\.1' && "$C/bin/nsys" --version | grep -q '2026\.3\.2' \
    || { echo "not the CUDA 13.4.3 toolkit: nvcc 13.4.92, ncu 2026.3.1, nsys 2026.3.2"; return 1; }
}
do_uv() {
  get https://github.com/astral-sh/uv/releases/download/$UV_V/uv-$ARCH-unknown-linux-gnu.tar.gz "$W/downloads/uv-$ARCH.tar.gz" $UV_SHA || return 1
  case $(maker "$W/uv") in
    us) same "$W/uv" $UV_SHA || return 1;; other) foreign "$W/uv"; return 1;;
    nobody) part "$W/uv" && tar -xzf "$W/downloads/uv-$ARCH.tar.gz" -C "$W/uv.part" --strip-components 1 && finish "$W/uv" $UV_SHA || return 1;; esac
  "$W/uv/uv" python install $PY_V
}
environment() {   # environment <folder> <lock file>: a Python environment with exactly the packages of the lock file
  case $(maker "$1") in
    us) ;; other) foreign "$1"; return 1;; nobody) "$W/uv/uv" venv -q --python $PY_V "$1" && : > "$1/$MARK" || return 1;; esac
  # packages go only into this environment: a python without its own pyvenv.cfg would install into the system's Python
  grep -q '^uv = ' "$1/pyvenv.cfg" && [ ! -L "$1/lib" ] && [ ! -L "$1/bin" ] && [ "$("$1/bin/python" -I -c 'import sys; print(sys.prefix)')" = "$1" ] \
    || { echo "$1 is not the environment that uv made here: move it away, or use another work folder"; return 1; }
  "$W/uv/uv" pip sync --python "$1/bin/python" --require-hashes --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match "$2"
}
do_env() {
  wait_uv && environment "$W/venv" "$HERE/env-$ARCH.lock" || return 1
  CUDA_VISIBLE_DEVICES= "$W/venv/bin/python" -c 'import cudnn, torch, importlib.metadata as m; from flash_attn.cute import flash_attn_func; print("torch", torch.__version__, "cudnn", cudnn.__version__, "flash-attn-4", m.version("flash-attn-4"))'
}
do_flashinfer() {   # 39 of its 56 packages are those of env: it waits for them, so that they are downloaded only once. It compiles its kernels itself: no package with ready kernels may be there
  wait_uv || return 1; while want env && [ ! -e "$W/state/env.ok" ] && [ ! -e "$W/state/env.failed" ]; do sleep 1; done
  environment "$W/venv-flashinfer" "$HERE/flashinfer-$ARCH.lock" && mkdir -p "$W/flashinfer" && [ -x "$W/venv-flashinfer/bin/ninja" ] || return 1
  CUDA_VISIBLE_DEVICES= FLASHINFER_WORKSPACE_BASE=$W/flashinfer "$W/venv-flashinfer/bin/python" -W ignore -c 'import flashinfer, torch, importlib.metadata as m, importlib.util as u
assert not [x for x in ("flashinfer_jit_cache", "flashinfer_cubin") if u.find_spec(x)], "a package with ready kernels is there"
print("torch", torch.__version__, "flashinfer", m.version("flashinfer-python"))'
}
do_fa3() {   # run.sh builds it, with its own setup.py. The other submodules are not needed
  repo https://github.com/Dao-AILab/flash-attention.git $FLASH3 "$W/flash-attention-3" csrc/cutlass && wait_uv || return 1
  local D=$W/fa3-tools id; id=$(sha256sum < "$HERE/fa3-tools.lock" | cut -c1-64)
  if [ "$(maker "$D")" = us ]; then same "$D" "$id" || return 1
  elif [ "$(maker "$D")" = other ]; then foreign "$D"; return 1
  else part "$D" && "$W/uv/uv" pip install -q --python "$("$W/uv/uv" python find $PY_V)" --target "$D.part" --no-deps --only-binary :all: --require-hashes -r "$HERE/fa3-tools.lock" && finish "$D" "$id" || return 1; fi
  "$D/bin/ninja" --version
}
do_cudnn929() {
  wait_uv || return 1
  local D=$W/cudnn929 id; id=$(sha256sum < "$HERE/cudnn929-$ARCH.lock" | cut -c1-64)
  if [ "$(maker "$D")" = us ]; then same "$D" "$id" || return 1
  elif [ "$(maker "$D")" = other ]; then foreign "$D"; return 1
  else part "$D" && "$W/uv/uv" pip install -q --python "$("$W/uv/uv" python find $PY_V)" --target "$D.part" --no-deps --require-hashes -r "$HERE/cudnn929-$ARCH.lock" && finish "$D" "$id" || return 1; fi
  [ -e "$W/cudnn929/nvidia/cudnn/lib/libcudnn.so.9" ] && [ -e "$W/cudnn929/nvidia/cu13/lib/libnvrtc.so.13" ]
}
do_rows() { repo $BENCH $ROWS "$W/fkl-benchmarks" external/fkl external/cvGPUSpeedup external/FastNPP; }
do_hopper() { repo $BENCH $HOPPER "$W/hopper-${HOPPER:0:12}" external/fkl external/cvGPUSpeedup external/FastNPP; }
do_cutlass() { repo https://github.com/NVIDIA/cutlass.git $CUTLASS "$W/cutlass-v4.9.0"; }
do_frontend() { repo https://github.com/NVIDIA/cudnn-frontend.git $FRONTEND "$W/cudnn-frontend-v1.35.1"; }
do_npp() {   # the toolkit comes without it. It goes only into a toolkit that this script made; npp-complete is written last, and pipebuild asks for it
  local C=$W/cuda-13.4.3
  while want toolkit && [ "$(maker "$C")" = nobody ] && [ ! -e "$W/state/toolkit.failed" ]; do sleep 1; done
  if [ -L "$C" ]; then [ -e "$C/include/npp.h" ] && [ -e "$C/lib64/libnppif.so" ] || { echo "the toolkit of CUDA_READY has no NPP"; return 1; }; return 0; fi
  case $(maker "$C") in nobody) echo "the toolkit is not there: fetch the item toolkit first, or name it too"; return 1;; other) foreign "$C"; return 1;; esac
  if [ -e "$C/npp-complete" ]; then [ "$(cat "$C/npp-complete")" = $NPP_SHA ] || { echo "the NPP in $C is from another version of this package: use another work folder"; return 1; }; return 0; fi
  get "https://developer.download.nvidia.com/compute/cuda/redist/$NPP" "$W/downloads/${NPP##*/}" $NPP_SHA && tar -xJf "$W/downloads/${NPP##*/}" -C "$C" --strip-components 1 --exclude='*_static*.a' --exclude='*/LICENSE' || return 1
  echo $NPP_SHA > "$C/npp-complete"
}
do_opencv() {
  repo https://github.com/opencv/opencv.git $OPENCV "$W/opencv" && repo https://github.com/opencv/opencv_contrib.git $CONTRIB "$W/opencv_contrib" || return 1
  mkdir -p "$W/downloads/opencv/ippicv" || return 1; [ $ARCH = x86_64 ] || return 0   # OpenCV's configure takes the file from this folder and downloads nothing
  get https://raw.githubusercontent.com/opencv/opencv_3rdparty/$IPP "$W/downloads/opencv/ippicv/a77e60db544e07a126ae98f5ffe83be1-${IPP##*/}" f67d5705558cce690716ede0223346f8a45deccad7495117d71f5469126790fa
}
do_pipelines() { repo $BENCH $PIPES "$W/fkl-benchmarks-pipelines" external/fkl external/cvGPUSpeedup external/FastNPP; }
do_clusters() {   # the version before is only read with git show: it needs no folder of its own
  local d=$W/fkl-clusters; repo $LIBRARY $CLUSTERS_FKL "$d" || return 1
  git -C "$d" cat-file -e $CLUSTERS_BEFORE^{commit} 2> /dev/null || git -C "$d" fetch -q --depth 1 origin $CLUSTERS_BEFORE || return 1
  git -C "$d" rev-parse $CLUSTERS_BEFORE^{commit}
}
# ---- all items side by side
T0=$(date +%s); NAMES=$(printf '%s\n' "$ITEMS" | cut -d'|' -f1); PIDS=()
trap 'for p in "${PIDS[@]}"; do kill -TERM -- -$p; done 2> /dev/null; echo; say "stopped; start the script again to go on"; exit 1' INT TERM HUP
set -m   # every item gets a process group of its own, so that a stop also ends its downloads
for i in $NAMES; do
  want $i || continue
  rm -f "$W/state/$i.failed"; [[ $i = uv || $i = env ]] && rm -f "$W/state/$i.ok"
  ( t=$(date +%s); if do_$i > "$W/logs/$i.log" 2>&1; then echo "$(( $(date +%s) - t ))" > "$W/state/$i.ok"; say "ready: $i after $(( $(date +%s) - t )) s"
    else rm -f "$W/state/$i.ok"; : > "$W/state/$i.failed"; say "FAILED: $i (see $W/logs/$i.log): $(tail -1 "$W/logs/$i.log" | cut -c1-160)"; fi ) & PIDS+=($!)
done
set +m; wait
bad=0; without=""
for i in $NAMES; do
  want $i && [ ! -e "$W/state/$i.ok" ] || continue
  if [ $i = flashinfer ] && [ -z "${ONLY:-}" ]; then without=", without FlashInfer: run.sh leaves its rows out (with FLASHINFER=0 before it the steps do not end NOT COMPLETE for that). To try it again: ONLY=\"uv flashinfer\""
  elif [ $i = fa3 ] && [ -z "${ONLY:-}" ]; then without="$without, without FlashAttention-3: its rows go out. To try it again: ONLY=\"uv fa3\""
  elif [ $i = hopper ] && [ -z "${ONLY:-}" ]; then without="$without, without the programs of the step hopper, which tries it again itself"; else bad=$((bad + 1)); fi
done
{ echo "fetched on $(date +%F) for $ARCH"; echo "toolkit $("$W/cuda-13.4.3/bin/nvcc" --version 2> /dev/null | grep -oE 'V[0-9.]+')"; echo "uv $UV_V, Python $PY_V"
  for d in fkl-benchmarks fkl-benchmarks/external/fkl cutlass-v4.9.0 cudnn-frontend-v1.35.1 flash-attention-3 flash-attention-3/csrc/cutlass ${HOPPER:+hopper-${HOPPER:0:12} hopper-${HOPPER:0:12}/external/fkl}; do echo "$d $(git -C "$W/$d" rev-parse HEAD 2> /dev/null)"; done
  sha256sum "$HERE"/*.lock "$TK_LIST" | sed "s#$HERE/##"; } > "$W/versions.txt"
for d in opencv opencv_contrib fkl-benchmarks-pipelines fkl-benchmarks-pipelines/external/{fkl,cvGPUSpeedup,FastNPP} fkl-clusters; do [ -e "$W/$d/.git" ] && echo "$d $(git -C "$W/$d" rev-parse HEAD)"; done >> "$W/versions.txt"
[ -e "$W/cuda-13.4.3/npp-complete" ] && echo "NPP ${NPP##*/}" >> "$W/versions.txt"
if [ $bad = 0 ]; then say "ALL READY after $(( ($(date +%s) - T0) / 60 )) min $(( ($(date +%s) - T0) % 60 )) s$without. Next: call 5 of \"The calls of the day\" in README.md"; else say "$bad item(s) not ready; start the script again to repeat only these"; exit 1; fi
