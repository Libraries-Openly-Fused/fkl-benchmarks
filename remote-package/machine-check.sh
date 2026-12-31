#!/bin/sh
# Machine check, version 4. Run it in the folder where the work would be done, then copy the whole output:
#   sh machine-check.sh
# It only prints. It installs, changes and writes nothing, also no temporary file. It needs no root and no Python, asks for no password
# and takes less than one minute, also without internet.
# It prints no user, host or account name, no address, no path, no serial number and no value of a variable. Error texts are thrown away,
# because they can contain paths.
# Network: it asks public servers for an answer, and reads 16 MB from one of them to measure the speed. The data are thrown away.
# It does not try sudo: a refused try can send a message to the administrator of the machine.
exec 2> /dev/null
LC_ALL=C; PYTHONDONTWRITEBYTECODE=1; export LC_ALL PYTHONDONTWRITEBYTECODE; unset CDPATH
PATH=$PATH:/usr/sbin:/sbin
GPU_WANTED=9.0; DRIVER_WANTED=580; GLIBC_WANTED=2.28; DISK_WANTED=35; MEMORY_WANTED=32; DOWNLOAD_GB=7
MISSING=""; WARN=""; NL='
'
say() { printf '%-27s %s\n' "$1:" "$2"; }
part() { printf '\n== %s\n' "$1"; }
missing() { MISSING="$MISSING- $1$NL"; }
warn() { WARN="$WARN- $1$NL"; }
have() { command -v "$1" > /dev/null; }
limit() { if have timeout; then timeout "$@"; else shift; "$@"; fi; }          # limit <seconds> <command...>
number() { sed -n 's/^[^0-9]*\([0-9][0-9.]*\).*/\1/p' | head -n 1; }           # the first version number of the input
found() { r=""; for c in "$@"; do have "$c" && r="$r $c"; done; r=${r# }; echo "${r:-missing}"; }
at_least() {                                                                   # at_least <version> <smallest version>
  awk -v a="$1" -v b="$2" 'BEGIN { n = split(a, x, "."); m = split(b, y, "."); if (m > n) n = m
    for (i = 1; i <= n; i++) { if (x[i] + 0 > y[i] + 0) exit 0; if (x[i] + 0 < y[i] + 0) exit 1 } exit 0 }'
}
START=$(date +%s)
echo "=== machine check, version 4, $(date -u +%Y-%m-%dT%H:%MZ)"

part "Computer"
ARCH=$(uname -m); say "CPU architecture" "$ARCH"
CPU=$(sed -n 's/^model name[^:]*: *//p' /proc/cpuinfo | head -n 1); [ -n "$CPU" ] || CPU=$(lscpu | sed -n 's/^ *Model name: *//p' | head -n 1)
say "CPU" "${CPU:-unknown}"
say "cores usable / present" "$(nproc) / $(grep -c '^processor' /proc/cpuinfo)"
QUOTA=$(awk '$1 != "max" && $2 > 0 { printf "%.1f cores", $1 / $2 }' /sys/fs/cgroup/cpu.max); [ -n "$QUOTA" ] && say "CPU quota" "$QUOTA"
MEM=$(awk '/^MemTotal:/ { printf "%d", $2 / 1048576 + 0.5 }' /proc/meminfo)
say "memory" "${MEM:-0} GiB, $(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 + 0.5 }' /proc/meminfo) GiB available"
CAP=$(awk '$1 != "max" { printf "%d", $1 / 1073741824 }' /sys/fs/cgroup/memory.max)
[ -n "$CAP" ] && { say "memory limit" "$CAP GiB"; [ "$CAP" -lt "${MEM:-0}" ] && MEM=$CAP; }
say "load now" "$(cut -d' ' -f1-3 /proc/loadavg)"
[ "${MEM:-0}" -ge $((MEMORY_WANTED - 2)) ] || missing "memory: ${MEM:-0} GiB, wanted $MEMORY_WANTED GiB (with less, fewer builds at a time)"

part "System"
OS=$(sed -n 's/^PRETTY_NAME=//p' /etc/os-release | tr -d '"'); say "operating system" "${OS:-unknown}"
say "kernel" "$(uname -s) $(uname -r)"
GLIBC=$(getconf GNU_LIBC_VERSION | number); [ -n "$GLIBC" ] || GLIBC=$(ldd --version 2>&1 | grep -i -E 'glibc|gnu libc' | head -n 1 | sed 's/.* //')
say "glibc" "${GLIBC:-unknown}"
if ldd --version 2>&1 | grep -q -i musl; then missing "glibc (the C library of this system is musl)"; elif [ -z "$GLIBC" ]; then warn "the version of the C library is not known"
else at_least "$GLIBC" $GLIBC_WANTED || missing "glibc $GLIBC_WANTED or newer (found $GLIBC)"; fi
INSIDE=no
{ [ -e /.dockerenv ] || [ -e /run/.containerenv ] || grep -q -E 'docker|containerd|kubepods|lxc|libpod' /proc/1/cgroup || systemd-detect-virt -q -c; } && INSIDE=yes
[ -n "${KUBERNETES_SERVICE_HOST:-}" ] && INSIDE="yes, Kubernetes"; [ -n "${APPTAINER_CONTAINER:-}${SINGULARITY_CONTAINER:-}" ] && INSIDE="yes, Apptainer"
say "inside a container" "$INSIDE"
say "container tools" "$(found docker podman apptainer singularity)"
if [ "$(id -u)" = 0 ]; then say "administrator" "yes, this is root"; elif ! have sudo; then say "administrator" "no root, sudo missing"
elif id -Gn | tr ' ' '\n' | grep -q -x -E 'sudo|wheel|admin'; then say "administrator" "no root; sudo exists and this account is in its group (not tried)"
else say "administrator" "no root; sudo exists, this account is not in its group (not tried)"; fi
say "job scheduler" "$(found sbatch srun qsub bsub)"
JOB=$(env | sed -n 's/^\(\(SLURM\|PBS\|LSB\|SGE\)_[A-Z0-9_]*\)=.*/\1/p' | sort -u | head -n 12 | tr '\n' ' ')
if [ -n "${SLURM_JOB_ID:-}${PBS_JOBID:-}${LSB_JOBID:-}${SGE_TASK_ID:-}" ]; then say "inside a job" "yes; variables set (names only): $JOB"; warn "this session is a job of a scheduler: it can end at a time limit"; else say "inside a job" no; fi
KEEP=$(found tmux screen nohup systemd-run); say "for a job that continues" "$KEEP"
[ "$KEEP" = missing ] && warn "none of tmux, screen, nohup, systemd-run: a lost connection stops the work"
soft() { sed -n "s/^Max $1  *\([^ ]*\) .*/\1/p" /proc/self/limits; }
say "limits of the session" "CPU time (s) $(soft 'cpu time'), open files $(soft 'open files'), processes $(soft 'processes'), locked memory (bytes) $(soft 'locked memory')"
[ "$(soft 'cpu time')" = unlimited ] || warn "the CPU time of a program is limited"
say "other users logged in" "$(who | awk -v me="$(id -un)" -v id="$(id -u)" '$1 != me && $1 != id { print $1 }' | sort -u | grep -c .)"

part "GPUs"
Q=index,name,compute_cap,driver_version,memory.total,memory.used,utilization.gpu,mig.mode.current,compute_mode,persistence_mode,ecc.mode.current
Q=$Q,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,power.min_limit,power.max_limit,temperature.gpu,pcie.link.gen.max,pcie.link.width.max,pci.bus_id
SMI=missing; GPUS=""
on_the_bus() {   # the display devices (class 0x03) of NVIDIA (vendor 0x10de) on the PCI bus; nothing when the list cannot be read
  n=0; seen=no
  for d in /sys/bus/pci/devices/*; do
    [ -r "$d/vendor" ] || continue; seen=yes
    [ "$(cat "$d/vendor")" = 0x10de ] && case "$(cat "$d/class")" in 0x03*) n=$((n + 1));; esac
  done
  [ $seen = no ] && return; [ $n -gt 0 ] && n="$n, but no working driver"; [ "$n" = 0 ] && n=none; say "NVIDIA GPUs on the PCI bus" "$n"
}
if have nvidia-smi; then
  GPUS=$(limit 15 nvidia-smi --query-gpu=$Q --format=csv,noheader); case $? in 124|143) SMI=hangs;; *) SMI=answers;; esac
  echo "$GPUS" | grep -q '^[0-9][0-9]*, ' || GPUS=""
fi
if [ -n "$GPUS" ]; then
  DRIVER=$(echo "$GPUS" | awk -F', *' 'NR == 1 { print $4 }')
  say "driver" "$DRIVER, CUDA $(limit 8 nvidia-smi | sed -n 's/.*CUDA[A-Za-z ]*Version: *\([0-9.]*\).*/\1/p' | head -n 1)"
  APPS=$(limit 8 nvidia-smi --query-compute-apps=gpu_bus_id,process_name --format=csv,noheader)
  # the name of a GPU program without its folder; not shown when it contains a space (folder or arguments)
  NAMES=$(echo "$APPS" | awk 'NF { bus = $1; sub(/,$/, "", bus); sub(/^[^ ]* /, ""); n = $0; if (n ~ / /) n = "(name not shown)"; else sub(/.*\//, "", n); print bus, n }')
  echo "$GPUS" | awk -F', *' -v apps="$NAMES" 'BEGIN { k = split(apps, l, "\n"); for (i = 1; i <= k; i++) { if (l[i] == "") continue; b = l[i]; sub(/ .*/, "", b); n = l[i]; sub(/^[^ ]* /, "", n); c[b]++; w[b] = w[b] (w[b] == "" ? "" : ", ") n } }
    { printf "GPU %s: %s, compute capability %s\n", $1, $2, $3
      printf "  memory %s, %s used; busy %s; %s; temperature %s C\n", $5, $6, $7, "programs: " c[$23] + 0 (c[$23] ? " (" w[$23] ")" : ""), $20
      printf "  MIG %s; compute mode %s; persistence %s; ECC %s; PCIe %s.0 x%s at most\n", $8, $9, $10, $11, $21, $22
      printf "  clock %s now, %s at most; memory clock %s now, %s at most\n", $12, $13, $14, $15
      printf "  power %s now; limit %s (from %s to %s)\n", $16, $17, $18, $19 }'
  [ "$(echo "$GPUS" | grep -c .)" -gt 1 ] && warn "more than one GPU: run.sh takes GPU 0, or the one that GPU=<number> names before every call"
  [ "$(echo "$APPS" | grep -c .)" -gt 0 ] && warn "programs already use the GPUs (see above; a container can hide those of others)"
  echo "$GPUS" | awk -F', *' '$6 + 0 > 1024 || $7 + 0 > 5 { b = 1 } END { exit !b }' && warn "a GPU is in use: more than 1 GiB of its memory, or more than 5 % busy"
  echo "$GPUS" | awk -F', *' '$8 == "Enabled" { b = 1 } END { exit !b }' && warn "MIG is on: a whole GPU is wanted"
  echo "$GPUS" | awk -F', *' '$9 ~ /Prohibited/ { b = 1 } END { exit !b }' && warn "a GPU has the compute mode Prohibited"
  echo "$GPUS" | awk -F', *' -v w=$GPU_WANTED '$3 == w { b = 1 } END { exit !b }' || warn "no GPU of compute capability $GPU_WANTED"
  at_least "$DRIVER" $DRIVER_WANTED || missing "an NVIDIA driver $DRIVER_WANTED or newer (found $DRIVER)"
  case "$(sed -n 's/^RmProfilingAdminOnly: *//p' /proc/driver/nvidia/params)" in
    0) say "GPU counters" "open to every user";;
    1) say "GPU counters" "for administrators only"; [ "$(id -u)" = 0 ] || missing "access to the GPU counters: only an administrator can open them (times can be measured without them)";;
    *) say "GPU counters" "not stated"; warn "it is not known whether the GPU counters are open";;
  esac
  [ -n "${CUDA_VISIBLE_DEVICES+x}" ] && warn "CUDA_VISIBLE_DEVICES is set in this shell"
elif [ $SMI = hangs ]; then
  say "NVIDIA driver" "nvidia-smi gives no answer within 15 s"; on_the_bus; missing "a working NVIDIA driver, $DRIVER_WANTED or newer"
elif [ $SMI = answers ] && DRIVER=$(limit 10 nvidia-smi --query-gpu=driver_version --format=csv,noheader | grep '^[0-9]' | head -n 1) && [ -n "$DRIVER" ]; then
  say "driver" "$DRIVER (nvidia-smi does not know every field: raw values)"
  for q in name,compute_cap memory.total,memory.used,utilization.gpu mig.mode.current,compute_mode persistence_mode,ecc.mode.current clocks.sm,clocks.max.sm,clocks.max.mem power.limit,power.max_limit; do
    echo "  $q"; limit 4 nvidia-smi --query-gpu=index,$q --format=csv,noheader | sed -n 's/^\([0-9][0-9]*\), /    GPU \1: /p'
  done
  at_least "$DRIVER" $DRIVER_WANTED || missing "an NVIDIA driver $DRIVER_WANTED or newer (found $DRIVER)"
elif [ $SMI = answers ]; then
  say "NVIDIA driver" "nvidia-smi exists, but it finds no working driver"; on_the_bus; missing "a working NVIDIA driver, $DRIVER_WANTED or newer"
else
  say "NVIDIA driver" "missing (no nvidia-smi)"; on_the_bus; missing "an NVIDIA GPU with a driver $DRIVER_WANTED or newer"
fi
# could we reset a GPU, or restart the machine, ourselves? Only what is known without trying: a reset needs an administrator, and no program on the GPU
if [ "$(id -u)" = 0 ]; then RESET="as root"; [ "$INSIDE" = no ] || RESET="perhaps: root, but inside a container"
elif have sudo && id -Gn | tr ' ' '\n' | grep -q -x -E 'sudo|wheel|admin'; then RESET="perhaps: with sudo (not tried)"; else RESET="no: no administrator rights"; fi
say "GPU reset or restart by us" "$RESET; $(echo "$GPUS" | grep -c '^[0-9]') GPUs; MIG $(echo "$GPUS" | awk -F', *' 'NF > 7 { print $8; n = 1 } END { if (!n) print "not known (no GPU found)" }' | sort -u | tr '\n' ' ')"
if [ $SMI = answers ]; then      # a container can have nvidia-smi without the library that the programs need
  LIB=missing; ldconfig -p | grep -q 'libcuda\.so\.1 ' && LIB=present
  for f in /usr/lib/*/libcuda.so.1 /usr/lib64/libcuda.so.1 /usr/lib/libcuda.so.1 /usr/lib/wsl/lib/libcuda.so.1; do [ -e "$f" ] && LIB=present; done
  say "driver library libcuda" "$LIB"; [ $LIB = present ] || missing "the driver library libcuda.so.1"
  # GPUs behind an NVSwitch register with it first; until then nvidia-smi answers, but CUDA programs do not start. A query of its own: older versions lack the fields
  FABRIC=$(limit 8 nvidia-smi --query-gpu=index,fabric.state,fabric.status --format=csv,noheader | grep '^[0-9][0-9]*, ')
  if [ -z "$FABRIC" ]; then say "GPU interconnect" "not stated"; else
    say "GPU interconnect" "$(echo "$FABRIC" | awk -F', *' '{ gsub(/[][]/, ""); v = ($2 == "N/A" && $3 == "N/A") ? "N/A" : $2 ", " $3; printf "%sGPU %s %s", (NR > 1 ? "; " : ""), $1, v }')"
    echo "$FABRIC" | awk -F', *' '{ gsub(/[][]/, ""); a = tolower($2); if (a == "n/a" || a == "not supported" || (a == "completed" && tolower($3) == "success")) next; b = 1 } END { exit !b }' &&
      warn "the GPU interconnect is not ready: CUDA programs may not start; an administrator has to start the Fabric Manager"
  fi
fi

part "Tools"
nvcc_version() { "$1" --version | sed -n 's/.*release.*V\([0-9.]*\).*/\1/p'; }
KITS=$(for d in /usr/local/cuda /usr/local/cuda-* /opt/cuda /opt/cuda-* /opt/nvidia/cuda* /usr/lib/cuda; do [ -x "$d/bin/nvcc" ] && nvcc_version "$d/bin/nvcc"; done | sort -u | tr '\n' ' ')
say "CUDA toolkits, system" "${KITS:-missing}"
if have nvcc; then say "nvcc of this shell" "$(nvcc_version nvcc)"; else say "nvcc of this shell" missing; fi
say "profilers of this shell" "$(found nsys ncu)"
GOOD=no
for c in g++ g++-11 g++-12 g++-13 g++-14 g++-15 g++-16; do
  if have $c; then v=$($c -dumpfullversion -dumpversion | head -n 1); say "$c" "$v"; at_least "$v" 11 && ! at_least "$v" 17 && [ $GOOD = no ] && GOOD=$c; elif [ $c = g++ ]; then say g++ missing; fi
done
case $GOOD in
  no) missing "a C++ compiler that nvcc 13.4 accepts: g++ 11 to 16. Without one nothing can be built; an administrator has to install it, for example the package g++-14";;
  g++) say "compiler for nvcc" "g++";;
  *) say "compiler for nvcc" "$GOOD, not the default g++"; warn "start run.sh with HOSTCXX=$GOOD: nvcc 13.4 does not accept the default g++";;
esac
for t in cmake ninja make git python3; do if have $t; then v=$($t --version < /dev/null | number); say $t "${v:-present}"; else say $t missing; fi; done
if have python3 && PIP=$(cd / && limit 10 python3 -m pip --version | number) && [ -n "$PIP" ]; then say pip "$PIP"; elif have pip3; then say pip "$(limit 10 pip3 --version | number)"; else say pip missing; fi
for t in make git tar gzip xz sha256sum awk sed; do have $t || missing "the command $t"; done
for t in curl wget tar xz; do if have $t; then v=$($t --version < /dev/null | number); say $t "${v:-present}"; else say $t missing; fi; done
have curl || have wget || missing "curl or wget"
[ -n "${MODULEPATH:-}" ] && say "environment modules" yes

part "Disk"
space() { limit 10 df -PT "$2" | awk -v t="$1:" 'NR == 2 { printf "%-27s %s, %.0f GiB free of %.0f GiB\n", t, $2, $5 / 1048576, $3 / 1048576; ok = 1 } END { if (!ok) printf "%-27s unknown\n", t }'; }
space "current folder" .; space "home" "${HOME:-/}"; space "temporary folder" "${TMPDIR:-/tmp}"; space "shared memory" /dev/shm
FREE=$(limit 10 df -P . | awk 'NR == 2 { printf "%d", $4 / 1048576 }')
[ "${FREE:-0}" -ge $DISK_WANTED ] || missing "disk space in the current folder: ${FREE:-0} GiB free, wanted $DISK_WANTED GiB"
[ -w . ] || missing "permission to write in the current folder"
MOUNT=$(limit 10 df -P . | awk 'NR == 2 { print $6 }')
awk -v m="$MOUNT" '$2 == m && $4 ~ /(^|,)noexec(,|$)/ { b = 1 } END { exit !b }' /proc/mounts && missing "a folder where programs may run (the current one is mounted noexec)"

part "Network"
if [ -n "${https_proxy:-}${HTTPS_PROXY:-}${http_proxy:-}${HTTP_PROXY:-}${all_proxy:-}${ALL_PROXY:-}" ]; then say proxy set; else say proxy "not set"; fi
BIG=https://developer.download.nvidia.com/compute/cuda/redist/nsight_systems/linux-x86_64/nsight_systems-linux-x86_64-2026.3.2.476-archive.tar.xz
GNU=no; wget --help 2>&1 | grep -q -- --no-hsts && GNU=yes            # GNU wget: without --no-hsts it can write a file in the home folder
ask() {   # ask <name> <address>: one line, the HTTP status or "no answer"
  if have curl; then s=$(curl -q -s -I -o /dev/null --max-time 8 -w '%{http_code}' "$2")
  elif [ $GNU = yes ]; then s=$(limit 10 wget --no-hsts -S --spider -t 1 -T 8 "$2" 2>&1 | sed -n 's/^ *HTTP\/[0-9.]* \([0-9]*\).*/\1/p' | tail -n 1)
  elif have wget; then if limit 10 wget -q -T 8 --spider "$2"; then say "$1" answers; else say "$1" "no answer"; fi; return
  else say "$1" "not tested"; return; fi
  case "$s" in ""|000) say "$1" "no answer";; 403|407|5??) say "$1" "refused, HTTP $s";; *) say "$1" "answers, HTTP $s";; esac
}
NET=$( { ask "example.com" https://example.com/ & ask "github.com" https://github.com/ & ask "codeload.github.com" https://codeload.github.com/ &
  ask "pypi.org" https://pypi.org/simple/ & ask "files.pythonhosted.org" https://files.pythonhosted.org/ & ask "download.pytorch.org" https://download.pytorch.org/whl/ &
  ask "NVIDIA download server" $BIG & wait; } | sort )
echo "$NET"
DEAD=$(echo "$NET" | sed -n 's/^\([^:]*\): *\(no answer\|refused\|not tested\).*/\1/p' | tr '\n' ',' | sed 's/,$//; s/,/, /g'); [ -n "$DEAD" ] && missing "an answer from: $DEAD"
# 16 MB from another place of the 1.19 GB file in every run (chosen by the clock): the servers keep what was read before, and a second reading of the same place is faster
RANGE=$(awk -v s="$START" 'BEGIN { o = s * 7919 % 1170 * 1000000; printf "%.0f-%.0f", o, o + 15999999 }')
if have curl; then curl -q -s -r "$RANGE" -o /dev/null --max-time 8 -w '%{speed_download}' $BIG |
  awk -v g=$DOWNLOAD_GB '$1 > 0 { printf "%-27s %.1f MB/s in a short test; estimate for %d GB at this speed: %.0f minutes\n", "download speed:", $1 / 1e6, g, g * 1e9 / $1 / 60 }'; fi

part "Result"
case "$ARCH" in x86_64) ;; aarch64) warn "the CPU is an Arm: other downloads are needed";; *) missing "an x86-64 or Arm CPU";; esac
if [ -n "$MISSING" ]; then echo "MISSING:"; printf '%s' "$MISSING"; else echo "MISSING: nothing"; fi
[ -n "$WARN" ] && { echo "TO KNOW:"; printf '%s' "$WARN"; }
echo "Not needed on the machine: a CUDA toolkit, CMake, Python and root. They come with the work, in its own folder."
echo "=== end of the machine check, $(($(date +%s) - START)) s"
