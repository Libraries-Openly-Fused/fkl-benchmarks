# Thread block clusters: the step clusters of run.sh, which reads this file. It only runs when it is named, and it needs no other step of run.sh.
# The question: do clusters make FKL's attention with K and V stored in FP8 faster on this GPU? Two blocks of a cluster can share the conversion of K and V, and a data-center GPU can load
# a tile once for all blocks of a cluster (multicast), which no attention kernel here does yet.
#   build     the kernels, made from the library at the commit of clusters-library.env, and four programs, always new, in the record folder: under a minute. For sm_103 (the attention) and
#             sm_103a (the probes), without code for any other GPU
#   probes    clusters_multicast.cu: one load of a K and a V tile for 2, 4 and 8 blocks, against the same load by every block alone; every byte is compared before any time
#             clusters_probe.cu: which clusters form, how many blocks work at a time, what a cluster barrier costs, how fast data go from block to block
#   compare   clusters_compare.cu: the library, the version before it, seven cluster kernels, five limits with wrong output on purpose, and K and V in bf16. D 64 and 128, dense and causal,
#             S 512 to 8192. Every time is the mean of 100 repetitions: five starts (compare/run1 to run5) with 20 repetitions each. The bits of every real row are compared with the library's before it is timed
# At the end clusters_table.py writes clusters.csv and clusters.md, and says whether the record is complete.
# Environment:
#   CLUSTERS="probes"   only these parts (default: probes compare; "build" alone runs no program on the GPU)
#   PROBE_LIMIT=120, COMPARE_LIMIT=600   seconds after which one run of a probe or of a compare program is stopped: more for a machine with a slow disk or CPU
#   HOSTCXX, GPU, TOKENS, ARCH, ROUNDS   as for the other steps. The inputs are the files of the step inputs: if they are not there, this step writes them
. $HERE/clusters-library.env
CLUSTERS=${CLUSTERS:-probes compare}; CSRC=$W/fkl-clusters
for p in $CLUSTERS; do [[ " build probes compare " == *" $p "* ]] || { echo "CLUSTERS: unknown part $p (build probes compare)"; exit 1; }; done

cluster_program() {   # cluster_program <name> <architecture> <source> <definitions ...>
  local n=$1 a=$2 s=$3; shift 3
  env -i HOME=$HOME TMPDIR=$W/tmp LANG=C.UTF-8 PATH=$CUDA/bin:$(dirname $CXXP):/usr/bin:/bin nvcc -ccbin $CXXP -O3 -DNDEBUG -std=c++17 -gencode arch=compute_$a,code=sm_$a \
    --threads 0 -rdc=false -split-compile=0 -ftemplate-depth=1000 -lineinfo -I$PBLD/src -I$CSRC/include "$@" $PBLD/src/$s -o $PBLD/bin/$n > $OUT/build-$n.log 2>&1
}
cluster_build() {
  local t=$(date +%s) p k=() n
  mkdir -p $PBLD/bin $PBLD/src && cp $HERE/clusters* $PBLD/src/ || return 1
  $PY -I -B $HERE/clusters_bodies.py $CSRC $CLUSTERS_BEFORE $PBLD/src > $OUT/bodies.log 2>&1 || { say "  the kernels could not be made: $(tail -1 $OUT/bodies.log | cut -c1-200)"; return 1; }
  cluster_program clusters_probe $ARCH clusters_probe.cu & k+=($!)
  cluster_program clusters_multicast $ARCH clusters_multicast.cu & k+=($!)
  for n in 64 128; do cluster_program clusters_compare_d$n $PLAIN clusters_compare.cu -DCLUSTERS_D=$n "-DLIBRARY_COMMIT=\"$CLUSTERS_FKL\"" & k+=($!); done
  for p in "${k[@]}"; do wait $p; done
  for p in clusters_probe clusters_multicast clusters_compare_d64 clusters_compare_d128; do
    if [ -x $PBLD/bin/$p ]; then say "  built $p, sha256 $(sha256sum < $PBLD/bin/$p | cut -c1-16)"; else say "  NOT BUILT: $p: $(grep -m1 -E 'error|Error' $OUT/build-$p.log | cut -c1-200)"; fi
  done
  say "  FKL $(git -C $CSRC rev-parse HEAD), with $CXXID, in $(( $(date +%s) - t )) s"
  [ -x $PBLD/bin/clusters_multicast ] && { n=$($CUDA/bin/cuobjdump -sass $PBLD/bin/clusters_multicast | grep -c 'UBLKCP.*MULTICAST')
    [ $n -gt 0 ] && say "  the machine code has $n multicast instructions" || say "  THE MACHINE CODE FOR sm_$ARCH HAS NO MULTICAST INSTRUCTION: the times of the multicast are not those of a data-center GPU"; }
  for n in 64 128; do [ ! -x $PBLD/bin/clusters_compare_d$n ] || precision $PBLD/bin/clusters_compare_d$n dequantised=HMMA.16816.F32.BF16 bf16=HMMA.16816.F32.BF16 || return 1; done
  [ $(ls $PBLD/bin | wc -l) = 4 ]
}
# A kernel that waits for an exchange that never comes does not end by itself (the cluster kernels wait without a count). So the runs have short limits, and a run that was stopped is the last one of its
# program: in the worst case the step loses two probe limits and one compare limit. A complete run needs about a quarter of its limit (RTX 5050 with 65536 tokens: 26 s for the longest probe, 101 s for a compare run; with 262144 tokens about 150 s, calculated)
PROBE_LIMIT=${PROBE_LIMIT:-120}; COMPARE_LIMIT=${COMPARE_LIMIT:-600}
for p in "$PROBE_LIMIT" "$COMPARE_LIMIT"; do [[ $p =~ ^[1-9][0-9]*$ ]] || { echo "PROBE_LIMIT and COMPARE_LIMIT are whole seconds, not '$p'"; exit 1; }; done   # timeout takes 0 as no limit
cluster_stop() { STOPPED="$STOPPED $1"; REASON=$2; REASONS="$REASONS; $2"; }   # cluster_stop <programs that do not start again> <the reason, for the log and the last line of the step>
cluster_run() {   # cluster_run <folder> <time limit in s> <last line of its output> <command ...>: a quiet machine before it, nothing else beside it (pipelines.sh), its own checks passed
  local d=$1 t=$2 last=$3 k rc p s; shift 3; p=${1##*/}; p=${p%_d[0-9]*}; [ -x $1 ] || { say "  ${d#$OUT/}: NOT RUN: ${1##*/} was not built"; return 1; }
  [[ " $STOPPED " != *" $p "* ]] || { say "  ${d#$OUT/}: NOT RUN: $REASON"; return 1; }
  idle $d || { cluster_stop "clusters_multicast clusters_probe clusters_compare" "another program did not leave the GPU before ${d#$OUT/}"; return 1; }; s=$SECONDS; mkdir -p $d; echo "before $(cat /proc/loadavg)" > $d/load.txt; : > $d/monitor.txt
  watch $d 7>&- 8>&- 9>&- & k=$!; go $d $t "$@"; rc=$?; kill $k; wait $k 2> /dev/null; echo "after $(cat /proc/loadavg)" >> $d/load.txt
  if [ $rc = 124 ] || [ $rc = 137 ]; then   # by timeout, or killed
    echo "was stopped after $(( SECONDS - s )) s (exit $rc, time limit $t s)" > $d/stopped.txt; cluster_stop $p "${d#$OUT/} $(cat $d/stopped.txt)"
    say "  $REASON: perhaps a wait that never ends. No further run of $p"; return 1
  fi
  [ $rc = 0 ] && [ "$(tail -1 $d/stdout.txt)" = "$last" ] || { say "  ${d#$OUT/}: NOT RIGHT: $(grep -m1 -E 'WRONG|FAILED|\.(cu|h):[0-9]+ ' $d/stdout.txt | cut -c1-200)"; return 1; }
  for k in 1 2 3 4 5; do [ $(others) = 0 ] && break; sleep 1; done
  [ $(others) = 0 ] && [ ! -s $d/monitor.txt ] || { say "  ${d#$OUT/}: another program ran beside it, so this run does not count: $(head -1 $d/monitor.txt | cut -c1-150)"; : > $d/does-not-count; return 1; }
}
cluster_inputs() {   # cluster_inputs <D>: the input files of this D, written if they are not there, and their checksums
  local d=$1; [ -x $PBLD/bin/clusters_compare_d$d ] || { say "  D $d: NOT RUN: clusters_compare_d$d was not built"; return 1; }
  go $OUT/inputs-d$d 1200 $PBLD/bin/clusters_compare_d$d inputs || { say "  $(tail -1 $OUT/inputs-d$d/stdout.txt)"; return 1; }
  [ $TOKENS = 262144 ] || { say "  D $d: the input files for $TOKENS tokens have no known checksums"; return 0; }
  ( cd $I16 && grep "_d${d}_" $HERE/inputs-bf16-262144.sha256 | sha256sum -c --quiet ) > $OUT/inputs-d$d/diff.txt 2>&1 && say "  D $d: the input files are the ones of the RTX 4090 record" \
    || { say "  D $d: NOT RUN: the input files differ from the RTX 4090 record (inputs-d$d/diff.txt)"; return 1; }
}
do_clusters() {
  local PBLD=$OUT/build bad=0 dims="" STOPPED="" REASON="" REASONS="" m r n   # PBLD: watch() of pipelines.sh knows our programs by it
  [ -x $PY ] || local PY=$(ls -d $W/python/cpython-3.12*/bin/python3.12 2> /dev/null | head -1)   # uv's Python is enough: this step needs no package
  [ -n "$PY" ] || { say "  no Python: fetch the item uv first"; return 1; }
  need $CSRC/include/fused_kernel && compiler_ok || return 1
  [ "$(git -C $CSRC rev-parse HEAD)" = $CLUSTERS_FKL ] && [ -z "$(git -C $CSRC status --porcelain)" ] && git -C $CSRC cat-file -e $CLUSTERS_BEFORE^{commit} 2> /dev/null \
    || { say "  ${CSRC##*/} is not the library of clusters-library.env, or has changed files: fetch the item clusters again"; return 1; }
  cp $W/versions.txt $OUT/ 2> /dev/null; cluster_build || bad=1; [ $ABORT = 0 ] || return 1   # a wrong precision: nothing runs
  [ "$CLUSTERS" = build ] && { say "  clusters: only built, $([ $bad = 0 ] && echo complete || echo NOT COMPLETE)"; return $bad; }
  exec 8>> $W/state/fetch.lock; flock -n 8 || { say "  fetch.sh still runs: nothing is timed beside downloads"; return 1; }
  sampler
  if [[ " $CLUSTERS " == *" probes "* ]]; then
    # the multicast first: the RTX 5050 could test its logic, but not the instruction of a data-center GPU, so a fault shows in the first minute
    cluster_run $OUT/probes/multicast $PROBE_LIMIT "multicast: complete" $PBLD/bin/clusters_multicast 8 64 || bad=1   # MiB: in the L2 cache, and as many as K and V in FP8 with D 128 and 262,144 tokens
    for m in ask look barrier pass rate; do cluster_run $OUT/probes/$m $PROBE_LIMIT "$m: complete" $PBLD/bin/clusters_probe $m || bad=1; done
  fi
  if [[ " $CLUSTERS " == *" compare "* ]]; then
    for n in 64 128; do cluster_inputs $n && dims="$dims $n" || bad=1; done
    for r in $(seq 0 $(( ROUNDS - 1 ))); do for n in $([ $(( r % 2 )) = 0 ] && echo $dims || echo $dims | awk '{ print $2, $1 }'); do
      cluster_run $OUT/compare/run$(( r + 1 ))/d$n $COMPARE_LIMIT "outputs right" $PBLD/bin/clusters_compare_d$n run $(( r * 6 )) || bad=1
    done; done
  fi
  kill $SAMPLER; flock -u 8
  $PY -I -B $HERE/clusters_table.py $OUT $ROUNDS $CLUSTERS || bad=1
  say "  clusters ($CLUSTERS): $([ $bad = 0 ] && echo COMPLETE || echo "NOT COMPLETE${REASONS:+: ${REASONS#; }}")"; return $bad
}
