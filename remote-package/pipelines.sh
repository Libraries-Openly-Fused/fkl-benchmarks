# The application pipelines of the paper: the steps pipebuild and pipelines of run.sh, which reads this file. They only run when they are named; README.md says what they give.
# Four programs of fkl-benchmarks b358fa00 (FKL 37a47fd4), unchanged, each with the protocol of its printed RTX 4090 record (the window-script.sh in results/rtx4090/<record>):
#   e4    e4_preprocessing_cu, record e4-build-once: a warm-up (E4a, batch 300), then three complete runs, on the GPU's cores
#   npp   benchmark_npp_batchresize_x_split3D_cu, record cleanup-window-a: three runs, not pinned. One process always runs both of its tests; only ..._No_CPU_Overhead counts
#   e19   e19_crop_sweep_cu, record e19-crop-sweep-retime-94fd215: a sweep is one process per N (1, 10, ..., 150); a warm-up sweep, then three sweeps
#   e20   e20_reductions_cu, record e20-reductions: a complete unused run, then three runs, then one under Nsight Systems
# Every process checks its outputs before it times them, and pipelines_check.py reads these checks: a program with a failed check is not timed any further, the others go on.
# Environment:
#   PIPELINES="e19 e20"   only these programs (default: e4 npp e19 e20)
#   HOSTCXX=g++-14        another C++ compiler, for both steps: pipelines runs the programs that pipebuild made with it
#   CAP=10.3              pipebuild for this compute capability, also on a machine without a GPU (default: that of the measured GPU)
CAP=${CAP:-$($SMI --query-gpu=compute_cap --format=csv,noheader 2> /dev/null)}
PSRC=$W/fkl-benchmarks-pipelines; PCOMMIT=b358fa00635614f08ed8a83ca32a870b723c28a5; PFKL=37a47fd4a22beef3ef4fff6b51a71ede05655c0e
# The C++ compiler and its version are in the names of the build folders: in the folder of another compiler CMake drops its options, and make keeps the old objects
CXXP=$(command -v "${HOSTCXX:-g++}"); CXXV=$([ -n "$CXXP" ] && "$CXXP" -dumpfullversion 2> /dev/null); BTAG=$CAP-$(basename "${CXXP:-none}" | tr + x)-$CXXV
OCV=$W/opencv-4.14.0-$BTAG; PBLD=$W/build-pipelines-$BTAG; PIPELINES=${PIPELINES:-e4 npp e19 e20}
ANYCORE=$(taskset -pc $$ | awk '{ print $NF }')   # every core that this script may use
PTARGETS="e4_preprocessing_cu benchmark_npp_batchresize_x_split3D_cu e19_crop_sweep_cu e20_reductions_cu"
declare -A PROGRAM=([e4]=e4_preprocessing_cu [npp]=benchmark_npp_batchresize_x_split3D_cu [e19]=e19_crop_sweep_cu [e20]=e20_reductions_cu)
[[ $CAP =~ ^[0-9]+\.[0-9]$ ]] || [[ " $STEPS " != *" pip"* ]] || { echo "the compute capability of GPU $GPU is not known ($CAP): name it, for example CAP=10.3"; exit 1; }
for p in $PIPELINES; do [[ " e4 npp e19 e20 " == *" $p "* ]] || { echo "PIPELINES: unknown program $p (e4 npp e19 e20)"; exit 1; }; done

# pipebuild may run in a second terminal while this machine does something that is not timed. It never runs at the same time as a timed step: the later one waits
quiet() {
  case $1 in check|timed|nsys|ncu|b4|printed|pipebuild|pipelines) ;; *) return;; esac
  exec 7> $W/quiet.lock; flock -n 7 && return
  log "== $1 waits until $([ $1 = pipebuild ] && echo 'the timed step has' || echo 'pipebuild, a build in another terminal, has') ended"; flock 7
}

own() {   # own <folder> <compiler>: a build folder that pipebuild made for this compiler. One of a compiler with the same name and version from another place is emptied
  [ ! -e $1 ] || [ -f $1/made-by-pipebuild ] || { say "  $1 is there, but pipebuild did not make it: move it away"; return 1; }
  [ "$(cat $1/made-by-pipebuild 2> /dev/null)" = "$2" ] && return
  [ ! -e $1 ] || say "  ${1##*/} is from another compiler ($(cut -d, -f1 $1/made-by-pipebuild)): it is built again"
  rm -rf $1 && mkdir $1 && echo "$2" > $1/made-by-pipebuild
}
do_pipebuild() {   # OpenCV with only the modules that the programs use, then the programs, for the measured GPU. Nothing is timed and no GPU is used
  need $CMAKE $PSRC $W/opencv $W/opencv_contrib $CUDA/include/npp.h && compiler_ok || return 1
  local cxx=$CXXP cc b=$W/build-opencv-$BTAG bad=0 t s m; cc=$(dirname $cxx)/$(basename $cxx | sed 's/g++/gcc/')
  [ -x $cc ] || { say "  THERE IS NO C COMPILER $(basename $cc) next to $(basename $cxx): OpenCV needs both"; return 1; }
  [ -L $CUDA ] || need $CUDA/npp-complete || return 1   # an interrupted unpacking of NPP
  for t in $OCV $b $PBLD; do own $t "$cxx, $($cxx --version | head -1)" || return 1; done
  local E=(env -i HOME=$HOME TMPDIR=$W/tmp LANG=C.UTF-8 PATH=$CUDA/bin:$(dirname $cxx):/usr/bin:/bin FKLB_CUDA_HOME=$CUDA LD_LIBRARY_PATH=$CUDA/lib64 OPENCV_DOWNLOAD_PATH=$W/downloads/opencv CUDA_VISIBLE_DEVICES=)
  if [ -e $OCV/complete ]; then say "  OpenCV for compute capability $CAP is there (${OCV##*/})"; else
    s=$(date +%s)
    # The options of the OpenCV of the printed records. What differs is outside the functions that the programs call: only these modules, no cuBLAS and cuFFT (1.1 GB; for gemm and dft),
    # no image formats, nothing that would be taken from the machine when it has it (zlib, LAPACK, Eigen, video), and on Arm no KleidiCV (a download, for functions on the CPU)
    "${E[@]}" $CMAKE -S $W/opencv -B $b -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$OCV -DCMAKE_C_COMPILER=$cc -DCMAKE_CXX_COMPILER=$cxx \
      -DOPENCV_EXTRA_MODULES_PATH=$W/opencv_contrib/modules -DBUILD_LIST=core,imgproc,imgcodecs,cudev,cudaarithm,cudafilters,cudaimgproc,cudawarping \
      -DWITH_CUDA=ON -DCUDA_TOOLKIT_ROOT_DIR=$CUDA -DCUDA_ARCH_BIN=$CAP -DCUDA_ARCH_PTX= -DWITH_CUFFT=OFF -DWITH_CUBLAS=OFF -DWITH_NVCUVID=OFF -DWITH_NVCUVENC=OFF \
      -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_python3=OFF -DWITH_OPENCL=OFF -DBUILD_ZLIB=ON \
      -DWITH_LAPACK=OFF -DWITH_EIGEN=OFF -DWITH_ADE=OFF -DWITH_KLEIDICV=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF -DWITH_VTK=OFF -DWITH_VA=OFF -DWITH_VA_INTEL=OFF -DWITH_V4L=OFF -DWITH_OBSENSOR=OFF \
      -DWITH_JPEG=OFF -DWITH_PNG=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_OPENEXR=OFF -DWITH_AVIF=OFF > $OUT/opencv-configure.log 2>&1 \
      || { say "  OpenCV: configure failed: $(grep -m1 -A1 'CMake Error' $OUT/opencv-configure.log | tr '\n' ' ' | cut -c1-200)"; return 1; }
    grep -E '^#[a-z_0-9]+ "' $b/CMakeDownloadLog.txt > $OUT/opencv-downloads.txt   # its other lines hold addresses
    grep -q '^#cmake_download' $OUT/opencv-downloads.txt && { say "  OpenCV: configure downloads a file that fetch.sh does not check (opencv-downloads.txt)"; return 1; }
    for m in core imgproc imgcodecs cudev cudaarithm cudafilters cudaimgproc cudawarping; do
      grep -m1 'To be built:' $OUT/opencv-configure.log | grep -qw $m || { say "  OpenCV: the module $m would not be built (opencv-configure.log)"; return 1; }
    done
    "${E[@]}" make -C $b -j$JOBS install > $OUT/opencv-build.log 2>&1 || { say "  OpenCV: NOT BUILT: $(grep -m1 -E 'error|Error' $OUT/opencv-build.log | cut -c1-200)"; return 1; }
    : > $OCV/complete; say "  built OpenCV 4.14.0 for compute capability $CAP with $cxx $CXXV in $(( $(date +%s) - s )) s"
  fi
  s=$(date +%s)
  "${E[@]}" $CMAKE -S $PSRC -B $PBLD -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCMAKE_CXX_COMPILER=$cxx -DCMAKE_CUDA_HOST_COMPILER=$cxx -DFKLB_REQUIRED_NVCC=13.4 \
    -DFKLB_CUDA_ARCH=${CAP/./} -DFKLB_ENABLE_HIP=OFF -DOPENCV_DIR=$OCV > $OUT/configure.log 2>&1 || { say "  configure failed: $(grep -m1 -A1 'CMake Error' $OUT/configure.log | tr '\n' ' ' | cut -c1-200)"; return 1; }
  mkdir -p $OUT/bin
  for t in $PTARGETS; do   # each on its own: one that does not build does not take the others with it
    if "${E[@]}" make -C $PBLD -j$JOBS $t VERBOSE=1 > $OUT/build-$t.log 2>&1 && program_ok $PBLD/bin/$t; then
      cp $PBLD/bin/$t $OUT/bin/; say "  built $t, sha256 $(sha256sum < $PBLD/bin/$t | cut -c1-16)"
    else say "  NOT BUILT, or not as expected: $t (build-$t.log)"; bad=1; fi
  done
  ( cd $OUT/bin && sha256sum * 2> /dev/null ) > $OUT/programs.sha256; cp $OUT/programs.sha256 $PBLD/programs.sha256
  say "  the programs took $(( $(date +%s) - s )) s"; return $bad
}
program_ok() {   # the commits in the program are the fixed ones, without local changes, and CUDA, NPP and OpenCV come from the work folder (or from the toolkit that CUDA_READY names)
  local libs; libs=$(env -i PATH=/usr/bin:/bin ldd $1) || return 1
  grep -aq $PCOMMIT $1 && grep -aq $PFKL $1 && ! grep -aqE '[0-9a-f]{40}-dirty' $1 || { say "  $(basename $1) does not carry the expected commits"; return 1; }
  grep -aqF "GNU $CXXV" $1 || { say "  $(basename $1) was not compiled with $CXXP $CXXV"; return 1; }   # its CSV files name the host compiler of nvcc
  echo "$libs" > $OUT/libraries-$(basename $1).txt
  echo "$libs" | grep -q 'not found' && { say "  $(basename $1) does not find $(echo "$libs" | awk '/not found/ { printf "%s ", $1 }')"; return 1; }
  echo "$libs" | awk '/libcudart|libnpp|libopencv/ { print $3 }' | while read -r t; do case $(readlink -f $t) in $(readlink -f $W)/*|$(readlink -f $CUDA)/*) ;; *) exit 1;; esac; done \
    || { say "  $(basename $1) loads a library from outside the work folder"; return 1; }
}

# ---- the timed step
others() { $SMI --query-compute-apps=process_name --format=csv,noheader | grep -v '^/usr/' | grep -c .; }   # programs on the measured GPU; /usr/ is a desktop session
IDLE=0.5; FOLLOWS=0   # the printed runs started below this 1-minute load
idle() {   # before a run: no other program on the GPU, and a quiet machine, for which it waits up to 5 minutes. e19 and e20 wait before every run, as in their printed windows; e4 and npp only
           # before their first one (FOLLOWS=1: the next runs start at once, as printed, so that e4's warm-up is right before its first timed run)
  local t0=$(date +%s) l n
  while :; do
    l=$(cut -d' ' -f1 /proc/loadavg); n=$(others); [ $n = 0 ] && { [ $FOLLOWS = 1 ] || awk -v l=$l -v m=$IDLE 'BEGIN { exit !(l < m) }'; } && return 0
    [ $(( $(date +%s) - t0 )) -ge 300 ] && break; sleep 5
  done
  [ $n = 0 ] || { say "  ${1#$OUT/} NOT STARTED: another program uses GPU $GPU"; return 1; }
  IDLE=$(awk -v l=$l 'BEGIN { print l + 0.5 }'); say "  after 5 minutes the load of this machine is still $l, from other programs. The runs go on, from now on below $IDLE"
}
COMPILERS='cc1plus|cc1|cudafe\+\+|cicc|ptxas|nvlink|lto1|rustc|clang|clang\+\+'
watch() {   # watch <folder>: every 2 s during a run, a line in monitor.txt when the GPU has another program than the run's own (also a second one without a name), or a compiler works
  local a c; renice -n 19 $BASHPID > /dev/null; [ -z "$SCORE" ] || taskset -pc $SCORE $BASHPID > /dev/null
  while sleep 2 && kill -0 $$ 2> /dev/null; do
    a=$($SMI --query-compute-apps=process_name --format=csv,noheader | grep -v '^/usr/'); c=$(pgrep -lx "$COMPILERS" | cut -d' ' -f2 | sort -u | tr '\n' ' ')
    [ -z "$c" ] && [ $(echo "$a" | grep -c .) -le 1 ] && ! echo "$a" | grep -qv -e "^$PBLD/bin/" -e '^\[' -e '^$' || echo "$(date +%T) on the GPU: $(echo $a); compilers: ${c:-none}" >> $1/monitor.txt
  done
}
one() {   # one <folder> <time limit in s> <kind of check> <command ...>: one run, then its checks
  local d=$1 t=$2 kind=$3 k rc; shift 3; idle $d || return 1; mkdir -p $d; echo "before $(cat /proc/loadavg)" > $d/load.txt; : > $d/monitor.txt
  watch $d 7>&- 8>&- 9>&- & k=$!; go $d $t "$@"; rc=$?; kill $k; wait $k 2> /dev/null; [ $rc = 0 ] || return 1; echo "after $(cat /proc/loadavg)" >> $d/load.txt
  $PY -I -B $HERE/pipelines_check.py $kind $d || return 1
  for k in 1 2 3 4 5; do [ $(others) = 0 ] && break; sleep 1; done   # its own entry can stay for a moment
  [ $(others) = 0 ] && [ ! -s $d/monitor.txt ] || { say "  ${d#$OUT/}: another program ran beside it, so this run does not count: $(head -1 $d/monitor.txt | cut -c1-150)"; return 1; }
}
pipe_e4() { local n FOLLOWS=0 p=$PBLD/bin/e4_preprocessing_cu; one $OUT/e4/warmup 1800 e4 env E4_EXPERIMENTS=E4a E4_BATCHES_ONLY=300 $p || return 1; FOLLOWS=1; for n in 1 2 3; do one $OUT/e4/quiet-run$n 1800 e4 $p || return 1; done; }
pipe_npp() { local n FOLLOWS=0; for n in 1 2 3; do one $OUT/npp/run$n 1200 npp taskset -c $ANYCORE $PBLD/bin/benchmark_npp_batchresize_x_split3D_cu || return 1; FOLLOWS=1; done; }
pipe_e19() { local k n; for k in warmup quiet-run1 quiet-run2 quiet-run3; do for n in 1 $(seq 10 10 150); do one $OUT/e19/$k/N$(printf %03d $n) 600 e19 env E19_CROPS=$n $PBLD/bin/e19_crop_sweep_cu || return 1; done; done; }
pipe_e20() {
  local k p=$PBLD/bin/e20_reductions_cu; for k in unused quiet-run1 quiet-run2 quiet-run3; do one $OUT/e20/$k 1800 e20 $p || return 1; done
  one $OUT/e20/nsys 1800 e20 $CUDA/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o $OUT/e20/nsys/e20 $p   # not a time: what every call enqueues, and whether the spin covers it
}
do_pipelines() {
  need $PY || return 1; local p t bad=0 d
  if [ ! -s $PBLD/programs.sha256 ]; then
    say "  no programs from pipebuild for compute capability $CAP with ${CXXP:-g++} $CXXV"
    for d in $W/build-pipelines-$CAP-*; do [ -s $d/programs.sha256 ] && say "  there are programs of another compiler: HOSTCXX=$(cut -d, -f1 $d/made-by-pipebuild) bash run.sh $W pipelines"; done; return 1
  fi
  ( cd $PBLD/bin && sha256sum -c --quiet ../programs.sha256 ) || { say "  the programs are not the ones that pipebuild checked: run pipebuild again"; return 1; }
  exec 8>> $W/state/fetch.lock; flock -n 8 || { say "  fetch.sh still runs: nothing is timed beside downloads"; return 1; }
  cp $PBLD/programs.sha256 $OUT/; cp $W/versions.txt $OUT/ 2> /dev/null; cp $PBLD/made-by-pipebuild $OUT/compiler.txt; say "  ${PBLD##*/}: programs of $(cat $OUT/compiler.txt); $PIPELINES on the cores $CORES (npp: not pinned)"; sampler
  for p in $PIPELINES; do
    grep -q "^[0-9a-f]*  ${PROGRAM[$p]}\$" $PBLD/programs.sha256 || { say "  $p: NOT COMPLETE: pipebuild did not build it, or did not accept it"; bad=1; continue; }
    t=$(date +%s); if pipe_$p; then say "  $p complete, $(( ($(date +%s) - t + 30) / 60 )) min"; else say "  $p: NOT COMPLETE"; bad=1; fi
  done
  kill $SAMPLER; flock -u 8; return $bad
}
