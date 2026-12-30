# The application pipelines of the paper: the steps pipebuild and pipelines of run.sh, which reads this file. They only run when they are named; README.md says what they give.
# Four programs of fkl-benchmarks d118b425 (FKL 413df91a), unchanged, each with the protocol of the official RTX 4090 record (results/rtx4090/repetitions-100, window/window-script.sh): only the pairs that the paper
# compares, and the two programs of a pair are timed in turn, one block of each after the other
#   e4    e4_preprocessing_cu, 10 to 150 crops: OpenCV against cvGPUSpeedup, and the hand-written version against FKL
#   npp   benchmark_npp_batchresize_x_split3D_cu, 10 to 150 crops: NPP against FastNPP, whose CPU part runs once before the calls, or in every call
#   e19   e19_crop_sweep_cu, 1 and 10 to 150 crops, one process each: OpenCV and NPP against FKL
#   e20   e20_reductions_cu, 1 and 10 to 150 crops: OpenCV, NPP and Thrust against FKL
# Every time is the mean of 100 repetitions: five starts of each program (run1 to run5) with 20 repetitions of every row. All four programs run in every start, and their order changes from start to start, by the
# rule of the official run. Before the first start one of them runs once to warm the GPU (heat-up, not used). After the last start each program runs once under Nsight Systems (nsys/, no times).
# Every process checks its outputs before it times them, and pipelines_check.py reads these checks and the repetitions: a program with a failed check does not start again, the others go on.
# At the end tables.py writes tables/times.csv and tables/speedups.csv, and beside them the ratios of the RTX 4090.
# Environment:
#   PIPELINES="e19 e20"   only these programs (default: e4 npp e19 e20)
#   HOSTCXX=g++-14        another C++ compiler, for both steps: pipelines runs the programs that pipebuild made with it
#   CAP=10.3              pipebuild for this compute capability, also on a machine without a GPU (default: that of the measured GPU)
CAP=${CAP:-$($SMI --query-gpu=compute_cap --format=csv,noheader 2> /dev/null)}
PSRC=$W/fkl-benchmarks-pipelines; PCOMMIT=d118b425516ada590b3628b13f7c583d6b783c48; PFKL=413df91ae3d67e7adf07848c7888f46b28bacb28
BTAG=$CAP-$CXXTAG   # the C++ compiler and its version, see run.sh
OCV=$W/opencv-4.14.0-$BTAG; PBLD=$W/build-pipelines-$BTAG; PIPELINES=${PIPELINES:-e4 npp e19 e20}
PTARGETS="e4_preprocessing_cu benchmark_npp_batchresize_x_split3D_cu e19_crop_sweep_cu e20_reductions_cu"
declare -A PROGRAM=([e4]=e4_preprocessing_cu [npp]=benchmark_npp_batchresize_x_split3D_cu [e19]=e19_crop_sweep_cu [e20]=e20_reductions_cu)
[[ $CAP =~ ^[0-9]+\.[0-9]$ ]] || [[ " $STEPS " != *" pip"* ]] || { echo "the compute capability of GPU $GPU is not known ($CAP): name it, for example CAP=10.3"; exit 1; }
for p in $PIPELINES; do [[ " e4 npp e19 e20 " == *" $p "* ]] || { echo "PIPELINES: unknown program $p (e4 npp e19 e20)"; exit 1; }; done

# pipebuild may run in a second terminal while this machine does something that is not timed. It never runs at the same time as a timed step: the later one waits
quiet() {
  case $1 in check|timed|gputime|ncu|b4|printed|pipebuild|pipelines|clusters) ;; *) return;; esac
  exec 7> $W/quiet.lock; flock -n 7 && return
  log "== $1 waits until $([ $1 = pipebuild ] && echo 'the timed step has' || echo 'pipebuild, a build in another terminal, has') ended"; flock 7
}

do_pipebuild() {   # OpenCV with only the modules that the programs use, then the programs, for the measured GPU. Nothing is timed and no GPU is used
  need $CMAKE $PSRC $W/opencv $W/opencv_contrib $CUDA/include/npp.h && compiler_ok || return 1
  local cxx=$CXXP cc b=$W/build-opencv-$BTAG bad=0 t s m; cc=$(dirname $cxx)/$(basename $cxx | sed 's/g++/gcc/')
  [ -x $cc ] || { say "  THERE IS NO C COMPILER $(basename $cc) next to $(basename $cxx): OpenCV needs both"; return 1; }
  [ -L $CUDA ] || need $CUDA/npp-complete || return 1   # an interrupted unpacking of NPP
  for t in $OCV $b $PBLD; do own $t pipebuild || return 1; done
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
IDLE=0.5
busy_cores() { local a b; a=$(head -1 /proc/stat); sleep 3; b=$(head -1 /proc/stat); awk -v a="$a" -v b="$b" -v n=$(nproc --all) 'BEGIN { split(a, x); split(b, y); for (i = 2; i <= 9; i++) { d = y[i] - x[i]; t += d; if (i != 5 && i != 6) s += d }; printf "%.2f", (t > 0 ? n * s / t : 99) }'; }
idle() {   # before every run: no other program on the GPU, and less than half a core at work during 3 s, as in the official run. It waits up to 5 minutes for that
  local t0=$(date +%s) l n
  while :; do
    l=$(busy_cores); n=$(others); [ $n = 0 ] && awk -v l=$l -v m=$IDLE 'BEGIN { exit !(l < m) }' && return 0
    [ $(( $(date +%s) - t0 )) -ge 300 ] && break
  done
  [ $n = 0 ] || { say "  ${1#$OUT/} NOT STARTED: another program uses GPU $GPU"; return 1; }
  IDLE=$(awk -v l=$l 'BEGIN { print l + 0.5 }'); say "  after 5 minutes other programs still keep $l cores of this machine at work. The runs go on, from now on below $IDLE"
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
  $PY -I -B $HERE/pipelines_check.py $kind $d > $d/check.txt 2>&1 || { cat $d/check.txt; return 1; }   # tables.py leaves out a program with a line in check.txt
  for k in 1 2 3 4 5; do [ $(others) = 0 ] && break; sleep 1; done   # its own entry can stay for a moment
  [ $(others) = 0 ] && [ ! -s $d/monitor.txt ] || { say "  ${d#$OUT/}: another program ran beside it, so this run does not count: $(head -1 $d/monitor.txt | cut -c1-150)"; return 1; }
}
CROPS=10,20,30,40,50,60,70,80,90,100,110,120,130,140,150; SWEEP=$PSRC/results/rtx4090/repetitions-100/window/e19_sweep.sh   # the script of the official run: one process per number of crops
pipe() {   # pipe <program> <folder> <start 0 to 4>: one start with the options of the official run. The odd starts of e19 and e20 go from many crops to few
  local b=$PBLD/bin/${PROGRAM[$1]} dir=up n=1,$CROPS; [ $(( $3 % 2 )) = 0 ] || { dir=down; n=$(echo $n | tr , '\n' | tac | paste -sd,); }
  case $1 in
    e4) one $2 900 e4 env E4_EXPERIMENTS=E4a E4_BATCHES_ONLY=$CROPS E4_PAIRS_ONLY=1 $b;;
    npp) one $2 900 npp $b;;
    e19) one $2 900 e19 bash $SWEEP $b 1 $dir;;
    e20) one $2 900 e20 env E20_CROPS=$n E20_PAIRS_ONLY=1 $b;;
  esac
}
pipe_nsys() {   # pipe_nsys <program>: once under Nsight Systems, not a time: how much of a call is the GPU's part and how much the CPU's.
  # cuda-sw: with cuda it takes the hardware tracing on this GPU, and after that a B300 can give no more records until somebody resets it (a report in NVIDIA's forum)
  local b=$PBLD/bin/${PROGRAM[$1]} d=$OUT/nsys/$1 bad=0 n; local N=($CUDA/bin/nsys profile --trace=cuda-sw,nvtx --sample=none --cpuctxsw=none)
  case $1 in
    e4) one $d 900 e4 env E4_EXPERIMENTS=E4a E4_BATCHES_ONLY=$CROPS E4_PAIRS_ONLY=1 ${N[@]} -o $d/e4 $b || bad=1;;
    npp) one $d 900 npp ${N[@]} -o $d/npp $b || bad=1;;
    e19) for n in 30 150; do one $d/N$(printf %03d $n) 900 e19:$n env E19_CROPS=$n E19_PAIRS_ONLY=1 ${N[@]} -o $d/N$(printf %03d $n)/e19 $b || bad=1; done;;
    e20) one $d 900 e20 env E20_CROPS=1,$CROPS E20_PAIRS_ONLY=1 ${N[@]} -o $d/e20 $b || bad=1;;
  esac; return $bad
}
turn() {   # turn <start 0 to 4> <program ...>: the order of the programs in this start, by the rule of the official run
  local r=$1 i n s; shift; n=$#; s=$(( r / 2 )); local l=("$@")
  for (( i = 0; i < n; i++ )); do [ $(( r % 2 )) = 0 ] && echo ${l[$(( (i + s) % n ))]} || echo ${l[$(( (4 * n - 1 - i - s) % n ))]}; done
}
do_pipelines() {
  need $PY && built pipebuild $PBLD $W/build-pipelines-$CAP-* && need $PBLD/programs.sha256 $SWEEP || return 1; local p r t todo="" out="" bad=0
  ( cd $PBLD/bin && sha256sum -c --quiet ../programs.sha256 ) || { say "  the programs are not the ones that pipebuild checked: run pipebuild again"; return 1; }
  exec 8>> $W/state/fetch.lock; flock -n 8 || { say "  fetch.sh still runs: nothing is timed beside downloads"; return 1; }
  cp $PBLD/programs.sha256 $OUT/; cp $W/versions.txt $OUT/ 2> /dev/null; say "  $PIPELINES on the cores $CORES"; sampler
  for p in $PIPELINES; do
    if grep -q "^[0-9a-f]*  ${PROGRAM[$p]}\$" $PBLD/programs.sha256; then todo="$todo $p"; else say "  $p: NOT COMPLETE: pipebuild did not build it, or did not accept it"; bad=1; fi
  done
  [ -z "$todo" ] || { p=$(turn 0 $todo | head -1); pipe $p $OUT/heat-up/$p 0 || bad=1; }
  for r in $(seq 0 $(( ROUNDS - 1 ))); do
    t=$(date +%s); say "  start $(( r + 1 )) of $ROUNDS:" $(turn $r $todo)
    for p in $(turn $r $todo); do [[ " $out " == *" $p "* ]] && continue; pipe $p $OUT/run$(( r + 1 ))/$p $r || { say "  $p: NOT COMPLETE, it does not start again"; out="$out $p"; bad=1; }; done
    say "  start $(( r + 1 )) took $(( $(date +%s) - t )) s"
  done
  [ -z "$todo" ] || tables $OUT $PSRC || bad=1
  for p in $todo; do [[ " $out " == *" $p "* ]] || pipe_nsys $p || { say "  $p: no profile"; bad=1; }; done
  kill $SAMPLER; flock -u 8; return $bad
}
