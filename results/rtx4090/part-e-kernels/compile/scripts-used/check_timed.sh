#!/bin/bash
# PART E item 1, AFTER the compile window (CPU only, outside the lock, nice 19, cores 8-15,24-31; nothing runs): the SASS check of every object the
# window compiled (work/warm-up/*.o and work/rounds/*.o) against the program it comes from, built fresh at the window's main (progs-build, prepare.sh):
# every kernel of the object (3, 2 or 1, as KERNELS says) must pair by demangled name with the program's kernel and be identical (SASS, registers, stack, shared, local, constant bank
# 0), by pr435_sass_identity.py without the rename rule (sass_identity_norename.py; the tools of the SASS gate). Also: per TU, are the objects of the
# rounds byte-identical (sha256)? (information). Exit 2 if any object is not identical (data, reported); exit 1 = a step failed.
#   check_timed.sh [<window work folder> <output folder>]     (default work, timed-check)
set -u
T=/home/oscar/tfkl-bench; C=$T/scratch/part-e/compile2; W=$C/fkl-bench-ac2849d9; PB=$C/progs-build/bin; SU=$T/scratch/e19-diag/scripts-used
WORK=${1:-$C/work}; O=${2:-$C/timed-check}; CORES=8-15,24-31
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
mkdir -p $O
exec > >(tee -a $O/console.txt) 2>&1
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
source $T/toolchains/env-cuda13.4.sh > /dev/null || fail env
export CUDA_VISIBLE_DEVICES= TMPDIR=$C/tmp-prepare
say "PART E timed-object SASS check start; script sha256 $(sha256sum < "$0" | cut -c1-64); work $WORK"
sha256sum -c --quiet $C/prepare/binaries.sha256 || fail "the fresh programs differ from prepare/binaries.sha256"
for f in $SU/sass_identity_norename.py $SU/pr435_sass_identity.py $W/scripts/sass_tools.py; do echo "tool sha256 $(sha256sum $f)"; done
declare -A PROG=( [e19]=e19_crop_sweep_cu [e20]=e20_reductions_cu [e16]=e16_attention_cu )
declare -A KERNELS=( [e16_mma_raw_d64]=3 [e16_mma_raw_d128]=2 [e16_mma_epilogue_fused_d64]=3 [e16_mma_epilogue_fused_d128]=2 )   # the others: 1
n=0; bad=0
echo "label,object,program,status,result,kernels,tiles,B_instructions,B_registers,B_sass_sha256_16,object_sha256" > $O/timed-check.csv
for obj in $(cd $WORK && find . -name '*.o' | sed 's#^\./##' | LC_ALL=C sort); do
  label=${obj%%/*}; f=${obj#*/}; tu=${f%%.r*}; p=${PROG[${tu%%_*}]}; D=$O/$label/${f%.o}
  mkdir -p $D/A $D/B && cp -p $PB/$p $D/A/${tu}_cu && cp -p $WORK/$obj $D/B/${tu}_cu && chmod +x $D/B/${tu}_cu || fail "copy $obj"
  taskset -c $CORES nice -n 19 python3 -I -B $SU/sass_identity_norename.py $SU/pr435_sass_identity.py --tools $W/scripts --a $p=$D/A --b $tu=$D/B \
    --out $D/sass.txt --csv $D/sass.csv > /dev/null   # exits 1 when a kernel is only in A (the program's other kernels): judged below
  [ -s $D/sass.txt ] && [ -s $D/sass.csv ] || fail "tool on $obj wrote no report"
  v=$(sed -n 6p $D/sass.txt)
  k=${KERNELS[$tu]:-1}
  r=$(python3 -I - $D/sass.csv $k <<'PYK'
import csv, re, sys
rs = [r for r in csv.DictReader(open(sys.argv[1])) if r["status"] != "only in A"]
assert len(rs) == int(sys.argv[2]), (len(rs), sys.argv[2])
res = ("instructions", "registers", "stack", "shared", "local", "cbank0", "LDL", "STL", "sass_sha256_16")
same = all(r["status"] == "identical" and all(r["A_" + c] == r["B_" + c] for c in res) for r in rs)
def tiles(n):
    m = re.search(r"FlashAttentionMmaDPP<.*?, (\d+), (\d+), (\d+)>, ", n)
    return "x".join(m.groups()) if m else "-"
rs.sort(key=lambda r: tiles(r["B_demangled"]))
print("identical" if same else "DIFFERENT", len(rs), " ".join(tiles(r["B_demangled"]) for r in rs), " ".join(r["B_instructions"] for r in rs),
      " ".join(r["B_registers"] for r in rs), " ".join(r["B_sass_sha256_16"] for r in rs), sep=",")
PYK
  ) || fail "parse $obj: $r"
  ok=no; echo "$v" | grep -q -E "B $k; pairs $k .*identical $k, different 0, .*only in B 0" && [ "${r%%,*}" = identical ] && ok=yes
  [ $ok = yes ] || bad=$((bad + 1)); n=$((n + 1))
  echo "$label,$f,$p,${r%%,*},$ok,${r#*,},$(sha256sum < $WORK/$obj | cut -c1-64)" >> $O/timed-check.csv
  echo "$label $f vs $p: $v | $r | identical: $ok"
done
[ $n -gt 0 ] || fail "no objects in $WORK"
say "per TU, the sha256 of its objects in the rounds (equal across rounds?):"
python3 -I -c "
import csv, collections
d = collections.defaultdict(set)
for r in csv.DictReader(open('$O/timed-check.csv')):
    if r['label'] == 'rounds': d[r['object'].split('.r')[0]].add(r['object_sha256'])
for k in d: print(f'  {k}: {len(d[k])} distinct object sha256 over the rounds')
"
[ $bad = 0 ] && { say "all $n objects identical to their programs' kernels"; exit 0; } || { say "$bad of $n objects NOT identical"; exit 2; }
