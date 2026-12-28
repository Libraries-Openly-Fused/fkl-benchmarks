"""The window script of the RTX 5050 run of the attention section: one script for the bf16 and the FP8 inputs (65,536 tokens), from the accepted window.sh of BW-1a by the replacements below.
   make_window_5050.py <S> <fkl-benchmarks commit> <FKL commit> <sha256 of the manifest> <sha256 of the FP8 input list> <name> [--groups fkl,cudnn,cutlass,fp8,fp8cutlass,fp8py,pyplain,fi] [--fi-modules SHA --fi-script PATH] [--pyrows cudnn_python,flash_attn4] [--iters N]
   --groups: the programs of the window, in their order. --pyrows: the rows of e16_baselines.py in the group pyplain. --iters: a rehearsal with N short blocks per row"""
import argparse
ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ('S', 'main', 'fkl', 'manifest', 'in8', 'name')]
ap.add_argument('--groups', default='fkl,cudnn,cutlass,fp8,fp8cutlass,fp8py,pyplain,fi'); ap.add_argument('--fi-modules', default=''); ap.add_argument('--fi-script', default=''); ap.add_argument('--pyrows', default='cudnn_python,flash_attn4'); ap.add_argument('--iters', default=''); a = ap.parse_args()
ALL = dict(   # group: folder, CSV, kind, timeout, rows and timed rows, rows of the ncu run
    fkl=('e16-attention', 'shell', 1800, '152 152', '8 0'), cudnn=('e16-cudnn', 'envi', 900, '120 120', '6 0'), cutlass=('e16-cutlass', 'envi', 900, '60 60', '3 0'), fp8=('e16-fp8', 'shell', 1800, '61 60', '4 0'),
    fp8cutlass=('e16-fp8-cutlass', 'envi', 900, '21 20', '2 0'), fp8py=('e16-fp8-baselines', 'python', 3600, 'after the check', 'after the check'), pyplain=('e16-baselines', 'python', 3600, 'after the check', 'after the check'), fi=('e16-flashinfer', 'flashinfer', 1800, '60 60', '3 0'),
    prims=('e16-flashinfer-prims', 'flashinfer', 1800, '84 80', '8 0'))   # FlashInfer's FP8 products (e16_flashinfer_prims.py --tiles all): 4 rows in 20 configurations and for the check input. In the place of fi, never with it
ROWS8 = 'cudnn_fp8_python,flashattn4_fp8in,flashattn4_fp8in_compiled'   # e16_fp8_baselines.py without flash-attn 2 (fkl-paper, 2026-12-26)
G = a.groups.split(','); assert set(G) <= set(ALL) and len(set(G)) == len(G) and G[0] in ('fkl', 'fp8') and not {'fi', 'prims'} <= set(G) and (not {'fi', 'prims'} & set(G) or (a.fi_modules and a.fi_script)), G
FI = 'prims' if 'prims' in G else 'fi'
R = a.pyrows.split(','); assert set(R) <= {'cudnn_python', 'flash_attn4', 'flash', 'cudnn', 'flash_attn', 'triton'}, R   # each of them has 20 rows and no probe that is not counted below
S = a.S; O = '/home/oscar/tfkl-bench/scratch/blackwell/official-4090'; s = open('/home/oscar/tfkl-bench/scratch/blackwell/bw1a/official-b358fa0/window.sh').read(); CHK = [c for g, c in (('pyplain', 'check'), ('fp8py', 'check8')) if g in G and (g == 'fp8py' or {'cudnn_python', 'flash_attn4'} & set(R))]
def r(x, y, n=1):
    global s
    assert s.count(x) == n, (s.count(x), x[:150]); s = s.replace(x, y)
def cut(x, z, y):
    global s
    assert s.count(x) == 1, (s.count(x), x[:120]); i = s.index(x); j = s.index(z, i); s = s[:i] + y + s[j:]
cut('# GPU window "bw1a-e16-rtx5050"', 'readonly T=', f'''# GPU window "{a.name}" on the RTX 5050 (sm_120, nvidia-smi index 0): {'the attention section with bf16 and with FP8 inputs' if G[0] == 'fkl' else 'attention with Q, K and V in FP8, all libraries'} in one session, 20 configurations with 65536 tokens (Oscar, 2026-12-25:
# not comparable with the RTX 4090 records of 262144). Written by official-4090/make_window_5050.py from the accepted window of BW-1a: same guards, isolation, warm-up and stop rules.
# 0. CHECK, no result: cuDNN's Python engine and flash-attention 4 with every other plan ({', '.join(CHK) or 'none'}), three passes each; scripts/e16_plan_choices.py writes the fastest ones for the rows *_alt.
# 1. TIMED: three rounds of {' '.join(G)}; round 1 in the reverse order.   2. NSYS: the same at rotate 0.   3. NCU: the same with D = 64, not causal, S = 512, one untimed call per row.
# Rows of e16_baselines.py: {a.pyrows if 'pyplain' in G else 'none'}.
''')
r('MROOT=/home/oscar/tfkl-bench/scratch/blackwell/bw1a/official-b358fa0/mock', f'MROOT={S}/mock'); r('NAME=bw1a-e16-rtx5050\n', f'NAME={a.name}\n'); r('S=$T/scratch/blackwell/bw1a/official-b358fa0\n', f'S={S}\n')
r('BCUTLASS=$S/build/bin/e16_cutlass_cu\n', 'BCUTLASS=$S/build/bin/e16_cutlass_cu; BFP8=$S/build/bin/e16_fp8_cu; BFP8CUTLASS=$S/build/bin/e16_fp8_cutlass_cu\n')
r('PYC=f27c6051c6d2a94e9f7f6e32307abcc1b3c43ec1', 'PYC=68991391af3a14204d89ac4d44b6c607b60d3565   # the reviewed head of #134'); r("differs from f27c605's", "differs from that of 68991391")
cut('MAIN=b358fa00635614f08ed8a83ca32a870b723c28a5', '\n', f'MAIN={a.main}; FKL={a.fkl}'); r('PY16=$W/pytorch-attention/e16_baselines.py;', 'PY16=$W/pytorch-attention/e16_baselines.py; PY8=$W/pytorch-attention/e16_fp8_baselines.py; CHOOSER=$W/scripts/e16_plan_choices.py;')
cut('COMPOSE=epilogue_flashattn', 'TOKENS=65536', f'NCUFI=(--section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base --target-processes application-only)   # FlashInfer: its program starts ninja and cuobjdump, and ncu hung in 5 of 14 calls that followed the child processes, in 0 of 22 without them (2026-12-26)\nPYROWS={a.pyrows}; ITERS={a.iters}   # ITERS: a rehearsal with that many short blocks per row; empty: the programs\' own\n')
cut('INPUTS_SHA_SHA256=', 'CUDNN_ROOT=', s[s.index('INPUTS_SHA_SHA256='):s.index('CUDNN_ROOT=')] + f'INPUTS8=$T/e16-work/inputs-fp8-t$TOKENS; INPUTS8_SHA=$S/inputs-fp8-sha256.txt; INPUTS8_SHA_SHA256={a.in8}\n')
r('regex:launchDPP_Kernel|dequantKV|affineBf16|attention_kernel_batched_impl', 'regex:launchDPP_Kernel|affineBf16|dequantKVe4m3x16|dequantQKVe4m3x16|attention_kernel_batched_impl')
cut('OUT=$S/window; MANIFEST=', '\n', f'OUT=$S/window{"-rehearsal" if a.iters else ""}; MANIFEST=$S/window-files.sha256; MANIFEST_SHA256={a.manifest}')
if a.iters: r('$S/window.sh', '$S/window-rehearsal.sh', s.count('$S/window.sh')); r('$S/window-tmp', '$S/window-rehearsal-tmp'); r('LOG=$T/fkl-benchmarks/results/rtx4090/e0-run.log', 'LOG=$S/rehearsal-run.log')
L = {g: ALL[g] for g in G}; csvn = {g: v[0].replace('-', '_') + '.csv' for g, v in L.items()}; C = dict(check=('e16-plan-check', 'python', 1800, '880 270', ''), check8=('e16-fp8-plan-check', 'python', 1800, '820 210', '')); L.update({c: C[c] for c in CHK})
csvn.update(check='e16_baselines_check.csv', check8='e16_fp8_check.csv'); arr = lambda f: ' '.join(f'[{g}]={f(g, v)}' for g, v in L.items())
cut('declare -A DIRN=', 'IDLE_CORES=', f'''declare -A DIRN=({arr(lambda g, v: v[0])})
declare -A CSVN=({arr(lambda g, v: csvn[g])})
declare -A ROWS=({arr(lambda g, v: f'"{v[3]}"')}) PROBES=({'[check]=1' if 'check' in CHK else ''}{f" [pyplain]={len(set(R) - {'cudnn_python'})}" if 'pyplain' in G and set(R) - {'cudnn_python'} else ''})
declare -A NCUROWS=({' '.join(f'[{g}]="{v[4]}"' for g, v in L.items() if v[4])})   # D 64, not causal, S 512
declare -A KIND=({arr(lambda g, v: v[1])})
declare -A TIMEOUT=({arr(lambda g, v: v[2])})
''')
r('"$BCUDNN" "$BCUTLASS" "$MANIFEST" "$OUT"', '"$BCUDNN" "$BCUTLASS" "$BFP8" "$BFP8CUTLASS" "$PY8" "$CHOOSER" "$INPUTS8" "$MANIFEST" "$OUT"'); r('"$BFKL" "$BCUDNN" "$BCUTLASS" "$NSYS" "$NCU"; do', '"$BFKL" "$BCUDNN" "$BCUTLASS" "$BFP8" "$BFP8CUTLASS" "$NSYS" "$NCU"; do')
r('refuse_blocked_binaries $BFKL $BCUDNN $BCUTLASS ||', 'refuse_blocked_binaries $BFKL $BCUDNN $BCUTLASS $BFP8 $BFP8CUTLASS ||'); r('names exactly the five files', 'names exactly the nine files')
r('[ "$(grep -c . $MANIFEST)" = 5 ] || { echo "the manifest does not name 5 files', '[ "$(grep -c . $MANIFEST)" = 9 ] || { echo "the manifest does not name 9 files'); r('for f in $BFKL $BCUDNN $BCUTLASS $PY16 $TRITON_ENV; do', 'for f in $BFKL $BCUDNN $BCUTLASS $BFP8 $BFP8CUTLASS $PY16 $PY8 $CHOOSER $TRITON_ENV; do')
r('for b in $BFKL $BCUDNN $BCUTLASS; do\n  strings', 'for b in $BFKL $BCUDNN $BCUTLASS $BFP8 $BFP8CUTLASS; do\n  strings'); r('strings $BFKL | grep -q -x $FKL || { echo "$BFKL does not carry', 'for b in $BFKL $BFP8; do strings $b | grep -q -x $FKL || { echo "$b does not carry'); r('does not carry FKL $FKL: not starting"; exit 1; }\n', 'does not carry FKL $FKL: not starting"; exit 1; }; done\n')
r('''|| { echo "$INPUTS holds other files: not starting"; exit 1; }
''', '''|| { echo "$INPUTS holds other files: not starting"; exit 1; }
  # the library that was compiled is the pinned one: every header of FKL in the compiler's dependency lists is in the worktree's external/fkl
  for d in fkl-self/CMakeFiles/e16_attention_cu.dir/attention/e16_attention.cu.o.d fkl-self/CMakeFiles/e16_fp8_cu.dir/attention/e16_fp8.cu.o.d; do
    h=$(tr ' ' '\\n' < $S/build/$d | grep '/fused_kernel/'); [ -n "$h" ] && ! echo "$h" | grep -q -v "^$W/external/fkl/include/" || { echo "$S/build/$d: a header of FKL is not from $W/external/fkl: not starting"; exit 1; }
  done
  [ "$(sha256sum $INPUTS8_SHA | cut -d' ' -f1)" = "$INPUTS8_SHA_SHA256" ] && ( cd $INPUTS8 && sha256sum -c --quiet $INPUTS8_SHA ) && [ "$(ls $INPUTS8 | wc -l)" = "$(grep -c . $INPUTS8_SHA)" ] \\
    || { echo "the FP8 inputs in $INPUTS8 are not the prepared ones: not starting"; exit 1; }
''')
r('5 files match the manifest', '9 files match the manifest'); r('  [ $mode = ncu ] && want="${want% *} 0"   # the profile run: every row, none timed\n', '  [ $mode = ncu ] && want=${NCUROWS[$prog]}   # the profile run: one configuration, none timed\n' + '''  case ${KIND[$prog]} in shell|envi) grep -q -x "# repo: fkl-benchmarks $MAIN" $f && grep -q -x "# fkl: $FKL" $f || { echo "$f does not name fkl-benchmarks $MAIN and FKL $FKL in its header"; ok=0; };; esac
''')
P = r"printf '%s\n'"; E = 'E16_ROTATE=$2 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS'
cmds = dict(fkl=f'{P} env {E} "${{b[@]}}" $BFKL', cudnn=f'{P} /usr/bin/env {E} "${{b[@]}}" $BCUDNN', cutlass=f'{P} /usr/bin/env {E} "${{b[@]}}" $BCUTLASS', fp8=f'{P} env {E} E16_FP8_INPUT_DIR=$INPUTS8 "${{b[@]}}" $BFP8',
            fp8cutlass=f'{P} /usr/bin/env {E} E16_FP8_INPUT_DIR=$INPUTS8 "${{b[@]}}" $BFP8CUTLASS', fp8py=f'{P} $PY $PY8 --out e16_fp8_baselines.csv --rows {ROWS8} --rotate $2 --plan-choices $OUT/plan-choices-fp8.tsv --tokens $TOKENS --input-dir $INPUTS8 "${{y[@]}}"',
            pyplain=f'{P} $PY $PY16 --out e16_baselines.csv --rotate $2 --backends $PYROWS {"--plan-choices $OUT/plan-choices.tsv " if "check" in CHK else ""}--tokens $TOKENS --input-dir $INPUTS "${{y[@]}}"',
            fi=f'{P} $PYFI -W ignore $FISCRIPT --out e16_flashinfer.csv --rotate $2 --tokens $TOKENS --input-dir $INPUTS "${{y[@]}}"',
            prims=f'{P} $PYFI -W ignore $FISCRIPT --out e16_flashinfer_prims.csv --tiles all --rotate $2 --tokens $TOKENS --input-dir $INPUTS8 "${{y[@]}}"',
            check=f'{P} $PY $PY16 --out e16_baselines_check.csv --rotate $2 --backends flash_attn4,cudnn_python --plans all --iters 7 --warmup-ms 100 --tokens $TOKENS --input-dir $INPUTS',
            check8=f'{P} $PY $PY8 --out e16_fp8_check.csv --rows cudnn_fp8_python,flashattn4_fp8in --rotate $2 --plans all --iters 7 --warmup-ms 100 --tokens $TOKENS --input-dir $INPUTS8')
cut('# cmd <program> <rotate>: the program', 'timed() {', '''# cmd <program> <rotate> [one]: the program's command (printed one word per line; no word holds a space). one: with D 64, not causal, S 512 only (the profile runs)
cmd() {
  local b=() y=()
  [ "${3:-}" = one ] && { b=(E16_DIMS=64 E16_SEQS=512 E16_CAUSAL=0); y=(--dims 64 --seqs 512 --causal 0); }
  [ -n "$ITERS" ] && { b+=(E16_ITERS=$ITERS E16_WARMUP_MS=20 E16_BLOCK_MS=2); y+=(--iters $ITERS --warmup-ms 20 --block-ms 2); }
  case $1 in
''' + ''.join(f'    {g}) {cmds[g]};;\n' for g in L) + '  esac\n}\n')
alt = lambda f, rows: '$(( ' + ' + '.join(f"$(grep -c $'^{x}\\t' $OUT/{f}) * {m}" for x, m in rows) + ' ))'
one = lambda f, rows: '$(( ' + ' + '.join(f"$(awk -F'\\t' '$1 == \"{x}\" && $2 == 64 && $3 == 512 && $4 == 0' $OUT/{f} | wc -l) * {m}" for x, m in rows) + ' ))'
body = ''
for c in CHK:
    f, rows, base, extra, g = (('plan-choices.tsv', [(x, 1) for x in R if x in ('cudnn_python', 'flash_attn4')], 20 * len(R), 0, 'pyplain') if c == 'check' else ('plan-choices-fp8.tsv', [('cudnn_fp8_python', 1), ('flashattn4_fp8in', 2)], 60, 3, 'fp8py'))
    body += f'''for r in 0 1 2; do mapfile -t c < <(cmd {c} $r); one_run check/{c}-pass$(( r + 1 )) {c} timed - "${{c[@]}}"; done
python3 -I -B $CHOOSER -o $OUT/{f} $OUT/check/{c}-pass[123]/${{CSVN[{c}]}} > $OUT/{f[:-4]}.txt 2>&1 && [ -s $OUT/{f} ] || {{ finish "STOPPED after {c} (e16_plan_choices.py failed)"; exit 1; }}
N={alt(f, rows)}; ROWS[{g}]="$(( {base} + {extra} + N )) $(( {base} + N ))"; NCUROWS[{g}]="$(( {base // 20 + extra} + {one(f, rows)} )) 0"
echo "# $(date -Iseconds) {c}: $N rows *_alt; {g} has ${{ROWS[{g}]}} rows (all, timed) and ${{NCUROWS[{g}]% *}} in the ncu run; {f} sha256 $(sha256sum < $OUT/{f} | cut -c1-64)"
'''
if 'pyplain' in G and 'check' not in CHK: body += f'ROWS[pyplain]="{20 * len(R)} {20 * len(R)}"; NCUROWS[pyplain]="{len(R)} 0"\n'
cut('traced() {', 'for r in 0 1 2; do\n  echo "# $(date -Iseconds) round $r', '''# the variables of the C++ programs stay before the tool: cpp_split sets V (the words before the binary) and X (the binary)
cpp_split() { V=("${@:1:$#-1}"); X="${@: -1}"; }
traced() {   # traced <program>: the program's command at rotate 0 under nsys
  local c V X d=nsys/${DIRN[$1]} b=${DIRN[$1]}; mapfile -t c < <(cmd $1 0)
  case ${KIND[$1]} in
    shell|envi) cpp_split "${c[@]}"; one_run $d $1 nsys $b "${V[@]}" $NSYS "${NSYSOPT[@]}" -o $OUT/$d/$b $X;;
    *) one_run $d $1 nsys $b $NSYS "${NSYSOPT[@]}" -o $OUT/$d/$b "${c[@]}";;
  esac
}
profiled() {   # profiled <program>: D 64, not causal, S 512 at rotate 0 with one untimed call per row, under ncu
  local c V X n=("${NCUCPP[@]}") d=ncu/${DIRN[$1]} b=${DIRN[$1]}; mapfile -t c < <(cmd $1 0 one); [ $1 = cudnn ] && n=("${NCUPY[@]}")
  case ${KIND[$1]} in
    shell|envi) cpp_split "${c[@]}"; one_run $d $1 ncu $b "${V[@]}" E16_PROFILE=1 $NCU "${NCUOPT[@]}" "${n[@]}" --export $OUT/$d/$b $X;;
    flashinfer) one_run $d $1 ncu $b $NCU "${NCUFI[@]}" "${NCUPY[@]}" --export $OUT/$d/$b "${c[@]}" --profile;;
    *) one_run $d $1 ncu $b $NCU "${NCUOPT[@]}" "${NCUPY[@]}" --export $OUT/$d/$b "${c[@]}" --profile;;
  esac
}
''' + (f'echo "# $(date -Iseconds) the check of the Python rows\' plans, before the timed rounds: {", ".join(CHK)}, 3 passes each (--plans all)"\n' if CHK else '') + body + f'PROGRAMS="{" ".join(G)}"\n')
r('order="rows4 compose py cutlass cudnn fkl"', f'order="{" ".join(G[::-1])}"'); r('the ncu runs (rotate 0, one untimed call per row)', 'the ncu runs (D 64, not causal, S 512, one untimed call per row)')
if FI in G:   # FlashInfer: its environment, its modules compiled before for this GPU, a ninja that refuses to build in the measured runs, an environment of its own for its runs (as in the RTX 4090 window)
    m = open(f'{O}/make_window.py').read(); part = lambda x, z: m[m.index(x):m.index(z, m.index(x))]
    r('BFP8CUTLASS=$S/build/bin/e16_fp8_cutlass_cu\n', f'''BFP8CUTLASS=$S/build/bin/e16_fp8_cutlass_cu
O=$T/scratch/blackwell/official-4090; PYFI=$O/venv-flashinfer/bin/python; FISCRIPT={a.fi_script}; FIWORK=$O/fi/workspace-{'prims-official' if FI == 'prims' else '5050'}; FITOOLS=$O/tools
FILIST=$O/fi/installed.txt; FIMODULES=$S/flashinfer-modules.sha256; FIMODULES_SHA256={a.fi_modules}   # the compiled {'kernels of its FP8 back-end' if FI == 'prims' else 'modules, their sources and build files'}
FI_WANT="flashinfer-python 0.7.8 torch 2.14.1+cu130; 56 packages as pinned"
''')
    ok = part('fi_modules_ok() {', "''')").replace('\\\\\n', '\\\n').replace('= 8 ]', '= 6 ]').replace('eight modules', 'six modules')
    if FI == 'prims':   # one object file for every head size, mask and tile, no build.ninja
        x = ok.index('[ "$(find $FIWORK -name build.ninja | wc -l)" = 6 ]'); ok = ok[:x] + '[ "$(find $FIWORK -path "*sm120_prims_fmha_fp8*" -name "*.o" | wc -l)" = 16 ] && [ "$(find $FIWORK -name "*.so" -o -name build.ninja | wc -l)" = 0 ] || { echo "FlashInfer does not have the 16 kernels of its FP8 back-end: not starting"; exit 1; }\n'
    r('does not carry FKL $FKL: not starting"; exit 1; }; done\n', 'does not carry FKL $FKL: not starting"; exit 1; }; done\n' + ok)
    r('    || { echo "the FP8 inputs in $INPUTS8 are not the prepared ones: not starting"; exit 1; }\n', '    || { echo "the FP8 inputs in $INPUTS8 are not the prepared ones: not starting"; exit 1; }\n' + part('  gotfi=$(', "  git -C $W diff --quiet"))
    r('    exec env -u CUDA_LAUNCH_BLOCKING -u LD_PRELOAD $GENV TMPDIR=$TMPDIR', part('    if [ ${KIND[$prog]} = flashinfer ]; then', "''')").replace('\\\\\n', '\\\n'))
    r('want=${NCUROWS[$prog]}   # the profile run: one configuration, none timed\n', "want=${NCUROWS[$prog]}   # the profile run: one configuration, none timed\n  [ $prog = FIPROG ] && { fi_modules_ok || { echo \"FlashInfer's modules changed during $name\"; ok=0; }; }\n".replace('FIPROG', FI) + ("  [ $prog = prims ] && { grep -q -x \"# program: fkl-benchmarks $MAIN\" $f || { echo \"$f does not name fkl-benchmarks $MAIN in its header\"; ok=0; }; }\n" if FI == 'prims' else ''))
    r('|CUTE_|FROST_)', '|CUTE_|FROST_|FLASHINFER)'); r('"$BFP8" "$BFP8CUTLASS" "$PY8"', '"$BFP8" "$BFP8CUTLASS" "$PYFI" "$FISCRIPT" "$FIWORK" "$FITOOLS" "$FIMODULES" "$PY8"'); r('"$BFP8" "$BFP8CUTLASS" "$NSYS" "$NCU"; do', '"$BFP8" "$BFP8CUTLASS" "$PYFI" "$NSYS" "$NCU"; do')
    r('$PY16 $PY8 $CHOOSER $TRITON_ENV; do', '$PY16 $PY8 $CHOOSER $TRITON_ENV $FISCRIPT; do'); r('9 files match the manifest', '10 files match the manifest'); r('names exactly the nine files', 'names exactly the ten files'); r('= 9 ] || { echo "the manifest does not name 9 files', '= 10 ] || { echo "the manifest does not name 10 files')
import os
if os.path.exists(f'{S}/window{"-rehearsal" if a.iters else ""}.sh'): raise SystemExit(f'{S}: the script exists, nothing is overwritten')
open(f'{S}/window{"-rehearsal" if a.iters else ""}.sh', 'w').write(s); print('written:', ' '.join(G), '| python bf16:', a.pyrows if 'pyplain' in G else '-', '| checks:', ' '.join(CHK) or '-')
