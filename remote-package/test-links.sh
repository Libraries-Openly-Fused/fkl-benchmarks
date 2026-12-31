#!/bin/bash
# Tests that fetch.sh and run.sh never change what they did not make: links, a toolkit of the machine, foreign folders. No network (the proxy is an address where nothing listens), no GPU, nothing outside the new folder.
#   bash test-links.sh <new empty folder> [another fetch.sh]        (with an older fetch.sh, the tests show what it would have changed)
set -u; T=${1:?usage: bash test-links.sh <new empty folder> [another fetch.sh]}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir "$T" && T=$(cd "$T" && pwd) || exit 1; P=$T/package; mkdir "$P" && cp "$HERE"/* "$P"/ && { [ -z "${2:-}" ] || cp "$2" "$P/fetch.sh"; } || exit 1
pass=0; fail=0; ARCH=$(uname -m)
tree() { (cd "$1" && find . -printf '%p %y %m %s %T@ %l\n' | sort; find . -type f -exec sha256sum {} + | sort) | sha256sum; }   # names, kinds, modes, sizes, times, link targets and contents
ok() { if [ "$2" = 0 ]; then pass=$((pass + 1)); echo "PASS $1"; else fail=$((fail + 1)); echo "FAIL $1"; fi; }
# a stand-in for the toolkit: the three programs give the right versions; and one archive with other files of the same names, as the package would unpack it
tool() { mkdir -p "$1"/bin "$1"/targets/lib && for x in "nvcc V13.4.92" "ncu Version 2026.3.1" "nsys 2026.3.2"; do printf '#!/bin/sh\necho "%s"\n# %s\n' "${x#* }" "$2" > "$1/bin/${x%% *}"; chmod +x "$1/bin/${x%% *}"; done; }
tool "$T/ready" "the toolkit of the machine"; ln -s targets/lib "$T/ready/lib64"; echo old > "$T/ready/version.json"
tool "$T/src/a" "from the archive"; mkdir -p "$T/src/a/lib"; tar -cJf "$T/one.tar.xz" -C "$T/src" a; mkdir -p "$T/src/n/bin"; cp "$T/src/a/bin/ncu" "$T/src/n/ncu"; cp "$T/src/a/bin/nsys" "$T/src/n/bin/nsys"; tar -cJf "$T/two.tar.xz" -C "$T/src" n
{ echo "x/one.tar.xz $(sha256sum < "$T/one.tar.xz" | cut -c1-64) 1000"; echo "nsight_compute/two.tar.xz $(sha256sum < "$T/two.tar.xz" | cut -c1-64) 1000"; echo "nsight_systems/two.tar.xz $(sha256sum < "$T/two.tar.xz" | cut -c1-64) 1000"; } > "$P/cuda-13.4.3-$ARCH.txt"
work() { mkdir -p "$T/$1/downloads/toolkit" "$T/$1/state" && cp "$T"/*.tar.xz "$T/$1/downloads/toolkit/"; }   # a work folder that has its downloads already
fetch() { env -i PATH="$PATH" HOME="$T/caller" https_proxy=http://127.0.0.1:9 http_proxy=http://127.0.0.1:9 CUDA_READY="${READY:-}" ONLY="${ONLY:-toolkit}" FLASHINFER="${FLASHINFER:-1}" timeout 60 bash "$P/fetch.sh" "$1" > "$T/out.txt" 2>&1; }

work w1; h=$(tree "$T/ready")
READY=$T/ready fetch "$T/w1"; ok "1a with CUDA_READY: ready" $?; [ "$(tree "$T/ready")" = "$h" ]; ok "1b the toolkit of the machine is unchanged" $?
fetch "$T/w1"; r=$?; [ $r != 0 ] && grep -q STOP "$T/out.txt"; ok "1c then without CUDA_READY: stops" $?; [ "$(tree "$T/ready")" = "$h" ]; ok "1d the toolkit of the machine is unchanged" $?
READY=$T/ready fetch "$T/w1"; ok "1e with CUDA_READY again: ready" $?; [ "$(tree "$T/ready")" = "$h" ]; ok "1f the toolkit of the machine is unchanged" $?

work w2; fetch "$T/w2"; r=$?; grep -qs 'from the archive' "$T/w2/cuda-13.4.3/bin/nvcc" && [ $r = 0 ] && [ ! -e "$T/w2/cuda-13.4.3.part" ]; ok "2a from the archives: ready" $?
h2=$(tree "$T/w2/cuda-13.4.3"); fetch "$T/w2"; r=$?; [ $r = 0 ] && [ "$(tree "$T/w2/cuda-13.4.3")" = "$h2" ]; ok "2b a second start changes nothing" $?
work w3; mkdir "$T/w3/cuda-13.4.3.part"; : > "$T/w3/cuda-13.4.3.part/made-by-fetch.sh"; echo half > "$T/w3/cuda-13.4.3.part/rest"; fetch "$T/w3"; r=$?; [ $r = 0 ] && [ ! -e "$T/w3/cuda-13.4.3/rest" ]; ok "2c after an interrupted start: ready, nothing left of it" $?

for m in none complete; do   # a folder with the right name that somebody else made; "complete" was the marker of the older script
  work w4$m; cp -a "$T/ready" "$T/w4$m/cuda-13.4.3"; [ $m = none ] || : > "$T/w4$m/cuda-13.4.3/$m"; h4=$(tree "$T/w4$m/cuda-13.4.3"); fetch "$T/w4$m"; r=$?
  [ $r != 0 ] && [ "$(tree "$T/w4$m/cuda-13.4.3")" = "$h4" ]; ok "3 a toolkit folder of somebody else (marker: $m): stops, unchanged" $?
done
stub() { mkdir -p "$T/$1/uv" && printf '#!/bin/sh\necho "$@" >> "%s/uv-calls"\n' "$T/$1" > "$T/$1/uv/uv"; chmod +x "$T/$1/uv/uv"; : > "$T/$1/state/uv.ok"; : > "$T/$1/uv-calls"; }   # a uv that only writes down how it is called
work w5; stub w5; mkdir -p "$T/w5/venv/bin"; ln -s /usr/bin/python3 "$T/w5/venv/bin/python"; h5=$(tree "$T/w5/venv")
ONLY=env fetch "$T/w5"; r=$?; [ $r != 0 ] && ! grep -q pip "$T/w5/uv-calls" && [ "$(tree "$T/w5/venv")" = "$h5" ]; ok "4a venv whose python is a link to the system's: stops, installs nothing" $?
: > "$T/w5/venv/made-by-fetch.sh"; ONLY=env fetch "$T/w5"; r=$?; [ $r != 0 ] && ! grep -q pip "$T/w5/uv-calls"; ok "4b the same with the marker, without uv's pyvenv.cfg: stops, installs nothing" $?
printf 'home = /usr/bin\n' > "$T/w5/venv/pyvenv.cfg"; ONLY=env fetch "$T/w5"; r=$?; [ $r != 0 ] && ! grep -q pip "$T/w5/uv-calls"; ok "4c an environment that uv did not make: stops, installs nothing" $?
work w51; stub w51; mkdir -p "$T/w51/venv-flashinfer/bin"; ln -s /usr/bin/python3 "$T/w51/venv-flashinfer/bin/python"; h51=$(tree "$T/w51/venv-flashinfer")
ONLY=flashinfer fetch "$T/w51"; r=$?; [ $r != 0 ] && ! grep -q pip "$T/w51/uv-calls" && [ "$(tree "$T/w51/venv-flashinfer")" = "$h51" ]; ok "4d FlashInfer: an environment of somebody else: stops, installs nothing" $?
FLASHINFER=0 ONLY="toolkit flashinfer" fetch "$T/w51"; r=$?; [ $r = 0 ] && ! grep -qE "^  flashinfer |(ready|FAILED): flashinfer" "$T/out.txt" && [ "$(tree "$T/w51/venv-flashinfer")" = "$h51" ]; ok "4e FLASHINFER=0: the item is left out, the rest is ready" $?
work w6; stub w6; mkdir "$T/w6/cudnn929"; echo x > "$T/w6/cudnn929/file"; h6=$(tree "$T/w6/cudnn929"); ONLY=cudnn929 fetch "$T/w6"; r=$?
[ $r != 0 ] && ! grep -q install "$T/w6/uv-calls" && [ "$(tree "$T/w6/cudnn929")" = "$h6" ]; ok "5 a cuDNN folder of somebody else: stops, installs nothing" $?
grep -q '^do_fa3' "$P/fetch.sh" && sed "s#^  repo https://github.com/Dao-AILab.*csrc/cutlass \&\& wait_uv#  wait_uv#" "$P/fetch.sh" > "$P/fetch-tools.sh" && ! cmp -s "$P/fetch.sh" "$P/fetch-tools.sh"; ok "5b a copy of fetch.sh without the repository of FlashAttention-3" $?
work w61; stub w61; mkdir "$T/w61/fa3-tools"; echo x > "$T/w61/fa3-tools/file"; h61=$(tree "$T/w61/fa3-tools"); mv "$P/fetch.sh" "$P/fetch-all.sh"; mv "$P/fetch-tools.sh" "$P/fetch.sh"; ONLY=fa3 fetch "$T/w61"; r=$?; mv "$P/fetch-all.sh" "$P/fetch.sh"
[ $r != 0 ] && ! grep -q install "$T/w61/uv-calls" && [ "$(tree "$T/w61/fa3-tools")" = "$h61" ]; ok "5c a folder fa3-tools of somebody else: stops, installs nothing" $?
. "$P/hopper.env"; HOPPER=hopper-${HOPPER_DEFAULT:0:12}
for i in rows:fkl-benchmarks fa3:flash-attention-3 hopper:$HOPPER cutlass:cutlass-v4.9.0 frontend:cudnn-frontend-v1.35.1 opencv:opencv pipelines:fkl-benchmarks-pipelines clusters:fkl-clusters; do
  d=${i#*:}; work w7; g="git -C $T/w7/$d -c user.name=x -c user.email=x@x"; git init -q "$T/w7/$d" && $g commit -q --allow-empty -m x; $g remote add origin "$T/none"; h7=$(tree "$T/w7/$d"); ONLY=${i%:*} fetch "$T/w7"; r=$?
  [ $r != 0 ] && [ "$(tree "$T/w7/$d")" = "$h7" ]; ok "6 a repository of somebody else ($d): stops, unchanged" $?; rm -rf "$T/w7"
done
# NPP goes into the toolkit: a stand-in archive with its hash in the copy of fetch.sh
mkdir -p "$T/src/p/include" "$T/src/p/lib"; echo npp > "$T/src/p/include/npp.h"; echo so > "$T/src/p/lib/libnppif.so"; echo a > "$T/src/p/lib/libnppif_static.a"; f=$(grep -m2 -oE 'libnpp-linux-[a-z0-9_]+-[0-9.]+-archive\.tar\.xz' "$P/fetch.sh" | sed -n "$([ $ARCH = x86_64 ] && echo 1 || echo 2)p")
tar -cJf "$T/$f" -C "$T/src" p; sed -i "s/NPP_SHA=[0-9a-f]\{64\}/NPP_SHA=$(sha256sum < "$T/$f" | cut -c1-64)/" "$P/fetch.sh"
npp() { mkdir -p "$T/$1/downloads" && cp "$T/$f" "$T/$1/downloads/"; }; there() { [ "$(cat "$1/include/npp.h" "$1/lib/libnppif.so" 2> /dev/null | tr '\n' ' ')" = "npp so " ] && [ -s "$1/npp-complete" ] && [ ! -e "$1/lib/libnppif_static.a" ]; }
work n1; npp n1; ONLY="toolkit npp" fetch "$T/n1"; r=$?; [ $r = 0 ] && there "$T/n1/cuda-13.4.3"; ok "10a NPP into our own toolkit: ready" $?
rm "$T/n1/cuda-13.4.3/npp-complete"; echo ha > "$T/n1/cuda-13.4.3/lib/libnppif.so"; ONLY=npp fetch "$T/n1"; r=$?; [ $r = 0 ] && there "$T/n1/cuda-13.4.3"; ok "10b NPP after an interrupted unpacking: ready, the half file is replaced" $?
work n2; npp n2; READY=$T/ready ONLY="toolkit npp" fetch "$T/n2"; r=$?; [ $r != 0 ] && [ "$(tree "$T/ready")" = "$h" ]; ok "10c NPP with CUDA_READY, a toolkit without it: not ready, the toolkit of the machine is unchanged" $?
work n3; npp n3; cp -a "$T/ready" "$T/n3/cuda-13.4.3"; h3=$(tree "$T/n3/cuda-13.4.3"); ONLY=npp fetch "$T/n3"; r=$?; [ $r != 0 ] && [ "$(tree "$T/n3/cuda-13.4.3")" = "$h3" ]; ok "10d NPP, a toolkit folder of somebody else: stops, unchanged" $?
for n in cuda-13.4.3 cuda-13.4.3.part uv uv-cache python venv venv-flashinfer flashinfer flash-attention-3 fa3-tools $HOPPER cudnn929 fkl-benchmarks cutlass-v4.9.0 cudnn-frontend-v1.35.1 opencv opencv_contrib fkl-benchmarks-pipelines fkl-clusters downloads downloads/toolkit downloads/opencv downloads/one.tar.xz state home tmp logs versions.txt; do
  w=$T/w8-${n//\//-}; mkdir -p "$w" "$T/target"; [ ! -e "$T/target/keep" ] && echo keep > "$T/target/keep"; mkdir -p "$(dirname "$w/$n")"; ln -s "$T/target" "$w/$n"; h8=$(tree "$T/target"); ONLY="toolkit uv env flashinfer fa3 hopper cudnn929 rows cutlass frontend npp opencv pipelines clusters" fetch "$w"; r=$?
  [ $r != 0 ] && grep -q "^STOP: $w/$n is a link" "$T/out.txt" && [ "$(tree "$T/target")" = "$h8" ]; ok "7 $n is a link: stops before the first item, target unchanged" $?
done
ln -s "$T/target" "$T/w2/records"; h9=$(tree "$T/target"); env -i PATH="$PATH" HOME="$T/caller" bash "$P/run.sh" "$T/w2" machine > "$T/out.txt" 2>&1; r=$?; [ $r != 0 ] && grep -q '^STOP: .*records is a link' "$T/out.txt" && [ "$(tree "$T/target")" = "$h9" ]; ok "8 run.sh: records is a link: stops, target unchanged" $?
fetch "$T/w 11"; r=$?; [ $r != 0 ] && grep -q '^STOP: .*white space' "$T/out.txt" && [ -z "$(ls -A "$T/w 11")" ]; ok "11a fetch.sh, a space in the path of the work folder: stops, writes nothing" $?
env -i PATH="$PATH" HOME="$T/caller" bash "$P/run.sh" "$T/w 11" machine > "$T/out.txt" 2>&1; r=$?; [ $r != 0 ] && grep -q '^STOP: .*white space' "$T/out.txt" && [ -z "$(ls -A "$T/w 11")" ]; ok "11b run.sh, the same: stops, writes nothing" $?
[ ! -e "$T/caller" ]; ok "9 nothing in the home folder of the caller" $?
echo "$pass passed, $fail failed"; [ $fail = 0 ]
