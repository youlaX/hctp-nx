#!/bin/bash
# clang_rt.sh: the busiest engine files (none of them with thread_local, whose access differs from GCC's here) for the Switch with clang and the profile
cd "$(dirname "$0")/.." || exit 1; W=$(cygpath -m "$PWD"); export W; mkdir -p build/clang-rt; rm -f build/clang-rt/*.fail
export TMP="$PWD/build/tmp" TEMP="$PWD/build/tmp" TMPDIR="$PWD/build/tmp"
one() { f="$1"; n=$(echo "${f#runtime/src/}" | tr / _); o="build/clang-rt/${n%.cpp}.o"
  bash build/clangsw.sh "$o" "$f" -w -g "-I$W/runtime/src/gs/gpu/vk/include" "-I$W/runtime/src/gs/gpu/deko" "-fprofile-instr-use=$W/build/profile/hctp.profdata" > "$o.log" 2>&1 || { rm -f "$o"; touch "$o.fail"; echo "failed $f"; }; }
export -f one
{ ls runtime/src/iop/*.cpp runtime/src/ipu/*.cpp; for f in vif dmac hw memory dispatch cop kernel part vu_micro; do echo runtime/src/$f.cpp; done; } | grep -v -F "$(grep -ln thread_local -r runtime/src)" > build/clang-rt/list.txt
# files that read thread_local variables of others go through clangsw_tls.sh afterwards: dmac hw iop/kernel iop/spu2 ipu/ipu part vif (and generated vu1_000, vu1_001)
xargs -P 6 -I{} bash -c 'one "{}"' < build/clang-rt/list.txt; ls build/clang-rt/*.o | wc -l; wc -l < build/clang-rt/list.txt
