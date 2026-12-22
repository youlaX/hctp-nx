#!/bin/bash
# clang_all.sh: every generated unit of the game for the Switch, with clang and the recorded profile, into build/clang-units/libps2game.a
cd "$(dirname "$0")/.." || exit 1; W=$(cygpath -m "$PWD"); export W; mkdir -p build/clang-units; rm -f build/clang-units/*.fail
export TMP="$PWD/build/tmp" TEMP="$PWD/build/tmp" TMPDIR="$PWD/build/tmp"; mkdir -p build/tmp
one() { f="$1"; o="build/clang-units/$(basename "${f%.cpp}").o"; [ "$o" -nt "$f" ] && [ "$o" -nt build/profile/hctp.profdata ] && exit 0
  bash build/clangsw.sh "$o" "$f" -w "-I$W/generated/HCTP" "-fprofile-instr-use=$W/build/profile/hctp.profdata" > "$o.log" 2>&1 || { rm -f "$o"; touch "$o.fail"; }; }
export -f one; ls -S generated/HCTP/*.cpp | xargs -P 10 -I{} bash -c 'one "{}"'
n=$(ls generated/HCTP/*.cpp | wc -l); m=$(ls build/clang-units/*.o | grep -v "/t.o" | wc -l); echo "$m of $n made, failed: $(ls build/clang-units/*.fail 2>/dev/null | wc -l)"
[ "$n" = "$m" ]
