#!/bin/bash
# film_motion_test.sh: builds and runs tests/film_motion.cpp with the PC build's game code (build it first)
cd "$(dirname "$0")/.." || exit 1; W=$(cygpath -m "$PWD"); P="$W/tools/portable/llvm-mingw/bin"; G=build/native-HCTP; mkdir -p build/film
# the libraries of the game's program, from its build file (paths there are relative to build/native-HCTP)
LIBS=$(sed -n '/^build ps2run.exe/,/^$/s/^ *LINK_LIBRARIES = //p' $G/build.ninja | sed 's/\$:/:/g')
cd $G && eval "\"$P/clang++.exe\" -std=gnu++20 -O2 -mavx2 -ffp-contract=off \"-I$W/runtime/include\" -w -static-libgcc -static-libstdc++ -Wl,--stack,16777216 \"$W/tests/film_motion.cpp\" $(echo "$LIBS" | sed 's/\$ /\\ /g') -o film_motion.exe" && ./film_motion.exe
