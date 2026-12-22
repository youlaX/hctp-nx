#!/bin/bash
# film_convert_test.sh: the Switch's side of the video code on the PC (tests/neon_shim.hpp): the colour conversion and the block transform
cd "$(dirname "$0")/.." || exit 1; W=$(cygpath -m "$PWD"); P="$W/tools/portable/llvm-mingw/bin"; mkdir -p build/film
F="-std=gnu++20 -O2 -mavx2 -ffp-contract=off -DPS2_NEON_SHIM -w -static"
"$P/clang++.exe" $F "-I$W/runtime/include" "-I$W/runtime/src" "-I$W/tests" tests/idct_exact.cpp runtime/src/ipu/idct.cpp -o build/film/idct_neon.exe && build/film/idct_neon.exe ${1:-1000000} || exit 1
"$P/clang++.exe" $F "-I$W/runtime/include" "-I$W/runtime/src" "-I$W/tests" tests/film_convert.cpp -o build/film/film_convert.exe && build/film/film_convert.exe
# a copy of the PC program whose video chip is the Switch's side: build/film/ps2run_neon.exe
D=$(ls -d build/runtime-native-* | head -1); N="$W/tools/portable/ninja/ninja.exe"
for f in ipu idct; do
  C=$("$N" -C $D -t commands ps2runtime | grep -m1 "ipu[/\\\\]$f.cpp.obj -c") || exit 1
  (cd $D && eval "$(echo "$C" | sed 's/\\/\//g; s/ -MD.*-MF [^ ]*//; s/ -o [^ ]* / /') -w -DPS2_NEON_SHIM \"-I$W/tests\" -o \"$W/build/film/$f.neon.o\"") || exit 1
done
