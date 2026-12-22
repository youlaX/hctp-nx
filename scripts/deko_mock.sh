#!/bin/bash
# deko_mock.sh: the PC program with the Switch's renderer code on the stand-in library (tests/deko_mock), as build/mock/ps2run.exe.
# Needs the ordinary PC build (build/native-HCTP and its runtime) and deko3d.h, deko3d.hpp in build/mock/inc. It draws nothing:
# run a replay with PS2_DEKO_NATIVE=1 and =0 and DEKO_MOCK_OUT=<file>, and compare the two files.
cd "$(dirname "$0")/.." || exit 1; W=$(cygpath -m "$PWD"); P="$W/tools/portable/llvm-mingw/bin"; M=build/mock; RT=build/runtime-native-4126883612; G=build/native-HCTP; mkdir -p $M/o
D="$W/runtime/src/gs/gpu"
F=(-DPS2_GPU -DPS2_VULKAN -DPS2_DEKO3D -DPS2_DEKO3D_RENDER -DPS2_DEKO_MOCK "-I$W/recomp" "-I$W/runtime/include" "-I$D/vk/include" "-I$D/vk" "-I$D/deko" "-I$W/tests/deko_mock" "-I$W/build/mock/inc" -mavx2 -ffp-contract=off -O2 -DNDEBUG -std=gnu++20 -w)
pids=(); for f in "$D"/{gpu,hwcache,hwdraw,deko/wgpu_deko,deko/deko_gpu,deko/dksh_table}.cpp "$W/tests/deko_mock/deko_mock.cpp"; do
  o="$M/o/$(basename "${f%.cpp}").o"; [ "$o" -nt "$f" ] && [ "$o" -nt "$D/deko/deko_frame.hpp" ] && continue
  "$P/clang++.exe" "${F[@]}" -c "$f" -o "$o" & pids+=($!); done
for p in "${pids[@]}"; do wait $p || exit 1; done
cp $RT/libps2runtime.a $M/rt.a; "$P/llvm-ar.exe" d $M/rt.a gpu.cpp.obj hwcache.cpp.obj hwdraw.cpp.obj
"$P/clang++.exe" -O2 -mwindows -static-libgcc -static-libstdc++ -Wl,--stack,16777216 $G/CMakeFiles/ps2run.dir/host/*.obj $M/o/*.o -o $M/ps2run.exe $G/libps2game.a $M/rt.a $M/o/*.o third_party/sdl2/lib/libSDL2.dll.a \
  -Wl,--allow-multiple-definition -lwinmm -lsynchronization -lws2_32 -luserenv -lntdll -lpthread -lm -lkernel32 -luser32 -lgdi32 -lwinspool -lshell32 -lole32 -loleaut32 -luuid -lcomdlg32 -ladvapi32 && cp $G/*.dll $M/ 2>/dev/null; ls -la $M/ps2run.exe
