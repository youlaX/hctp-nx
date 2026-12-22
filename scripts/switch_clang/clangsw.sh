#!/bin/bash
# clangsw.sh out.o in.cpp [extra flags]: a game unit for the Switch with clang and the profile recorded on the PC
R="$(cd "$(dirname "$0")/.." && pwd)"; W="$(cygpath -m "$R")"; out="$1"; in="$2"; shift 2
exec "$R/tools/portable/llvm-mingw/bin/clang++.exe" --no-default-config --target=aarch64-none-elf -mcpu=cortex-a57+crypto -mno-outline-atomics -fPIE -O3 -DNDEBUG -std=gnu++20 -ffp-contract=off \
 -ffunction-sections -fdata-sections -fno-ident -D__SWITCH__ -D_GNU_SOURCE -DPS2_DEKO3D -DPS2_DEKO3D_RENDER -DPS2_GPU -DPS2_VULKAN -nostdinc++ -isystem C:/devkitPro/devkitA64/aarch64-none-elf/include/c++/16.1.0 -isystem C:/devkitPro/devkitA64/aarch64-none-elf/include/c++/16.1.0/aarch64-none-elf -isystem C:/devkitPro/devkitA64/aarch64-none-elf/include/c++/16.1.0/backward \
 -isystem C:/devkitPro/devkitA64/aarch64-none-elf/include -I"$W/runtime/src" -I"$W/runtime/include" -isystem C:/devkitPro/libnx/include "$@" -c "$in" -o "$out"
