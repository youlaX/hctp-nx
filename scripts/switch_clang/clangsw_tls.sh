#!/bin/bash
# clangsw_tls.sh out.o in.cpp [flags]: as clangsw.sh, for files that read thread_local variables. clang finds the thread's block in
# tpidr_el0; libnx keeps it at tpidrro_el0 + 504 (its __aarch64_read_tp). The variables' offsets in the block are the same for both.
R="$(cd "$(dirname "$0")/.." && pwd)"; out="$1"; in="$2"; shift 2
bash "$R/build/clangsw.sh" "$out.s" "$in" -S -ftls-model=local-exec "$@" || exit 1
sed -i -E 's/^([[:space:]]+)mrs[[:space:]]+(x[0-9]+), TPIDR_EL0/\1mrs\t\2, TPIDRRO_EL0\n\1ldr\t\2, [\2, #504]/' "$out.s"
grep -qiE "tpidr_el0|tlsdesc" "$out.s" && { echo "a thread_local access is left in $in"; exit 1; }
"$R/tools/portable/llvm-mingw/bin/clang++.exe" --no-default-config --target=aarch64-none-elf -mcpu=cortex-a57+crypto -c "$out.s" -o "$out" && rm -f "$out.s"
