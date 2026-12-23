#!/bin/bash
# update.sh (from the ps22switch folder, in devkitPro's shell): after a change, compiles the changed game units and engine files with clang,
# puts them in the place of GCC's objects and builds the .nro. The author, the icon and the version: SWITCH_AUTHOR, SWITCH_ICON (256 x 256 JPEG), SWITCH_VERSION.
W=$(cygpath -m "$PWD"); export W; B=build/switch-deko/CMakeFiles; export TMP="$PWD/build/tmp" TEMP="$PWD/build/tmp" TMPDIR="$PWD/build/tmp"
bash build/clang_all.sh || exit 1
for o in build/clang-rt/*.o; do
  n=$(basename $o .o); f=runtime/src/$n.cpp; [ -f $f ] || f=runtime/src/${n/_//}.cpp
  [ $o -nt $f ] && continue
  s=clangsw.sh; case $n in dmac|hw|iop_kernel|iop_spu2|ipu_ipu|part|vif) s=clangsw_tls.sh;; esac
  echo "engine file $f ($s)"
  bash build/$s $o $f -w -g "-I$W/runtime/src/gs/gpu/vk/include" "-I$W/runtime/src/gs/gpu/deko" "-fprofile-instr-use=$W/build/profile/hctp.profdata" > $o.log 2>&1 || { cat $o.log; exit 1; }
done
for o in build/clang-units/*.o; do t=$B/ps2game.dir/generated/HCTP/$(basename $o); cmp -s $o $t || { cp $o $t; echo "placed $t"; }; touch $t; done
for o in build/clang-rt/*.o; do n=$(basename $o .o); t=$B/ps2runtime.dir/runtime/src/$n.o; [ -f $t ] || t=$B/ps2runtime.dir/runtime/src/${n/_//}.o; cmp -s $o $t || { cp $o $t; echo "placed $t"; }; touch $t; done
. build/switch_env.sh; make -C build/switch-deko -j4 ps2run_nro 2>&1 | grep -E "error|Error|undefined|Building|Linking|Built"
bad=0  # a source newer than its object makes make use GCC again: every clang object must still be there
for o in build/clang-units/*.o; do cmp -s $o $B/ps2game.dir/generated/HCTP/$(basename $o) || { bad=1; echo "not clang's: $o"; }; done
for o in build/clang-rt/*.o; do n=$(basename $o .o); t=$B/ps2runtime.dir/runtime/src/$n.o; [ -f $t ] || t=$B/ps2runtime.dir/runtime/src/${n/_//}.o; cmp -s $o $t || { bad=1; echo "not clang's: $o"; }; done
[ $bad = 0 ] && echo "clang objects in place: $(ls build/clang-units/*.o | wc -l) game, $(ls build/clang-rt/*.o | wc -l) engine" || exit 1
[ build/switch-deko/ps2run.elf -nt runtime/src/part.cpp ] || exit 1
D=/opt/devkitpro; N=build/switch-deko/ps2run
$D/tools/bin/nacptool.exe --create "SmackDown HCTP" "${SWITCH_AUTHOR:-ps22switch}" "${SWITCH_VERSION:-2.0.0}" $N.nacp && $D/tools/bin/elf2nro.exe $N.elf $N.nro --icon="${SWITCH_ICON:-$D/libnx/default_icon.jpg}" --nacp=$N.nacp && ls -la $N.nro
