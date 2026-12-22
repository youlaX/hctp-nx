<h1 align=center>hctp-nx</h1>

<p align=center><i>WWE SmackDown! Here Comes the Pain</i> (PlayStation 2, Europe) on the Nintendo Switch, by <b>youla</b>.</p>

The game's own program, translated ahead of time into native Switch code, with a renderer that draws straight through deko3d, the
Switch's own graphics library. Built on [ps22switch](https://github.com/DevCrashDay/ps22switch).

## Install

The web installer makes the Switch package from your own copy of the game, in your browser:
**https://youlax.github.io/hctp-nx/** (its files are in [installer/](installer/)).

You need the **European disc (SLES-52036)** as an `.iso`, and a Switch that runs homebrew. Other versions of the game do not work.

> [!NOTE]
> This repository holds **no files from the game's disc**. You need your own copy of the game.

## How it plays

- Full speed in matches (50 pictures a second, the European game's own speed) with the console's normal processor and memory clocks. The
  graphics chip is set to 460.8 MHz, Nintendo's own top speed in handheld mode.
- The wrestlers' entrances are locked to 25 pictures a second; the game and its sound stay at full speed.
- The picture is stretched over the whole screen, and every line the game draws is shown.
- The 3D crowd has every second person, to save time.

Each of these is a line in `launch.txt` next to the game, with a short explanation.

Known fault: a see-through grey rectangle can show on the ring mat.

## Building

The tools and the way to build are ps22switch's: [docs/ps22switch.md](docs/ps22switch.md). For this game, after `eerecomp`:

```bash
python scripts/native_functions.py generated/HCTP   # the hand-written routines (film decoder and others)
python scripts/intro_lock.py generated/HCTP         # the entrances' 25 pictures a second
bash scripts/switch_clang/update.sh                 # the Switch program, with the recorded profile
```

Notes on what was done and measured: [docs/deko3d-notes.md](docs/deko3d-notes.md), [docs/ee-codegen.md](docs/ee-codegen.md),
[docs/vu1-hotspots.md](docs/vu1-hotspots.md).

## Credits

- **[DevCrashDay](https://github.com/DevCrashDay/ps22switch)**: ps22switch, the base of this port.
- **[exoteric33](https://github.com/exoteric33/ps2-native-recomp)** and **[Samir Nuri](https://github.com/snuri00/ps2-web-recomp)**:
  ps2-native-recomp and ps2-web-recomp, which ps22switch is built on.
- **[ChanseyIsTheBest](https://github.com/ChanseyIsTheBest/renut_nx_ultimate_installer)** and
  **[StevensND](https://github.com/StevensND/nfsmw-nx-installer)**: the web installer this one is made from.
- **[Play!](https://github.com/jpd002/Play-)** by Jean-Philip Desjardins: the film decoder's code tables.
- **[deko3d](https://github.com/devkitPro/deko3d)** and [uam](https://github.com/devkitPro/uam) by fincs, [devkitPro](https://devkitpro.org)
  and [libnx](https://github.com/switchbrew/libnx), [SDL](https://libsdl.org), [Mesa](https://mesa3d.org).

## Legal

*WWE SmackDown! Here Comes the Pain* is a trademark of its owners. No affiliation with WWE, THQ, Yuke's, Sony or Nintendo. You must
provide your own legally obtained copy of the game. Homebrew needs custom firmware, which is against Nintendo's terms and can get a
console banned: your call.

The source code is under the [MIT License](LICENSE); `installer/` is under the [GPL-3.0](installer/LICENSE).
