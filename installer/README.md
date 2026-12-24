# hctp-nx web installer

The page: **https://youlax.github.io/hctp-nx/**

It makes the Switch package from **your own copy** of the game, in your browser. Nothing is uploaded, and no files from the game's disc are
in this repository.

## What you need

- Your PlayStation 2 disc of *WWE SmackDown! Here Comes the Pain*, the **European version (SLES-52036)**, as an `.iso`.
- Chrome or Edge on a computer, with about 3.5 GB free for the download and as much again to extract it.
- A Switch that runs homebrew (Atmosphère), with 3.5 GB free on the SD card.

The page explains the three steps. It checks the disc before it starts, and compares every file with the original while it copies.

## A new version (developers)

```bash
python installer/tools/make_release.py --nro build/switch-deko/ps2run.nro --disc <extracted disc folder> --version 1.3
node installer/test/full_node.mjs <disc.iso> build/installer-test/node.zip
python installer/test/check_zip.py build/installer-test/node.zip <extracted disc folder>
```

A push to `main` that changes `installer/` publishes the page (`.github/workflows/installer-pages.yml`). A pushed tag `v1.3` makes the GitHub
release with `HCTP.nro` (`.github/workflows/release.yml`); its text is `installer/release/notes/v1.3.md`.

Credits and licences: [NOTICES.md](NOTICES.md).
