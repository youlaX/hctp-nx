#!/usr/bin/env python3
"""Fills installer/release/ for a new version of the game program.

  python installer/tools/make_release.py --nro build/switch-deko/ps2run.nro --disc <extracted disc folder> --version 1.0.0

--disc is the folder tools/ps2_disc_toolkit makes from the disc image (disc_manifest.tsv, disc_meta.bin, layer0/...). Only the list
of its files (names, places, sizes, CRC-32) goes into the release, so the page can tell a good copy of the disc from a bad one: no
file of the game itself does. launch.txt and LICENSES.txt are kept as they are in release/.
"""
import argparse
import hashlib
import json
import pathlib
import shutil
import zlib

BOOT = 'SLES_520.36'
RELEASE = pathlib.Path(__file__).resolve().parent.parent / 'release'
FILES = [('HCTP.nro', 'HCTP.nro'), ('launch.txt', 'launch.txt'), ('LICENSES.txt', 'LICENSES.txt'),
         ('disc_manifest.tsv', 'disc/disc_manifest.tsv'), ('disc_info.json', 'disc/disc_info.json')]


def crc32(path):
    crc = 0
    with open(path, 'rb') as f:
        while piece := f.read(4 << 20):
            crc = zlib.crc32(piece, crc)
    return crc


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nro', required=True, type=pathlib.Path)
    parser.add_argument('--disc', required=True, type=pathlib.Path)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    if args.nro.read_bytes()[16:20] != b'NRO0':
        parser.error(f'{args.nro} is not an .nro')
    shutil.copyfile(args.nro, RELEASE / 'HCTP.nro')
    for name in ('disc_manifest.tsv', 'disc_info.json'):
        shutil.copyfile(args.disc / name, RELEASE / name)
    sums = {'disc_meta.bin': crc32(args.disc / 'disc_meta.bin')}
    for line in (RELEASE / 'disc_manifest.tsv').read_text(encoding='utf-8').splitlines():
        field = line.split('\t')
        if field[0] == 'FILE':
            sums[field[4]] = crc32(args.disc / field[5])
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        'version': args.version,
        'edition': 'PlayStation 2, Europe',
        'disc_id': 'SLES-52036',
        'boot': BOOT,
        'boot_sha256': sha(args.disc / 'layer0' / BOOT),
        'release': [{'name': name, 'to': to, 'sha256': sha(RELEASE / name)} for name, to in FILES],
        'crc32': sums,
    }
    (RELEASE / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8', newline='\n')
    print(f'release {args.version}: {len(sums)} disc files, {len(FILES)} release files')


if __name__ == '__main__':
    main()
