#!/usr/bin/env python3
"""Compares a zip from the page (or test/full_node.mjs) with a disc folder made by tools/ps2_disc_toolkit, byte for byte.

  python installer/test/check_zip.py <hctp-nx.zip> <extracted disc folder>

Game data: never share the zip."""
import pathlib
import sys
import zipfile

ROOT = 'switch/HCTP/'
RELEASE = pathlib.Path(__file__).resolve().parent.parent / 'release'


def same(a, b):
    while True:
        x, y = a.read(4 << 20), b.read(4 << 20)
        if x != y:
            return False
        if not x:
            return True


disc = pathlib.Path(sys.argv[2])
want = {ROOT + 'disc/' + p.relative_to(disc).as_posix(): p for p in disc.rglob('*') if p.is_file()}
want.update({ROOT + n: RELEASE / n for n in ('HCTP.nro', 'launch.txt', 'LICENSES.txt')})
with zipfile.ZipFile(sys.argv[1]) as z:
    have = {i.filename for i in z.infolist()}
    # reading a member to its end also checks its CRC-32
    bad = [n for n in sorted(have & set(want)) if not same(z.open(n), want[n].open('rb'))]
    biggest = max(i.file_size for i in z.infolist())
print(f'{len(have)} files in the zip, {len(want)} wanted; missing {sorted(set(want) - have)}, extra {sorted(have - set(want))}, different {bad}; '
      f'biggest {biggest / 2**20:.0f} MB')
sys.exit(1 if have != set(want) or bad else 0)
