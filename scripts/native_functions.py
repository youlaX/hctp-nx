"""Puts the hand-written loops of runtime/include/ps2/native_loops.hpp into a game's units: python scripts/native_functions.py generated/HCTP
Run it after eerecomp has written the units (running it twice changes nothing). PS2_EE_NATIVE=0 turns the loops off at run time."""
import glob, sys

HCTP = {  # SLES_520.36: the label a loop turns at, and the step in front of its turn
    0x00162870: 'find_pair(c)',
    0x00124D44: 'copy32(c)',
    0x00124DAC: 'copy_bytes(c)',
    0x001415D0: 'copy_to_end<16u>(c)',
    0x00141614: 'copy_to_end<4u>(c)',
    0x00141644: 'copy_to_end<1u>(c)',
    0x003E30C8: 'start_code<false>(c)',
    0x003E31D0: 'start_code<true>(c)',
}
# whole functions: true = done, back to the caller
b = lambda v: 'true' if v else 'false'
WHOLE = {0x00106248: 'finish_block<true>(c)', 0x001062A8: 'finish_block<false>(c)'}
for k, (luma, chroma) in enumerate(((0x00105558, 0x001055D0), (0x00105668, 0x00105720), (0x001057F0, 0x001058A0), (0x00105958, 0x00105A50),
                                    (0x00105B50, 0x00105BF0), (0x00105CA0, 0x00105D80), (0x00105E68, 0x00105F40), (0x00106010, 0x00106130))):
    for address, wide in ((luma, False), (chroma, True)): WHOLE[address] = 'motion<%s, %s, %s, %s>(c)' % (b(wide), b(k & 4), b(k & 2), b(k & 1))
HCTP.update(WHOLE)
# loops that may hand over to another thread at their turn: true = come back there
TURN = {0x00106B20: 'film_strip(c)'}
HCTP.update(TURN)
INCLUDE = '#include <ps2/native_loops.hpp>\n'
units = {p: open(p, encoding='utf-8', newline='').read() for p in glob.glob(sys.argv[1] + '/unit_*.cpp')}
for address, call in HCTP.items():
    label = '\nL_%08X:' % address
    found = [p for p, t in units.items() if label in t]
    if len(found) != 1: sys.exit('%08X is in %d units' % (address, len(found)))
    text = units[found[0]]
    at = text.index('\n', text.index(label) + 1) + 1
    line = '    ps2::native::%s;\n' % call
    if address in WHOLE: line = '    if (ps2::native::%s) { c.pc = c.r[31].w[0]; return; }\n' % call
    if address in TURN: line = '    if (ps2::native::%s) { c.pc = 0x%08Xu | kUnwind; return; }\n' % (call, address)
    if not text.startswith(line, at): text = text[:at] + line + text[at:]
    if INCLUDE not in text: text = text.replace('#include "units.hpp"\n', '#include "units.hpp"\n' + INCLUDE, 1)
    assert INCLUDE in text
    units[found[0]] = text
    print('%08X %-24s %s' % (address, call, found[0]))
for path, text in units.items():
    if text != open(path, encoding='utf-8', newline='').read(): open(path, 'w', encoding='utf-8', newline='').write(text)
