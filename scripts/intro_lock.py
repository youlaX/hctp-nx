"""Lets the wrestlers' entrances draw every second picture only: python scripts/intro_lock.py generated/HCTP
Run it after eerecomp and optional_effects.py (running it twice changes nothing). The game's step is two halves,
CObjControl::AllAction moves everything and then draws everything, and CRender::Synch hands the picture over and waits for the screen.
Every second step of an entrance leaves out the drawing of the big objects (wrestlers, arena, crowd, screen: ps2::intro::leave_out,
runtime/src/part.cpp, PS2_INTRO_FPS=25). All else runs as always, the fades too, which move on inside their Draw; the runtime keeps the
last full picture on the screen. So the game and its sound keep their speed. Without the setting nothing changes."""
import glob, re, sys

DECLARE = 'namespace ps2::intro { void seen(unsigned what); void step(); bool leave_out(std::uint32_t draw); void drawn(); void swapped(); }\n'
HOOKS = [  # SLES_520.36: label, line put right behind it
    (0x2A9910, '    ps2::intro::seen(0);  // CSd5EventSequence::ActionEvent'),
    (0x2CFA00, '    ps2::intro::seen(1);  // CSpriteCtrlEntr2D::Action (the name plates)'),
    (0x2B5720, '    ps2::intro::seen(2);  // CEventStageMovie::Action'),
    (0x13DE58, '    ps2::intro::step();  // CObjControl::AllAction, before the drawing'),
    (0x13DF7C, '    if (const std::uint32_t o = ld32(c.r[17].w[0]); o != ~0u && ps2::intro::leave_out(ld32(ld32(o) + 12u))) [[unlikely]] goto L_0013DFA8;  // CObjControl::Draws, before each object'),
    (0x13DE80, '    ps2::intro::drawn();  // CObjControl::AllAction, after the drawing'),
    (0x14DD98, '    ps2::intro::swapped();  // CRender::Synch, behind yGsSyncV: the picture of the step before goes to the screen'),
]
units = {p: open(p, encoding='utf-8', newline='').read() for p in glob.glob(sys.argv[1] + '/unit_*.cpp')}
changed = set()
for address, line in HOOKS:
    for path, text in units.items():
        at = text.find('\nL_%08X:' % address)
        if at < 0: continue
        nl = '\r\n' if '\r\n' in text else '\n'
        at = text.index('\n', at + 1) + 1
        if not text.startswith(line, at): units[path] = text[:at] + line + nl + text[at:]; changed.add(path)
        print('%08X %s' % (address, path))
        break
    else: sys.exit('no label %08X' % address)
for path in changed:
    text = units[path]
    if DECLARE not in text: text = re.sub(r'#include "units.hpp"\r?\n', lambda m: m[0] + '\n' + DECLARE, text, count=1)
    if DECLARE not in text: sys.exit('no include line in ' + path)
    open(path, 'w', encoding='utf-8', newline='').write(text)
