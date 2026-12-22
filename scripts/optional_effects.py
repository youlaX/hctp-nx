"""Makes some of a game's drawing functions optional: python scripts/optional_effects.py generated/HCTP
Run it after eerecomp has written the units (running it twice changes nothing). Each function listed here returns at once when its
bit is set in ps2::g_skip_effects, which PS2_SKIP_EFFECTS=crowd,flares,... sets at start. Without that setting nothing changes."""
import glob, re, sys

BITS = {'crowd': 1, 'flares': 2, 'flashes': 4, 'particles': 8, 'stageshadow': 16, 'titantron': 32, 'blur': 64, 'shadows': 128}
HCTP = {  # SLES_520.36, names from the game's own symbol table
    0x215710: 'crowd',        # C3DAudience::Draw
    0x2280F0: 'flares',       # CGmLensFlare::MyDrawAlpha
    0x2288F0: 'flares',       # CGmLensFlare::SynchCallBack (reads the depth buffer back)
    0x22B130: 'flashes',      # CFlash::Draw
    0x22B900: 'flashes',      # CFlash::SynchCallBack (reads the depth buffer back)
    0x1FFA80: 'flashes',      # CNormalFlash::Draw
    0x194AB0: 'particles',    # CGmParticleDrawManager::DrawParticle
    0x222F30: 'stageshadow',  # CStageShadow::Draw
    0x230770: 'titantron',    # CTitan::Draw
    0x2020E0: 'blur',         # CFakeBlurControl::Draw
    0x1BA210: 'shadows',      # CCharDrawShadow::Draw
}

units = {p: open(p, encoding='utf-8', newline='').read() for p in glob.glob(sys.argv[1] + '/unit_*.cpp')}
for address, name in HCTP.items():
    head = re.compile(r'(?m)^(?:static )?void f_%08X\(Cpu &c[^\n]*\{\r?\n' % address)
    for path, text in units.items():
        m = head.search(text)
        if not m and '\nL_%08X:' % address not in text: continue
        label = text.index('L_%08X:' % address, m.end() if m else 0)
        at = text.index('\n', label) + 1
        line = '    if (ps2::g_skip_effects & %du) [[unlikely]] { c.pc = c.r[31].w[0]; return; }  // optional: %s\n' % (BITS[name], name)
        if not text.startswith('    if (ps2::g_skip_effects', at): units[path] = text[:at] + line + text[at:]
        print('%08X %-12s %s' % (address, name, path))
        break
    else: sys.exit('no function at %08X' % address)
# C3DAudience::FrustumTestSphere marks every spectator hidden and takes the mark off those the camera sees: with "halfcrowd" every
# second one (r7 counts them) keeps it, so the game neither moves nor draws them
for path, text in units.items():
    at = text.find('\nL_00214264:')
    if at < 0: continue
    end = text.index('c.r[6].d[0] = c.r[6].d[0] << 33;', at)
    end = text.rindex('\n', 0, text.rindex('set32(c.r[6]', 0, end)) + 1
    if 'g_skip_effects' not in text[at:end]:
        units[path] = text[:end] + '    if ((ps2::g_skip_effects & 256u) && (c.r[7].w[0] & 1u)) goto L_00214340;  // optional: halfcrowd\n' + text[end:]
    print('00214264 halfcrowd    ' + path)
    break
else: sys.exit('no crowd loop')
DECLARE = 'namespace ps2 { extern std::uint32_t g_skip_effects; }\n'
for path, text in units.items():
    if 'ps2::g_skip_effects &' in text and DECLARE not in text: text = text.replace('#include "units.hpp"\n', '#include "units.hpp"\n\n' + DECLARE, 1)
    if text != open(path, encoding='utf-8', newline='').read(): open(path, 'w', encoding='utf-8', newline='').write(text)
