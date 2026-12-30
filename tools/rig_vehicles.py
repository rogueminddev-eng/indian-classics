"""What rig.py has to know about each vehicle. Everything else is measured from the model.

Coordinates are the models' own: x forward, y to the vehicle's left, z up, metres.

lens(name, object, **part)      the unlit part you see in daylight; becomes the node and material Lamp_<name>
lamp(name, *sources, ...)       one lamp function; becomes the hidden node and material Lamp_<name>_On
    sources   object names, or part(object, ...) to take only some faces of an object
    kind      what it does and what it looks like when lit, a key of rig.KINDS
    lens      the daylight part(s) it sits on, when that is not a lens of the same name
A part can be cut by material (mat), by box (x=, y=, z= pairs), by facing (face=direction) or to a ring (ring=(inner, outer)).
{s} in a name stands for L and R; y ranges are mirrored for R.

tech is 'filament' or 'led'; kelvin is the colour of its white lamps.
fixed names pedals that have a rod or spring modelled on them, so they may not move alone.
sure lists what is known from the maker or from photographs; guess lists what was inferred. Both go in the guide, not the files.
"""
INF = 1e9


def part(ob, **cut):
    return ob, cut


def lens(name, ob, **cut):
    return name, ob, cut


def lamp(name, *src, kind, lens=None, **more):
    return dict(name=name, src=[s if isinstance(s, tuple) else (s, {}) for s in src], kind=kind,
                lens=[lens] if isinstance(lens, str) else lens, **more)


def pair(*items):
    """Repeat for the left and the right side."""
    out = []
    for s, sign in (('L', 1), ('R', -1)):
        def cut(c):
            c = dict(c)
            if 'y' in c and sign < 0:
                c['y'] = (-c['y'][1], -c['y'][0])
            if 'face' in c:
                c['face'] = (c['face'][0], c['face'][1] * sign, c['face'][2])
            return c
        for it in items:
            if isinstance(it, tuple):
                out.append((it[0].format(s=s), it[1].format(s=s), cut(it[2])))
            else:
                d = dict(it, name=it['name'].format(s=s), src=[(o.format(s=s), cut(c)) for o, c in it['src']])
                if it['lens']:
                    d['lens'] = [n.format(s=s) for n in it['lens']]
                out.append(d)
    return out


def car(**k):
    return dict(kind='car', **k)


def bike(**k):
    return dict(kind='bike', **k)


def halogen_pair(ob='Headlamp lens {s}'):
    return pair(lens('Head_{s}', ob),
                lamp('Position_{s}', ob, kind='city', lens='Head_{s}'),
                lamp('HeadLow_{s}', ob, kind='low', lens='Head_{s}'),
                lamp('HeadHigh_{s}', ob, kind='high', lens='Head_{s}'))


def round_bulb_lamp(ob='Headlamp lens'):
    return [lens('Head', ob), lamp('HeadLow', ob, kind='low', lens='Head'), lamp('HeadHigh', ob, kind='high', lens='Head')]


def simple(name, ob, kind, **k):
    """A lamp that owns its lens."""
    return [lens(name, ob, **{a: b for a, b in k.items() if a in ('mat', 'x', 'y', 'z')}), lamp(name, part(ob, **k), kind=kind)]


def both(name, ob, kind, **k):
    return pair(*simple(name, ob, kind, **k))


def tail(ob, suffix='', **k):
    n = 'Tail' + suffix
    return [lens(n, ob, **k), lamp(n, part(ob, **k), kind='tail'), lamp('Brake' + suffix, part(ob, **k), kind='brake', lens=n)]


def gauges(*names):
    """Black dials: the printed scales and figures glow, and so do the needles in their own colour."""
    return [lamp('Dial', *[f'{n} {k}' for n in names for k in ('scale', 'figures')], kind='dial'),
            lamp('Dial_Needles', *[f'{n} needle' for n in names], kind='dial')]

VEHICLES = {
    'ambassador': car(
        tech='filament', kelvin=2900, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp lens {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp lens {s}', kind='high', lens='Head_{s}'))
        + both('Position_{s}', 'Sidelamp {s}', 'position') + both('Indicator_F{s}', 'Indicator {s}', 'indicator')
        + both('Indicator_R{s}', 'Tail indicator {s}', 'indicator') + pair(*tail('Tail lamp {s}', '_{s}'))
        + both('Reverse_{s}', 'Tail reverse {s}', 'reverse')
        + [lamp('Plate', part('Plate lamp', face=(-.3, 0, -1)), kind='plate'), *gauges('Speedometer', 'Fuel and temperature gauge')],
        wipers=[['Wiper L'], ['Wiper R']],
        sure=['White sidelamps, amber indicators and a clear reversing band are separate lenses on the car.'],
        guess=['Wipers have no visible pivot on the model, so they turn about one end.']),
    'padmini': car(
        tech='filament', kelvin=2900, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=halogen_pair() + both('Indicator_F{s}', 'Indicator {s}', 'indicator') + both('Indicator_S{s}', 'Repeater {s}', 'indicator')
        + both('Indicator_R{s}', 'Tail indicator {s}', 'indicator') + pair(*tail('Tail lamp {s}', '_{s}'))
        + both('Reverse_{s}', 'Reversing lamp {s}', 'reverse')
        + pair(lamp('Plate_{s}', part('Plate lamp {s}', face=(0, -.7, -.7)), kind='plate'))
        + [*gauges('Speedometer', 'Fuel gauge', 'Temperature gauge')],
        wipers=[['Wiper L'], ['Wiper R']],
        sure=['Round reversing lamps, amber over red tail lamps and wing repeaters are separate lenses on the car.'],
        guess=['No separate front sidelamp is modelled, so the position lamp is a small bulb inside the headlamp.',
               'Wipers have no visible pivot on the model, so they turn about one end.']),
    'maruti': car(
        tech='filament', kelvin=3000, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp lens {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp lens {s}', kind='high', lens='Head_{s}'))
        + both('Position_{s}', 'Front side lamp {s}', 'position') + both('Indicator_F{s}', 'Indicator {s}', 'indicator')
        + both('Indicator_S{s}', 'Side marker {s}', 'indicator') + both('Indicator_R{s}', 'Tail indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}')) + both('Reverse_{s}', 'Reversing lamp {s}', 'reverse')
        # The housing called L in the model is on the right of the car.
        + [lamp('Plate_L', part('Plate lamp R', face=(0, -1, 0)), kind='plate'), lamp('Plate_R', part('Plate lamp L', face=(0, 1, 0)), kind='plate'),
           *gauges('Speedometer', 'Fuel gauge', 'Temperature gauge')],
        wipers=[['Wiper L', 'Wiper blade L'], ['Wiper R', 'Wiper blade R'], ['Rear wiper arm', 'Rear wiper blade', 'Rear wiper pivot']],
        sure=['Amber over clear over red tail lamps; clear sidelamps beside the amber indicators in the bumper.'],
        guess=['Front wipers have no visible pivot on the model, so they turn about one end.']),
    'nano': car(
        tech='filament', kelvin=3100, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'), lens('HeadBack_{s}', 'Headlamp back {s}', mat='Headlamp'),
                   lens('Indicator_F{s}', 'Headlamp back {s}', mat='Indicator'),
                   lamp('Position_{s}', 'Headlamp bulb {s}', kind='bulb', lens='Head_{s}'),
                   lamp('HeadLow_{s}', part('Headlamp back {s}', mat='Headlamp'), 'Headlamp bowl {s}', 'Headlamp bulb {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', part('Headlamp back {s}', mat='Headlamp'), 'Headlamp bowl {s}', 'Headlamp bulb {s}', kind='high', lens='Head_{s}'),
                   lamp('Indicator_F{s}', part('Headlamp back {s}', mat='Indicator'), kind='indicator'))
        + both('FogFront_{s}', 'Fog lamp {s}', 'fog') + both('Indicator_S{s}', 'Side repeater {s}', 'indicator')
        + pair(lens('Tail_{s}', 'Tail lamp {s}', mat='Tail lamp', z=(.98, 9)),
               lens('TailReflector_{s}', 'Tail lamp {s}', mat='Tail lamp', z=(0, .98)),
               lens('Indicator_R{s}', 'Tail lamp {s}', mat='Headlamp', z=(.985, 9)),
               lens('Reverse_{s}', 'Tail lamp {s}', mat='Headlamp', z=(0, .985)),
               lamp('Tail_{s}', part('Tail lamp {s}', mat='Tail lamp', z=(.98, 9)), kind='tail'),
               lamp('Brake_{s}', part('Tail lamp {s}', mat='Tail lamp', z=(.98, 9)), kind='brake', lens='Tail_{s}'),
               lamp('Indicator_R{s}', part('Tail lamp {s}', mat='Headlamp', z=(.985, 9)), kind='indicator'),
               lamp('Reverse_{s}', part('Tail lamp {s}', mat='Headlamp', z=(0, .985)), kind='reverse'))
        + simple('FogRear', 'Rear fog lamp', 'brake') + [lamp('Dial', 'Speedometer scale', 'Speedometer figures', 'Fuel display', kind='dial'), lamp('Dial_Needles', 'Speedometer needle', kind='dial')],
        wipers=[['Wiper arm', 'Wiper blade', 'Wiper pivot']],
        sure=['The amber top corner of the headlamp is the indicator; the clear middle of the tail lamp is split in two on photographs.'],
        guess=['In the clear middle of the tail lamp the upper half is taken as the indicator and the lower half as the reversing lamp.',
               'The lowest red part of the tail lamp is taken as a reflector, so it stays dark.', 'No plate lamp is modelled.']),
    'omni': car(
        tech='filament', kelvin=3100, doors=['FL', 'FR'], slide=dict(doors=['RL', 'RR'], back=.78, out=.052),
        lamps=halogen_pair() + both('Indicator_F{s}', 'Indicator {s}', 'indicator') + both('Indicator_S{s}', 'Side repeater {s}', 'indicator')
        + pair(lens('Tail_{s}', 'Tail lamp {s}', mat='Tail lamp', z=(.690, 9)), lens('Indicator_R{s}', 'Tail lamp {s}', mat='Tail lamp', z=(0, .690)),
               lens('Reverse_{s}', 'Tail lamp {s}', mat='Reversing lens'),
               lamp('Tail_{s}', part('Tail lamp {s}', mat='Tail lamp', z=(.692, 9)), kind='tail'),
               lamp('Brake_{s}', part('Tail lamp {s}', mat='Tail lamp', z=(.692, 9)), kind='brake', lens='Tail_{s}'),
               lamp('Indicator_R{s}', part('Tail lamp {s}', mat='Tail lamp', z=(0, .686)), kind='indicator'),
               lamp('Reverse_{s}', part('Tail lamp {s}', mat='Reversing lens'), kind='reverse'))
        + gauges('Speedometer', 'Fuel and temperature gauge'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1']],
        sure=['Photographs show red over dark amber over clear in the tail lamp; the model paints the middle band red, but it lights amber.'],
        guess=['No separate front sidelamp is modelled, so the position lamp is a small bulb inside the headlamp.', 'No plate lamp is modelled.']),
    'swift': car(
        tech='led', kelvin=6600, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp projector {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lamp('Position_{s}', 'Headlamp DRL {s}', kind='drl'),
                   lens('Indicator_F{s}', 'Headlamp indicator {s}'), lamp('Indicator_F{s}', 'Headlamp indicator {s}', kind='indicator'))
        + both('FogFront_{s}', 'Fog lamp {s}', 'fog') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'),
               lens('Indicator_R{s}', 'Tail lamp {s}', mat='Headlamp', z=(0, .860)),
               lens('Reverse_{s}', 'Tail lamp {s}', mat='Headlamp', z=(.860, 9)),
               lamp('Indicator_R{s}', part('Tail lamp {s}', mat='Headlamp', z=(0, .860)), kind='indicator'),
               lamp('Reverse_{s}', part('Tail lamp {s}', mat='Headlamp', z=(.860, 9)), kind='reverse'))
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Tachometer', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1'], ['Rear wiper arm', 'Rear wiper blade', 'Rear wiper pivot']],
        sure=['LED projector headlamps, boomerang daytime lamps, LED fog lamps, mirror indicators and the red loop in the tail lamp are on the maker\'s photographs.'],
        guess=['In the tail lamp the upper clear part is taken as the reversing lamp and the lower strip as the indicator.']),
    'baleno': car(
        tech='led', kelvin=6200, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp projector {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lamp('Position_{s}', 'Headlamp DRL {s}', kind='drl'),
                   lens('Indicator_F{s}', 'Headlamp indicator {s}'), lamp('Indicator_F{s}', 'Headlamp indicator {s}', kind='indicator'))
        + both('FogFront_{s}', 'Fog lamp {s}', 'fog') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'), *tail('Tail lamp gate {s}', '_Gate_{s}', mat='Tail lamp'),
               lens('Indicator_R{s}', 'Tail lamp {s}', mat='Tail lamp clear', y=(.640, 9)),
               lens('Reverse_{s}', 'Tail lamp {s}', mat='Tail lamp clear', y=(0, .640)),
               lamp('Indicator_R{s}', part('Tail lamp {s}', mat='Tail lamp clear', y=(.640, 9)), kind='indicator'),
               lamp('Reverse_{s}', part('Tail lamp {s}', mat='Tail lamp clear', y=(0, .640)), kind='reverse'))
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Tachometer', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1'], ['Rear wiper arm', 'Rear wiper blade', 'Rear wiper pivot']],
        sure=['LED projector headlamps, the three-cell daytime lamps, LED fog lamps, mirror indicators and the red C and lower bars of the tail lamps are on the maker\'s pictures.'],
        guess=['The clear part of the tail lamp is split into indicator (outer) and reversing lamp (inner).']),
    'creta': car(
        tech='led', kelvin=6200, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Low lamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp low {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp high {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lamp('Position_{s}', 'Headlamp DRL {s}', kind='drl'),
                   lens('Indicator_F{s}', 'Headlamp indicator {s}'), lamp('Indicator_F{s}', 'Headlamp indicator {s}', kind='indicator'))
        + simple('Position_Bar', 'Nose light bar', 'drl') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'), *tail('Tail lamp gate {s}', '_Gate_{s}', mat='Tail lamp'),
               lens('Indicator_R{s}', 'Tail lamp {s}', mat='Indicator'), lens('Indicator_Gate_{s}', 'Tail lamp gate {s}', mat='Indicator'),
               lamp('Indicator_R{s}', part('Tail lamp {s}', mat='Indicator'), kind='indicator'),
               lamp('Indicator_Gate_{s}', part('Tail lamp gate {s}', mat='Indicator'), kind='indicator'))
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Tachometer', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1'], ['Rear wiper arm', 'Rear wiper blade', 'Rear wiper pivot']],
        sure=['The light bar across the nose, the L- and C-shaped daytime lamps, the square headlamps in the bumper, the mirror indicators and the red line across the tailgate are on the maker\'s pictures.'],
        guess=['The upper half of each square headlamp is taken as low beam and the lower half as high beam.', 'The dark cells under the red blocks of the tail lamps are taken as the indicators; no reversing lamp could be made out, so none is modelled.']),
    'thar': car(
        tech='led', kelvin=6200, doors=['FL', 'FR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp projector {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lamp('Position_{s}', 'Headlamp DRL {s}', kind='drl'))
        + both('Indicator_F{s}', 'Wing lamp {s}', 'indicator') + both('Indicator_S{s}', 'Side indicator {s}', 'indicator')
        + both('FogFront_{s}', 'Fog lamp outer {s}', 'fog') + both('FogCorner_{s}', 'Fog lamp inner {s}', 'fog')
        + pair(*tail('Tail lamp {s}', '_{s}')) + both('Indicator_R{s}', 'Tail lamp indicator {s}', 'indicator')
        + both('Reverse_{s}', 'Tail lamp lower cell {s}', 'reverse')
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Tachometer', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1'], ['Rear wiper arm', 'Rear wiper blade', 'Rear wiper pivot']],
        sure=['Round LED headlamps with a C-shaped daytime lamp, the square twin fog and cornering lamps, the amber lamps on the front flares and LED tail lamps are on the maker\'s pictures.'],
        guess=['The clear bar in each front wing is taken as the front indicator, and the lower clear cell of the tail lamp as the reversing lamp.', 'The cornering lamps light with the fog lamps.']),
    'scorpion': car(
        tech='led', kelvin=6200, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector outer {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp projector inner {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp guide {s}'), lamp('Position_{s}', 'Headlamp guide {s}', kind='position'),
                   lens('Daytime_{s}', 'Daytime lamp {s}'), lamp('Daytime_{s}', 'Daytime lamp {s}', kind='drl'),
                   lens('Indicator_F{s}', 'Headlamp indicator {s}'), lamp('Indicator_F{s}', 'Headlamp indicator {s}', kind='indicator'))
        + both('FogFront_{s}', 'Fog lamp {s}', 'fog') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + both('Tail_{s}', 'Tail lamp {s}', 'tail', mat='Tail lamp ruby') + both('Brake_{s}', 'Tail lamp brake {s}', 'brake')
        + both('Indicator_R{s}', 'Tail lamp bar {s}', 'indicator') + both('Reverse_{s}', 'Reversing lamp {s}', 'reverse')
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Tachometer', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1'], ['Rear wiper arm', 'Rear wiper blade', 'Rear wiper pivot']],
        sure=['Twin-barrel LED headlamps, the curved daytime lamps round the fog lamps, sequential LED indicators and the tall LED tail lamps are named and shown by the maker.'],
        guess=['The outer barrel is taken as low beam and the inner one as high beam, with the bent guides under them as position lamps.', 'The front indicator is the strip on the lower edge of the headlamp; it lights all at once here, not in sequence.', 'The lower red blocks of the tail lamp are taken as brake lamps, its clear bar as the indicator and the clear lamp in the bumper as the reversing lamp.']),
    'nexon': car(
        tech='led', kelvin=6200, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Projector lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp projector {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lamp('Position_{s}', 'Headlamp DRL {s}', kind='drl'),
                   lens('Indicator_F{s}', 'Headlamp cells {s}'), lamp('Indicator_F{s}', 'Headlamp cells {s}', kind='indicator'))
        + both('FogFront_{s}', 'Fog lamp {s}', 'fog') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'), *tail('Tail lamp gate {s}', '_Gate_{s}', mat='Tail lamp'), *tail('Tail lamp slats {s}', '_Slats_{s}'),
               lens('Indicator_R{s}', 'Rear bumper lamp {s}', z=(.710, 9)), lamp('Indicator_R{s}', part('Rear bumper lamp {s}', z=(.710, 9)), kind='indicator'),
               lens('Reverse_{s}', 'Rear bumper lamp {s}', z=(0, .710)), lamp('Reverse_{s}', part('Rear bumper lamp {s}', z=(0, .710)), kind='reverse'))
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Tachometer', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1']],
        sure=['The projector headlamps low in the bumper, the slim daytime lamps, LED fog lamps, mirror indicators and the red line joining the tail lamps are on the maker\'s pictures.'],
        guess=['The slatted outer end of each daytime lamp is taken as the front indicator; on the car the whole strip sweeps.', 'The clear part of the lamp in the rear bumper is split into indicator (above) and reversing lamp (below).']),
    'xuv7xo': car(
        tech='led', kelvin=6200, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp high {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lamp('Position_{s}', 'Headlamp DRL {s}', kind='drl'),
                   lamp('Position_Cells_{s}', 'Headlamp cells {s}', kind='drl'),
                   lens('Indicator_F{s}', 'Headlamp indicator {s}'), lamp('Indicator_F{s}', 'Headlamp indicator {s}', kind='indicator'))
        + both('FogFront_{s}', 'Fog lamp {s}', 'fog') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'), *tail('Tail lamp gate {s}', '_Gate_{s}', mat='Tail lamp'),
               lens('Indicator_R{s}', 'Tail lamp {s}', mat='Tail lamp clear'), lens('Reverse_{s}', 'Tail lamp gate {s}', mat='Tail lamp clear'),
               lamp('Indicator_R{s}', part('Tail lamp {s}', mat='Tail lamp clear'), kind='indicator'),
               lamp('Reverse_{s}', part('Tail lamp gate {s}', mat='Tail lamp clear'), kind='reverse'))
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + [lamp('Dial', 'Driver display', 'Touch screen display', 'Passenger display', kind='window'), lamp('Dial_Marks', 'Screen marks', kind='dial')],
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1'], ['Rear wiper arm', 'Rear wiper blade', 'Rear wiper pivot']],
        sure=['The twin projectors with a bright U under each, the hooked daytime lamps, the twin fog lamps, the mirror indicators and the red arrows of the tail lamps are in the maker\'s brochure.'],
        guess=['The outer projector is the low beam and the inner one the high beam.', 'The honeycomb part of the tail lamp is split into indicator (on the body) and reversing lamp (on the tailgate).']),
    'elantra': car(
        tech='led', kelvin=6200, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp low {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp high {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lamp('Position_{s}', 'Headlamp DRL {s}', kind='drl'),
                   lens('Indicator_F{s}', 'Corner lamp {s}', mat='Lamp reflector'), lamp('Indicator_F{s}', part('Corner lamp {s}', mat='Lamp reflector'), kind='indicator'))
        + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'), *tail('Tail lamp boot {s}', '_Boot_{s}', mat='Tail lamp'),
               lens('Indicator_R{s}', 'Tail lamp {s}', mat='Headlamp'), lamp('Indicator_R{s}', part('Tail lamp {s}', mat='Headlamp'), kind='indicator'))
        + both('Reverse_{s}', 'Reversing lamp {s}', 'reverse')
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Tachometer', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1']],
        sure=['The four-lens LED headlamps, the daytime lamps that hook round them, the lamps in the corner triangles, the mirror indicators and the split tail lamps are on the maker\'s pictures.'],
        guess=['The two outer headlamp lenses are taken as low beam and the two inner ones as high beam.', 'The lamps in the corner triangles are taken as the front indicators, and the clear part low in each outer tail lamp as the rear one.', 'The rear fog lamps in the bumper stay unlit.']),
    'punchev': car(
        tech='led', kelvin=6200, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Projector lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp projector {s}', 'Headlamp reflector {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lamp('Position_{s}', 'Headlamp DRL {s}', kind='drl'),
                   lens('Indicator_F{s}', 'Headlamp branch {s}'), lamp('Indicator_F{s}', 'Headlamp branch {s}', kind='indicator'))
        + both('FogFront_{s}', 'Fog lamp {s}', 'fog') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'), *tail('Tail lamp gate {s}', '_Gate_{s}', mat='Tail lamp'),
               lens('Indicator_R{s}', 'Tail lamp {s}', mat='Tail lamp clear'), lamp('Indicator_R{s}', part('Tail lamp {s}', mat='Tail lamp clear'), kind='indicator'))
        + simple('Reverse', 'Rear bumper lamp', 'reverse')
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Power meter', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1'], ['Rear wiper arm', 'Rear wiper blade', 'Rear wiper pivot']],
        sure=['The projector headlamps in the bumper pods, the daytime lamps with their short branch, the cornering fog lamps, mirror indicators and the red line across the tail are on the maker\'s pictures.'],
        guess=['The short branch of each daytime lamp is taken as the front indicator; on the car the whole strip sweeps.', 'The clear block in each tail lamp is taken as the indicator and the lamp in the rear skid plate as the reversing lamp.']),
    'harrier': car(
        tech='led', kelvin=6200, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp projector {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lens('Indicator_F{s}', 'Headlamp indicator {s}'),
                   lamp('Position_{s}', 'Headlamp DRL {s}', 'Headlamp indicator {s}', kind='drl', lens='Position_{s}'),
                   lamp('Indicator_F{s}', 'Headlamp indicator {s}', kind='indicator'))
        + both('FogFront_{s}', 'Fog lamp {s}', 'fog') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'), *tail('Tail lamp gate {s}', '_Gate_{s}', mat='Tail lamp'),
               lens('Indicator_R{s}', 'Rear bumper lamp {s}', z=(.746, 9)), lamp('Indicator_R{s}', part('Rear bumper lamp {s}', z=(.746, 9)), kind='indicator'),
               lens('Reverse_{s}', 'Rear bumper lamp {s}', z=(0, .746)), lamp('Reverse_{s}', part('Rear bumper lamp {s}', z=(0, .746)), kind='reverse'))
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Tachometer', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1'], ['Rear wiper arm', 'Rear wiper blade', 'Rear wiper pivot']],
        sure=['The projector headlamps in the bumper, the light bar across the nose whose outer ends also sweep as indicators, LED fog lamps, mirror indicators and the red line joining the tail lamps are on the maker\'s pictures.'],
        guess=['The small clear part of the lamp in the rear bumper is split into indicator (above) and reversing lamp (below).']),
    'safari': car(
        tech='led', kelvin=6200, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp projector {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lens('Indicator_F{s}', 'Headlamp indicator {s}'),
                   lamp('Position_{s}', 'Headlamp DRL {s}', 'Headlamp indicator {s}', kind='drl', lens='Position_{s}'),
                   lamp('Indicator_F{s}', 'Headlamp indicator {s}', kind='indicator'))
        + both('FogFront_{s}', 'Fog lamp {s}', 'fog') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'), *tail('Tail lamp gate {s}', '_Gate_{s}', mat='Tail lamp'),
               lens('Indicator_R{s}', 'Rear bumper lamp {s}', z=(.787, 9)), lamp('Indicator_R{s}', part('Rear bumper lamp {s}', z=(.787, 9)), kind='indicator'),
               lens('Reverse_{s}', 'Rear bumper lamp {s}', z=(0, .787)), lamp('Reverse_{s}', part('Rear bumper lamp {s}', z=(0, .787)), kind='reverse'))
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Tachometer', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1'], ['Rear wiper arm', 'Rear wiper blade', 'Rear wiper pivot']],
        sure=['The projector headlamps in the bumper, the light bar across the nose whose outer ends also sweep as indicators, LED fog lamps, mirror indicators and the red line joining the tail lamps are on the maker\'s pictures.'],
        guess=['The small clear part of the lamp in the rear bumper is split into indicator (above) and reversing lamp (below).']),
    'xev9e': car(
        tech='led', kelvin=6200, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp high {s}', 'Headlamp high inner {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lamp('Position_{s}', 'Headlamp DRL {s}', kind='drl'),
                   lamp('Position_Bar_{s}', 'Front bar {s}', kind='drl'),
                   lens('Indicator_F{s}', 'Headlamp indicator {s}'), lamp('Indicator_F{s}', 'Headlamp indicator {s}', 'Headlamp cells {s}', kind='indicator'))
        + both('FogFront_{s}', 'Fog lamp {s}', 'fog') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'), *tail('Tail lamp gate {s}', '_Gate_{s}', mat='Tail lamp'),
               lens('Indicator_R{s}', 'Tail lamp {s}', mat='Tail lamp clear'),
               lamp('Indicator_R{s}', part('Tail lamp {s}', mat='Tail lamp clear'), kind='indicator'))
        + both('Reverse_{s}', 'Reversing lamp {s}', 'reverse')
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + [lamp('Dial', 'Driver display', 'Touch screen display', 'Passenger display', kind='window'), lamp('Dial_Marks', 'Screen marks', kind='dial')],
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1']],
        sure=['The daytime lamps joined by a light bar, the triangular lamp units low in the bumper and the rear light bar that turns down at both ends are on the maker\'s pictures.'],
        guess=['The projector is the low beam, two of the small cubes are the high beam and the third is the fog lamp.', 'The pale upright at each end of the rear light bar is the indicator.']),
    'g63': car(
        tech='led', kelvin=5800, doors=['FL', 'FR', 'RL', 'RR'],
        lamps=pair(lens('Head_{s}', 'Headlamp lens {s}'),
                   lamp('HeadLow_{s}', 'Headlamp projector {s}', kind='low', lens='Head_{s}'),
                   lamp('HeadHigh_{s}', 'Headlamp projector {s}', 'Headlamp reflectors {s}', kind='high', lens='Head_{s}'),
                   lens('Position_{s}', 'Headlamp DRL {s}'), lamp('Position_{s}', 'Headlamp DRL {s}', kind='drl'))
        + both('Indicator_F{s}', 'Side indicator {s}', 'indicator') + both('Indicator_S{s}', 'Mirror indicator {s}', 'indicator')
        + pair(*tail('Tail lamp {s}', '_{s}', mat='Tail lamp'),
               lens('Reverse_{s}', 'Tail lamp {s}', mat='Tail lamp clear'), lamp('Reverse_{s}', part('Tail lamp {s}', mat='Tail lamp clear'), kind='reverse'),
               lens('Indicator_R{s}', 'Tail lamp {s}', mat='Tail lamp dark red'), lamp('Indicator_R{s}', part('Tail lamp {s}', mat='Tail lamp dark red'), kind='indicator'))
        + simple('BrakeHigh', 'High stop lamp', 'brake') + pair(lamp('Plate_{s}', 'Plate lamp {s}', kind='plate'))
        + gauges('Tachometer', 'Speedometer'),
        wipers=[['Wiper arm 0', 'Wiper blade 0', 'Wiper pivot 0'], ['Wiper arm 1', 'Wiper blade 1', 'Wiper pivot 1']],
        sure=['Round LED headlamps with a ring-shaped daytime lamp, indicators on top of the front wings and tail lamps at the foot of the body are on the photographs.'],
        guess=['The dark red cell of the tail lamp is taken as the indicator and the clear cell as the reversing lamp.']),
    'bullet': bike(
        gaiter_rides=True,
        tech='filament', kelvin=2900,
        lamps=round_bulb_lamp() + both('Position_{s}', 'Pilot lamp {s}', 'pilot') + both('Indicator_F{s}', 'Front indicator lens {s}', 'indicator')
        + both('Indicator_R{s}', 'Indicator lens {s}', 'indicator') + tail('Tail lamp') + [lamp('Dial', 'Speedometer', kind='dialface')],
        sure=['The two small pilot lamps above the headlamp have amber glasses on this model.'], guess=['No separate plate lamp is modelled.']),
    'classic': bike(
        brushes='Casquette|Rear_loop',
        tech='filament', kelvin=3100,
        fixed=['Brake_pedal'],
        lamps=round_bulb_lamp() + both('Position_{s}', 'Pilot lamp {s}', 'position') + both('Indicator_F{s}', 'Front indicator lens {s}', 'indicator')
        + both('Indicator_R{s}', 'Indicator lens {s}', 'indicator') + tail('Tail lamp')
        + [lamp('Dial', 'Speedometer', 'Ammeter', kind='dialface')],
        sure=['Clear pilot lamps beside the headlamp.'], guess=['No separate plate lamp is modelled.']),
    'himalayan': bike(
        shock_cut=.455, shock_ends=(.030, .020),
        tech='led', kelvin=6000,
        lamps=simple('HeadLow', 'Headlamp cells', 'low', z=(.99, 2)) + simple('HeadHigh', 'Headlamp cells', 'high', z=(0, .99))
        + simple('Position', 'Headlamp bars', 'drl', z=(.984, .996)) + both('Indicator_F{s}', 'Indicator bulb {s}', 'indicator')
        + both('Indicator_R{s}', 'Indicator strip {s}', 'indicator') + pair(*tail('Tail lamp strip {s}', '_{s}'))
        + [lamp('Plate', part('Plate lamp', face=(0, 0, -1)), kind='plate'), lamp('Dial', 'Dial arc', 'Dial strip', 'Dial speed', 'Dial unit', kind='dial')],
        sure=['All lamps are LED; the tail and brake lamps are the red strips inside the rear indicators.'],
        guess=['Which reflectors carry low and high beam (upper three and lower three here), and the thin bar as position lamp.']),
    'hunter': bike(
        brushes='Cross_stay|Seat_tube|Engine_case|Air_box|Inner_mudguard',
        tech='led', kelvin=6000, tech_of={'indicator': 'filament'},
        fixed=['Gear_pedal'],
        lamps=simple('HeadLow', 'Headlamp cells', 'low', z=(.8405, 2)) + simple('HeadHigh', 'Headlamp cells', 'high', z=(0, .8155))
        + simple('Position', 'Headlamp cells', 'drl', z=(.8155, .8405)) + both('Indicator_F{s}', 'Front indicator lens {s}', 'indicator')
        + both('Indicator_R{s}', 'Rear indicator lens {s}', 'indicator') + tail('Tail lamp lens')
        + [lamp('Plate', part('Plate lamp', face=(0, 0, -1)), kind='plate'),
           lamp('Dial', 'Speedometer window', 'Navigation window', kind='window')],
        sure=['The maker’s pictures show the LED headlamp of the later bikes and orange-glass bulb indicators.'],
        guess=['LED tail lamp; earlier Hunters had a halogen headlamp.', 'Which cells carry low and high beam, and the middle bar as position lamp.']),
    'x440': bike(
        brushes='Silencer|Peg_hanger|Pillion_peg_joint',
        tech='led', kelvin=6000,
        fixed=['Gear_pedal', 'Brake_pedal'],
        lamps=simple('HeadLow', 'Headlamp cells', 'low', z=(0, .89)) + simple('HeadHigh', 'Headlamp cells', 'high', z=(.89, 2))
        + simple('Position', 'Headlamp bar', 'drl') + both('Indicator_F{s}', 'Front indicator lens {s}', 'indicator')
        + both('Indicator_R{s}', 'Rear indicator lens {s}', 'indicator')
        + simple('Tail', 'Tail lamp', 'tail') + simple('Brake', 'Tail lamp core', 'brake')
        + [lamp('Dial', 'Dial window', kind='window'), lamp('Dial_Marks', 'Dial arcs', kind='dial')],
        sure=['The maker lists an all-LED headlamp with several projectors and a signature daytime lamp, LED indicators and LED tail lamp.'],
        guess=['Three lower projectors as low beam and the two upper ones as high beam.', 'No plate lamp is modelled.']),
    'hness': bike(
        arm_also='Inner mudguard', brushes='Rear_stay|Saree_guard_step',
        tech='led', kelvin=5800,
        lamps=simple('HeadLow', 'Headlamp cells', 'low', z=(.92, 2)) + simple('HeadHigh', 'Headlamp cells', 'high', z=(0, .92))
        + pair(lens('Indicator_F{s}', 'Front indicator lens {s}'),
               lamp('Position_{s}', part('Front indicator lens {s}', ring=(.55, .82)), kind='ring', lens='Indicator_F{s}'),
               lamp('Indicator_F{s}', 'Front indicator lens {s}', kind='indicator'))
        + both('Indicator_R{s}', 'Rear indicator lens {s}', 'indicator')
        + [lens('Tail', 'Tail lamp cells'), lens('Brake', 'Tail lamp rings'), lamp('Tail', 'Tail lamp cells', 'Tail lamp rings', kind='tail'),
           lamp('Brake', part('Tail lamp eye', face=(-1, 0, 0)), part('Tail lamp', y=(-.074, -.037), z=(.756, .792), face=(-1, 0, 0)),
                part('Tail lamp', y=(.037, .074), z=(.756, .792), face=(-1, 0, 0)), kind='brake'),
           lamp('Plate', part('Number lamp hood', face=(0, 0, -1)), kind='plate'), lamp('Dial', 'Dial window', kind='window'),
           lamp('Dial_Marks', 'Dial marks', 'Dial needle', *[f'Dial number {i}' for i in range(9)], kind='dial')],
        sure=['The maker’s brochure shows a white LED headlamp and the front indicators glowing as amber rings.'],
        guess=['Upper cells as low beam and lower cells as high beam.', 'The number-plate lamp sits under the hood.']),
    'scrambler': bike(
        shock_cut=.527, brushes='Inner_mudguard',
        tech='led', kelvin=6000,
        fixed=['Gear_pedal'],
        lamps=simple('HeadLow', 'Headlamp cells', 'low', z=(.9, 2)) + simple('HeadHigh', 'Headlamp cells', 'high', z=(0, .9))
        + simple('Position', 'Headlamp running lights', 'drl') + both('Indicator_F{s}', 'Front indicator lens {s}', 'indicator')
        + both('Indicator_R{s}', 'Rear indicator lens {s}', 'indicator') + tail('Tail cowl', mat='Tail lamp')
        + [lamp('Dial', 'Dial side glass', kind='window'),
           lamp('Dial_Marks', 'Dial marks', 'Dial needle', *[f'Dial number {i}' for i in range(11)], kind='dial')],
        sure=['All lamps are LED.'], guess=['Upper cells as low beam and lower cells as high beam.', 'No plate lamp is modelled.']),
    'yezdi': bike(
        shock_cut=.457,
        tech='led', kelvin=6000, lock=22,
        fixed=['Gear_pedal'],
        lamps=simple('HeadLow', 'Projector lens', 'low') + simple('HeadHigh', 'Headlamp mirrors', 'high')
        + both('Indicator_F{s}', 'Front indicator lens {s}', 'indicator') + both('Indicator_R{s}', 'Rear indicator lens {s}', 'indicator')
        + [lens('Tail_L', 'Tail lamp 1'), lens('Tail_R', 'Tail lamp 2'), lens('Brake', 'Tail stop lens'),
           lamp('Tail_L', 'Tail lamp 1', kind='tail'), lamp('Tail_R', 'Tail lamp 2', kind='tail'),
           lamp('Brake', 'Tail stop lens', 'Tail lamp 1', 'Tail lamp 2', kind='brake', lens=['Brake', 'Tail_L', 'Tail_R']),
           lamp('Dial', 'Dial scale', *[f'Dial rpm {i}' for i in range(0, 13, 2)], 'Dial speed', 'Dial unit', 'Dial mode', 'Dial clock', 'Dial name', kind='dial')],
        sure=['The maker lists twin LED headlamps and twin LED tail lamps.'],
        guess=['The small projector as low beam and the large round lamp as high beam.', 'No separate position lamp or plate lamp is known or modelled.']),
    'ronin': bike(
        brushes='Silencer_hanger',
        shock_cut=.607,
        tech='led', kelvin=6000, lock=22,
        fixed=['Gear_pedal'],
        lamps=simple('HeadLow', 'Headlamp mirrors', 'low', z=(.852, 2)) + simple('HeadHigh', 'Headlamp mirrors', 'high', z=(0, .852))
        + simple('Position', 'Daytime lamp', 'drl') + both('Indicator_F{s}', 'Front indicator {s} lens', 'indicator')
        + both('Indicator_R{s}', 'Rear indicator {s} lens', 'indicator') + tail('Tail unit', mat='Tail lamp')
        + [lamp('Plate', part('Plate lamp', face=(0, 0, -1)), kind='plate'), lamp('Dial', 'Dial screen', kind='window')],
        sure=['The maker lists an LED headlamp with a T-shaped signature position lamp, LED indicators and an LED tail lamp.'],
        guess=['Upper reflectors as low beam and lower ones as high beam.']),
}
