"""Generate a label-free search query from a single A4 target."""
import numpy as np

from experiments.p1.prepare import check
from .domain import BWD, FWD, PERCENTILES
from .sampling import ROOT, read

CONFIG = ROOT / 'configs/p3/d5.json'
CFG = read(CONFIG)


def describe(flow, extractor):
    d = extractor.transform(flow)
    proto = int(flow['Protocol'])
    protocol = {6: 'TCP', 17: 'UDP', 1: 'ICMP'}.get(proto, 'other')
    ref = extractor.tables.get(str(proto), extractor.tables['global'])
    n = flow[FWD] + flow[BWD]

    def rare(index, high):
        col = ref[index]
        value = n if index == 5 else flow[PERCENTILES[index]]
        count = len(col) - col.searchsorted(value, 'left') if high else col.searchsorted(value, 'right')
        return count <= CFG['tail'] * len(col)

    state, direction, rate, time = [], [], [], []
    t = d['transport']
    if flow[FWD] and not flow[BWD]:
        state.append('NO_REPLY')
    else:
        for field in ('packet', 'byte'):
            v = d['directional'][field + '_asymmetry']
            if v is not None and abs(v) >= CFG['asymmetry']:
                direction.append(('FWD_' if v > 0 else 'BWD_') + field.upper() + 'S')
    if proto == 6 and n:
        if t['syn_present_ack_absent']:
            state.append('SYN_NO_ACK')
        elif t['syn_ratio'] >= CFG['syn']:
            state.append('HIGH_SYN')
        if flow['RST Flag Count'] > 0:
            state.append('RESET')
        if t['ack_ratio'] >= CFG['ack']:
            state.append('HIGH_ACK')

    for i, high, key in [(1, True, 'HIGH_PPS'), (2, True, 'HIGH_BPS'),
                         (3, False, 'SMALL'), (3, True, 'LARGE'), (5, True, 'MANY')]:
        if rare(i, high):
            rate.append(key)
    cv = d['temporal']['iat_cv']
    if n >= CFG['min_packets'] and cv is not None:
        if cv <= CFG['regular']:
            time.append('REGULAR')
        elif cv >= CFG['variable']:
            time.append('VARIABLE')
    if n >= 2 and 'HIGH_PPS' not in rate and rare(4, False):
        time.append('SHORT_IAT')
    if rare(0, False):
        time.append('SHORT')
    elif rare(0, True):
        time.append('LONG')

    groups = [g[:limit] for g, limit in zip((state, direction, rate, time), CFG['limits'], strict=True)]
    keys = [key for g in groups for key in g]
    eligible = 'SYN_NO_ACK' in keys or sum(bool(g) for g in groups) >= 2
    text = None
    if keys:
        text = (f'Network flow using {protocol} protocol with the following observed traffic characteristics: '
                + ', '.join(CFG['phrases'][key] for key in keys) + '.')
        check(len(text.split()) <= CFG['max_words'] and len(keys) <= 6, 'Query budget exceeded')
    return dict(text=text, descriptors=[protocol, *keys], eligible=eligible)
