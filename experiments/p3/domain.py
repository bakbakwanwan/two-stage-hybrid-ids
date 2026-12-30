"""Independent, deterministic feature extractor for PR2 and PR3."""
import json
import math

import numpy as np

from experiments.p0.audit import ROOT
from experiments.p1.prepare import check

FREEZE = ROOT / 'knowledge/p1/s2a_freeze.json'
FIELDS = tuple(json.loads(FREEZE.read_text(encoding='utf8'))['features'])
PERCENTILES = ('Flow Duration', 'Flow Packets/s', 'Flow Bytes/s',
               'Packet Length Mean', 'Flow IAT Mean', 'total_packets')
FWD, BWD = 'Total Fwd Packet', 'Total Bwd packets'
MIN_REFERENCE = 100


def clean(flow):
    check(isinstance(flow, dict) and set(flow) == set(FIELDS), 'Expected all 82 P1 fields only')
    check(all(type(v) in (float, int) and math.isfinite(v) for v in flow.values()),
          'Expected finite JSON numbers')
    check(all(flow[k] >= 0 and float(flow[k]).is_integer() for k in
              ('Protocol', FWD, BWD, 'SYN Flag Count', 'ACK Flag Count')), 'Invalid count')
    return {k: flow[k] for k in FIELDS}


def fit_reference(x):
    """x contains only benign training rows, including repeated observations."""
    check(len(x) > 0 and x.shape[1] == len(FIELDS) and np.isfinite(x).all(), 'Invalid reference')
    proto = x[:, FIELDS.index('Protocol')]
    data = np.column_stack([x[:, FIELDS.index(k)] for k in PERCENTILES[:-1]] +
                           [x[:, FIELDS.index(FWD)] + x[:, FIELDS.index(BWD)]])
    tables = {'global': np.sort(data, axis=0)}
    for code, count in zip(*np.unique(proto, return_counts=True)):
        if count >= MIN_REFERENCE:
            tables[str(int(code))] = np.sort(data[proto == code], axis=0)
    return tables


def asymmetry(a, b):
    return round((a - b) / (a + b), 6) if a + b > 0 else None


class DomainExtractor:
    def __init__(self, tables):
        check('global' in tables, 'Missing global ECDF')
        for data in tables.values():
            check(len(data) and data.shape[1:] == (6,) and np.isfinite(data).all()
                  and (data[1:] >= data[:-1]).all(), 'Invalid ECDF')
        # Keep columns contiguous for repeated binary search.
        self.tables = {k: np.ascontiguousarray(v.T) for k, v in tables.items()}

    def transform(self, flow):
        f = clean(flow)
        a, b = f[FWD], f[BWD]
        n = a + b
        tcp = f['Protocol'] == 6
        syn, ack = f['SYN Flag Count'], f['ACK Flag Count']
        mean, std = f['Flow IAT Mean'], f['Flow IAT Std']
        ref = self.tables.get(str(int(f['Protocol'])), self.tables['global'])
        values = [f[k] for k in PERCENTILES[:-1]] + [n]
        ranks = {k: round(int(np.searchsorted(col, v, side='right')) / len(col), 6)
                 for k, col, v in zip(PERCENTILES, ref, values, strict=True)}
        return {
            'directional': {
                'backward_packets_observed': b > 0,
                'packet_asymmetry': asymmetry(a, b),
                'byte_asymmetry': asymmetry(f['Total Length of Fwd Packet'],
                                            f['Total Length of Bwd Packet'])},
            'transport': {
                'syn_ratio': round(syn / n, 6) if tcp and n else None,
                'ack_ratio': round(ack / n, 6) if tcp and n else None,
                'syn_present_ack_absent': syn > 0 and ack == 0 if tcp else None},
            'temporal': {'iat_cv': round(std / mean, 6) if n >= 3 and mean > 0 and std >= 0 else None},
            'benign_ecdf': ranks}
