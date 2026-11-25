"""Verify the geometric decompositions of the two released configurations."""
import argparse
import itertools
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

import blocks26
from common import I, J, ROOT, layer_counts, leech_shell, lexsort, load_points, manifest, require
from construct import certificate


def check_shell(shell):
    expected = {'0,128,0': 4320, '32,96,0': 122880, '64,64,0': 69120, '128,0,0': 240}
    require(layer_counts(shell) == expected, 'Leech octad decomposition')
    mixed = shell[np.sum(shell[:, I]**2, axis=1) == 64]
    tails, inverse, counts = np.unique(mixed[:, J], axis=0, return_inverse=True, return_counts=True)
    require(len(tails) == 4320 and np.all(counts == 16), 'fibre cardinalities')
    groups = mixed[np.argsort(inverse.reshape(-1), kind='stable')][:, I].reshape(-1,16,8)
    frames = Counter()
    for heads in groups:
        first = np.argmax(heads != 0, axis=1)
        u = heads[heads[np.arange(16), first] > 0]
        require(u.shape == (8,8) and np.array_equal(u @ u.T, 64*np.eye(8, dtype=int)),
                'orthogonal eight-frame')
        require(np.array_equal(lexsort(heads), lexsort(np.vstack((u,-u)))), 'signed eight-frame')
        frames[lexsort(u).tobytes()] += 1
    require(len(frames) == 135 and set(frames.values()) == {32}, 'frame classes')
    return dict(shell_size=len(shell), profile=expected, fibres=len(tails), frame_classes=len(frames))


def pole_set(d):
    expected = []
    for i,j in itertools.combinations(range(d-24),2):
        for s,t in itertools.product((-8,8), repeat=2):
            p = np.zeros(d-24, dtype=np.int64)
            p[i],p[j] = s,t
            expected.append(p)
    return lexsort(np.asarray(expected))


def check_one(name, shell):
    spec = manifest()['records'][name]
    x, n, den = load_points(ROOT / spec['coordinates'])
    c = certificate(name)
    a, deleted = c['added_integer'], c['deleted_leech_indices']
    rows, ends = c['midpoint_rows'], c['midpoint_endpoints']
    counts = layer_counts(x)
    require(counts == spec['integer_layer_counts'], 'integer layer counts')
    require(layer_counts(shell[deleted]) == spec['deletion_type_counts'], 'shell deletion types')
    bulk = x[np.all(x[:,24:] == 0, axis=1)]
    kept = np.ones(len(shell),dtype=bool)
    kept[deleted] = False
    require(np.array_equal(lexsort(bulk[:,:24]), shell[kept]), 'retained equator')
    poles = x[np.all(x[:,:24] == 0, axis=1)][:,24:]
    require(np.array_equal(lexsort(poles), pole_set(x.shape[1])), 'complete pole set')
    require(np.array_equal(rows, np.flatnonzero(np.sum(a[:,24:]**2,axis=1) == 32)), 'midpoint rows')
    require(ends.shape == (len(rows),2) and np.all((ends>=0)&(ends<len(shell))), 'endpoint indices')
    mid = a[rows]
    p,q = shell[ends[:,0]],shell[ends[:,1]]
    require(np.all(p+q == 2*mid[:,:24]) and np.all(np.sum(p*q,axis=1)==64), 'contact midpoint')
    require(np.all(np.isin(ends,deleted)), 'midpoint endpoints deleted')
    headnorm = np.sum(mid[:,I]**2,axis=1)
    masks = {k:headnorm==i for k,i in [('fibre',32),('row',64),('E8',96),('BW',0)]}
    require(np.all(np.isin(headnorm,[0,32,64,96])), 'unclassified midpoint')
    require(np.array_equal(p[masks['fibre']][:,J],q[masks['fibre']][:,J]), 'fibre bodies')
    require(np.array_equal(p[masks['row']][:,I],q[masks['row']][:,I]), 'row bodies')
    endpoint_sets = {k:set(map(int,np.unique(ends[mask]))) for k,mask in masks.items()}
    edge_lifts = {}
    for k,mask in masks.items():
        _,mult = np.unique(np.sort(ends[mask],axis=1), axis=0, return_counts=True)
        edge_lifts[k] = {str(i):int(m) for i,m in sorted(Counter(map(int,mult)).items())}
    row_new = len(endpoint_sets['row']-endpoint_sets['fibre'])
    outside = set(map(int,deleted)) - set.union(*endpoint_sets.values())

    mixed = np.sum(shell[:,I]**2,axis=1) == 64
    w,fi = np.unique(shell[mixed][:,J],axis=0,return_inverse=True)
    index = {tuple(z):i for i,z in enumerate(w)}
    mids = [index[tuple(z)] for z in mid[masks['fibre']][:,J]]
    cut = np.bincount(fi.reshape(-1)[~kept[mixed]], minlength=len(w))
    added = np.bincount(mids,minlength=len(w))
    states, nums = np.unique(np.column_stack((cut,added)),axis=0,return_counts=True)
    hist = [dict(deleted=int(a),inserted=int(b),fibres=int(freq)) for (a,b),freq in zip(states,nums)]
    detail = json.loads((ROOT / spec['structure']).read_text())
    observed = dict(integer_layers=counts, deletion_types=spec['deletion_type_counts'],
                    fibre_state_histogram=hist,
                    distinct_endpoints_by_layer={k:len(v) for k,v in endpoint_sets.items()},
                    row_endpoints_outside_fibre_layer=row_new,
                    deletions_outside_midpoint_endpoints=len(outside))
    require(all(detail[k] == v for k,v in observed.items()), 'stored layer or endpoint statistics')
    result = dict(status='PASS', **observed, poles=len(poles), midpoint_lifts_per_edge=edge_lifts)
    if name == 'd26':
        result['frame_blocks'] = blocks26.check(shell, x, n, den)
    if name == 'd29':
        rare = a[np.sum(a[:,24:]**2,axis=1)==48]
        require(len(rare)==1 and np.all(rare[:,J]==0), 'exceptional row')
        products = shell @ rare[0,:24]
        hits = np.flatnonzero(products>64)
        require(len(hits)==1 and int(hits[0]) in endpoint_sets['E8'] and products[hits[0]]==96,
                'exceptional shell conflict')
        require(not outside and row_new==0 and len(endpoint_sets['fibre'])==32170
                and len(endpoint_sets['row'])==548 and len(endpoint_sets['E8'])==28,
                'deletion sharing in dimension 29')
        result['exceptional_shell_index'] = int(hits[0])
        result['exceptional_product'] = int(products[hits[0]])
    return result


def check(names=None, reports=None):
    shell = leech_shell().astype(np.int64)
    out = dict(shell=check_shell(shell), records={})
    for name in (names or manifest()['primary_records']):
        out['records'][name] = check_one(name,shell)
        print(name+': structure PASS',flush=True)
    if reports:
        Path(reports).parent.mkdir(parents=True,exist_ok=True)
        Path(reports).write_text(json.dumps(out,indent=2)+'\n')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records',nargs='*')
    parser.add_argument('--report')
    args = parser.parse_args()
    check(args.records,args.report)
