"""Reproduce the geometric comparisons with Kravatskiy's pinned public data."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from common import I, J, ROOT, integer_array, layer_counts, load_points, manifest, require


def compare26(reference_path, reference):
    require(sha256(reference_path.read_bytes()).hexdigest()==reference['reference_kernel_sha256'],
            'dimension-26 published kernel hash')
    # Individual numerators can be large. Normalize with Python integers.
    old = set()
    for line in reference_path.read_text().splitlines():
        text = line.split('#',1)[0].split()
        if not text:
            continue
        row = list(map(int,text))
        require(len(row)==11 and row[-1]>0, 'reference kernel format')
        old.add(tuple(Fraction(v,row[-1]) for v in row[:-1]))
    x,n,q = load_points(ROOT / manifest()['records']['d26']['coordinates'])
    K = I + [24,25]
    fixed = {tuple(map(int,r)) for r in x[np.all(x[:,J]==0,axis=1)][:,K]}
    new = {tuple(Fraction(int(v),int(d)) for v in row) for row,d in zip(n[:,K],q)}
    require(len(old)==340 and len(fixed)==244 and fixed<=old and len(old-fixed)==96
            and len(new)==104 and old.isdisjoint(new), '26D kernel replacement')
    return dict(fixed_exterior=200864, common_interior=len(fixed),
                removed=len(old-fixed), inserted=len(new), gain=len(new)-len(old-fixed))


def compare29(reference_path, reference):
    with np.load(reference_path,allow_pickle=False) as f:
        x = integer_array(f['points'], 'published points')
    require(x.shape==(232157,29) and np.max(np.abs(x))<=8, 'reference dimensions and scale')
    require(sha256(x.astype('<i2').tobytes()).hexdigest()==reference['reference_rows_le_int16_sha256'],
            'dimension-29 published row hash and order')
    before = layer_counts(x)
    require(before==reference['reference_integer_layers'], 'reference layer counts')
    after = manifest()['records']['d29']['integer_layer_counts']
    diff = Counter(after)
    diff.subtract(before)
    shell = sum(count for key,count in diff.items() if key.endswith(',0'))
    midpoints = sum(count for key,count in diff.items() if key.endswith(',32'))
    auxiliary = sum(count for key,count in diff.items() if key.endswith(',64'))
    exceptional, poles = diff['80,0,48'],diff['0,0,128']
    gain = shell+midpoints+auxiliary+exceptional+poles
    require((shell,midpoints,auxiliary,exceptional,poles,gain)==(120,-233,193,-7,0,73),
            '29D comparison by layers')
    return dict(shell=shell,midpoints=midpoints,auxiliary=auxiliary,exceptional=exceptional,
                poles=poles,gain=gain,layer_differences=dict(sorted(diff.items())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel26',type=Path,help='kernel.txt from the published 201204-point witness')
    parser.add_argument('--coordinates29',type=Path,help='published raw row order of the 232157-point witness')
    parser.add_argument('--report',type=Path)
    args = parser.parse_args()
    if args.kernel26 is None and args.coordinates29 is None:
        parser.error('supply at least one published reference file')
    refs = json.loads((ROOT / manifest()['comparison']).read_text())['records']
    result = {'status':'PASS'}
    if args.kernel26:
        result['d26'] = compare26(args.kernel26,refs['d26'])
    if args.coordinates29:
        result['d29'] = compare29(args.coordinates29,refs['d29'])
    report = json.dumps(result,indent=2)+'\n'
    if args.report:
        args.report.write_text(report)
    print(report,end='')
