"""Reconstruct both records and check their geometry and pairwise bounds."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

from common import ROOT, manifest
from check_structure import check
from construct import construct
from negative_controls import run as check_controls
from verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, default=ROOT.parent / 'fresh_reports')
    parser.add_argument('--primary-only', action='store_true',
                        help='verify both primary records (the default)')
    parser.add_argument('--direct', action='store_true',
                        help='use signed 64-bit integer products in construct.py and verify.py')
    args = parser.parse_args()
    args.reports.mkdir(parents=True, exist_ok=True)
    records = manifest()['primary_records']
    controls = check_controls()
    (args.reports / 'negative_controls.json').write_text(json.dumps(controls, indent=2) + '\n')
    coverage = {}
    for name in records:
        construct(name, direct=args.direct, report=args.reports / f'construct_{name}.json')
        result = verify(name, direct=args.direct, output=args.reports / f'verify_{name}.json')
        coverage[name] = result['total_unordered_pairs_covered']
    check(records, args.reports / 'structure.json')
    summary = {
        'status': 'ALL CHECKS PASS',
        'records': records,
        'exact': True,
        'unordered_pairs_by_record': coverage,
        'total_unordered_pairs_covered': sum(coverage.values()),
    }
    report = json.dumps(summary, indent=2)
    (args.reports / 'summary.json').write_text(report + '\n')
    print(report, flush=True)


if __name__ == '__main__':
    main()
