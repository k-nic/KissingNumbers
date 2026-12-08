"""Exact audit of a rationally rotated Leech-circle certificate in dimension 25.

Run with Python 3.10+ and NumPy. Only the certificate JSON is read.
"""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb, isqrt
from pathlib import Path

import numpy as np


RAD = (1, 2, 3, 6)
SCALE = 1 << 28
LIMIT = 16
# Check an additional 1/20000 margin on the indicated pair classes.
MARGIN_DEN = 20_000
MARGIN_NUM = LIMIT * MARGIN_DEN - 1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(x):
    if type(x) is int:
        return x
    if isinstance(x, str):
        digits = x[1:] if x.startswith('-') else x
        if digits and digits.isascii() and digits.isdecimal():
            return int(x)
    raise ValueError('Expected a decimal integer')


def vector(row, length):
    require(isinstance(row, list) and len(row) == length, 'Wrong vector length')
    return tuple(integer(x) for x in row)


def binary_span(generators):
    words = {0}
    for g in generators:
        if g not in words:
            words.update([w ^ g for w in words])
    return sorted(words)


def coordinate_signs(masks):
    bits = (np.asarray(masks, dtype=np.uint32)[:, None] >>
            np.arange(24, dtype=np.uint32)) & 1
    return 1 - 2 * bits.astype(np.int16)


def shell_orbits():
    # A single group acts on all three families by changing coordinate signs.
    g = sum(1 << j for j in (0, 2, 4, 5, 6, 10, 11))
    multiples = [g << j for j in range(12)]
    basis = [b | ((b.bit_count() % 2) << 23) for b in multiples]
    code = binary_span(basis)
    require(Counter(w.bit_count() for w in code) ==
            {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}, 'Incorrect code weights')
    parts = []
    for i, j in combinations(range(24), 2):
        support = (1 << i) | (1 << j)
        masks = binary_span(b & support for b in basis)
        require(len(masks) == 4, 'Incomplete two-coordinate sign orbit')
        p = np.zeros(24, dtype=np.int16)
        p[[i, j]] = 4
        parts.append(coordinate_signs(masks) * p)
    for octad in (w for w in code if w.bit_count() == 8):
        masks = binary_span(b & octad for b in basis)
        require(len(masks) == 128 and all(w.bit_count() % 2 == 0 for w in masks),
                'Incomplete even-sign octad orbit')
        p = np.array([2 * ((octad >> j) & 1) for j in range(24)], dtype=np.int16)
        parts.append(coordinate_signs(masks) * p)
    signs = coordinate_signs(code)
    for j in range(24):
        p = np.ones(24, dtype=np.int16)
        p[j] = -3
        parts.append(signs * p)
    rows = np.vstack(parts)
    sizes = np.array([len(orbit) for orbit in parts], dtype=np.int64)
    starts = np.cumsum(sizes) - sizes
    require(rows.shape == (196560, 24) and int(np.max(abs(rows))) == 4,
            'Incorrect shell shape or coordinate bound')
    require(np.all((rows * rows).sum(axis=1) == 32), 'Incorrect shell norm')
    index = {row.tobytes(): i for i, row in enumerate(rows)}
    require(len(index) == len(rows), 'Duplicate shell point')
    return rows, sizes, starts, index


def shell_index(row, index):
    require(all(-4 <= v <= 4 for v in row), 'Endpoint exceeds shell coordinate range')
    key = np.asarray(row, dtype=np.int16).tobytes()
    require(key in index, 'Endpoint is absent from the reconstructed shell')
    return index[key]


def shell_certificate(shell, sizes, starts, removed):
    # The representative is the first member (the zero sign mask) of each orbit.
    # Every intermediate int16 dot sum has magnitude <= 24*4*4 = 384.
    degrees = []
    for start in range(0, len(starts), 24):
        ids = starts[start:start + 24]
        dots = shell[ids] @ shell.T
        dots[np.arange(len(ids)), ids] = -33
        require(int(dots.max()) <= LIMIT, 'Shell pair exceeds the cap')
        degrees.extend(np.count_nonzero(dots == LIMIT, axis=1).tolist())
    all_degrees = np.repeat(np.array(degrees, dtype=np.int64), sizes)
    full_twice = int(all_degrees.sum())
    deleted = shell[removed]
    internal_twice = 0
    for start in range(0, len(deleted), 64):
        dots = deleted[start:start + 64] @ deleted.T
        internal_twice += int(np.count_nonzero(dots == LIMIT))
    require(full_twice % 2 == 0 and internal_twice % 2 == 0, 'Invalid edge parity')
    # Subtract all deleted vertices' degrees, then add back internal deleted edges once.
    retained_edges = (full_twice // 2 - int(all_degrees[removed].sum())
                      + internal_twice // 2)
    return retained_edges, full_twice // 2


def product(a, b):
    # Basis indices are two-bit masks for the generators sqrt(2) and sqrt(3).
    c = [0] * 4
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            c[i ^ j] += u * v * RAD[i & j]
    return tuple(c)


def algebraic_dot(a, b):
    gram = a.T @ b  # dtype=object uses Python integers throughout.
    c = [0] * 4
    for i in range(4):
        for j in range(4):
            c[i ^ j] += int(gram[i, j]) * RAD[i & j]
    return tuple(c)


@lru_cache(maxsize=None)
def root_floors(bits):
    return tuple(isqrt(k << (2 * bits)) for k in RAD)


def bracket(coeff, bits):
    """Bounds for 2**bits times a field element, with integer endpoints."""
    a, b, c, d = map(int, coeff)
    _, r2, r3, r6 = root_floors(bits)
    lower_roots = (a << bits) + b * r2 + c * r3 + d * r6
    return (lower_roots + min(0, b) + min(0, c) + min(0, d),
            lower_roots + max(0, b) + max(0, c) + max(0, d))


def sign(coeff):
    # The four basis elements are linearly independent over the rationals.
    if not any(coeff):
        return 0
    bits = 64
    while True:
        lo, hi = bracket(coeff, bits)
        if lo >= 0:
            return 1
        if hi <= 0:
            return -1
        bits *= 2


def compare(num, den, target_num, target_den=1):
    diff = [target_den * a for a in num]
    diff[0] -= den * target_num
    return sign(diff)


@dataclass
class Point:
    coefficients: np.ndarray
    denominator: int
    grid: np.ndarray


def make_point(coords, denominator):
    require(denominator > 0, 'Nonpositive denominator')
    a = np.array(coords, dtype=object)
    require(a.shape == (25, 4), 'Wrong algebraic coordinate dimensions')
    require(algebraic_dot(a, a) == (32 * denominator**2, 0, 0, 0),
            'Incorrect exact exceptional norm')
    div = denominator << 192
    grid = []
    for v in a:
        lo, hi = bracket(v, 192)
        # Round the midpoint of the enclosure, then certify its absolute error.
        m = ((lo + hi) * SCALE + div) // (2 * div)
        require((m - 1) * div <= lo * SCALE <= hi * SCALE <= (m + 1) * div,
                'Dyadic coordinate enclosure failed')
        grid.append(m)
    require(sum(m * m for m in grid) <= (6 * SCALE)**2, 'Dyadic norm bound failed')
    return Point(a, denominator, np.array(grid, dtype=np.int64))


def phases(k, j, p, q):
    if j == 0 and k == 0:
        co, si = (0, 3, 1, 0), (3, 0, 0, -1)
    elif j == 0:
        co, si = (6, 0, 0, 0), (0, 0, 0, 0)
    else:
        co, si = (0, 0, -2, 0), (0, 0, 0, 2 if j == 1 else -2)
    x, y = q*q - p*p, 2*p*q
    c = tuple(x*a - y*b for a, b in zip(co, si))
    s = tuple(y*a + x*b for a, b in zip(co, si))
    h = 6 * (q*q + p*p)
    norm = tuple(a+b for a, b in zip(product(c, c), product(s, s)))
    require(norm == (h*h, 0, 0, 0), 'Circle phase is not a unit complex number')
    return c, s, h


def construct(cert, shell, index):
    q = integer(cert['rotation_half_tangent_denominator'])
    require(q > 0, 'Nonpositive half-tangent denominator')
    params = list(map(integer, cert['rotation_half_tangent_numerators']))
    require(len(params) == 3 * sum(len(cl['owners']) for cl in cert['classes']),
            'Incorrect number of half-tangent parameters')
    points, circles, classes = [], [], []
    removed = np.zeros(len(shell), dtype=bool)
    for k, group in enumerate(cert['classes']):
        v = vector(group['shift'], 24)
        require(sum(a*a for a in v) == 48, 'Wrong circle shift norm')
        for row in group['owners']:
            u = vector(row, 24)
            w = tuple(a+b for a, b in zip(u, v))
            iu, iw = shell_index(u, index), shell_index(w, index)
            removed[[iu, iw]] = True
            require(sum(a*b for a, b in zip(u, v)) == -24, 'Invalid circle endpoints')
            kinds = []
            for j in range(3):
                c, s, h = phases(k, j, params[len(points)], q)
                coords = []
                for a, b in zip(u, v):
                    term = [b * item for item in c]
                    term[0] += (2*a+b)*h
                    coords.append(term)
                coords.append(product((0, 0, 4, 0), s))
                points.append(make_point(coords, 2*h))
                if any(s):
                    kinds.append(0)  # Open segment between the two equatorial endpoints.
                else:
                    require(c in ((h, 0, 0, 0), (-h, 0, 0, 0)), 'Invalid endpoint phase')
                    kinds.append(1 if c[0] > 0 else -1)
            circles.append((iu, iw, kinds))
            classes.append(k)
    for key in ('local_owners', 'new_owners'):
        for row in cert.get(key, []):
            removed[shell_index(vector(row, 24), index)] = True
    for vec in cert['small']:
        num = vector(vec['numerator'], 25)
        points.append(make_point([(a, 0, 0, 0) for a in num], integer(vec['denominator'])))
    return points, circles, np.array(classes), removed


def circle_shell_contacts(shell, kept, circles):
    contacts = 0
    degree_histogram = Counter()
    for start in range(0, len(circles), 16):
        block = circles[start:start+16]
        left = shell[[c[0] for c in block]] @ kept.T
        right = shell[[c[1] for c in block]] @ kept.T
        require(max(int(left.max()), int(right.max())) <= LIMIT,
                'Retained point violates a circle endpoint bound')
        on_left, on_right = left == LIMIT, right == LIMIT
        both = np.count_nonzero(on_left & on_right, axis=1)
        for i, (_, _, kinds) in enumerate(block):
            for kind, multiplicity in Counter(kinds).items():
                degree = int(both[i])
                if kind == -1:
                    degree = int(np.count_nonzero(on_left[i]))
                elif kind == 1:
                    degree = int(np.count_nonzero(on_right[i]))
                contacts += degree * multiplicity
                degree_histogram[degree] += multiplicity
    return contacts, dict(sorted(degree_histogram.items()))


def rational_shell_audit(kept, pts):
    # Each coordinate of SCALE*x differs from its grid integer by at most one.
    if not pts:
        return 0, 0, 0
    require(24 * 4 * (6*SCALE + 1) < 2**63, 'Potential shell/rational overflow')
    l1 = np.abs(kept).sum(axis=1)
    grid = np.stack([p.grid[:24] for p in pts])
    contacts = margin_failures = exact_checks = 0
    threshold = MARGIN_NUM * SCALE // MARGIN_DEN
    for start in range(0, len(kept), 2048):
        rows = kept[start:start+2048].astype(np.int64)
        upper = rows @ grid.T + l1[start:start+len(rows), None]
        for i, j in zip(*np.nonzero(upper > threshold)):
            p = pts[j]
            numerator = sum(int(a)*int(b) for a, b in zip(rows[i], p.coefficients[:24, 0]))
            require(numerator <= LIMIT * p.denominator, 'Rational/shell conflict')
            contacts += int(numerator == LIMIT * p.denominator)
            margin_failures += int(numerator * MARGIN_DEN > MARGIN_NUM * p.denominator)
            exact_checks += 1
    return contacts, margin_failures, exact_checks


def exceptional_audit(points, circle_classes):
    grid = np.stack([p.grid for p in points])
    l1 = np.abs(grid).sum(axis=1)
    # Cauchy-Schwarz bounds every partial signed dot sum by (6*SCALE)**2.
    # The l1 norm is at most 5*6*SCALE in dimension 25.
    require((6*SCALE)**2 + 60*SCALE + 25 < 2**63, 'Potential signed integer overflow')
    require(int(l1.max()) <= 30*SCALE, 'Unexpected grid l1 norm')
    threshold = MARGIN_NUM * SCALE**2 // MARGIN_DEN
    cap = LIMIT * SCALE**2
    ci = np.full(len(points), -1, dtype=np.int64)
    cl = np.full(len(points), -1, dtype=np.int64)
    n = 3 * len(circle_classes)
    ci[:n] = np.repeat(np.arange(len(circle_classes)), 3)
    cl[:n] = np.repeat(circle_classes, 3)
    contacts = margin_failures = nonstructural = exact_checks = 0
    for start in range(0, len(points), 64):
        part = grid[start:start+64]
        upper = part @ grid.T + l1[None, :] + l1[start:start+len(part), None] + 25
        for k, bounds in enumerate(upper):
            i = start + k
            js = np.arange(i+1, len(points))
            # Extra slack is tested on all but different circles in the same class.
            structural = (ci[i] != -1) & (cl[js] == cl[i]) & (ci[js] != ci[i])
            nonstructural += int(np.count_nonzero(~structural))
            candidates = (bounds[js] >= cap) | ((~structural) & (bounds[js] > threshold))
            for loc in np.flatnonzero(candidates):
                j = js[loc]
                a, b = points[i], points[j]
                den = a.denominator * b.denominator
                dot = algebraic_dot(a.coefficients, b.coefficients)
                cmp = compare(dot, den, LIMIT)
                require(cmp <= 0, f'Exceptional pair {i+1}, {j+1} exceeds 16')
                contacts += int(cmp == 0)
                if not structural[loc]:
                    margin_failures += int(compare(dot, den, MARGIN_NUM, MARGIN_DEN) > 0)
                exact_checks += 1
    return contacts, nonstructural, margin_failures, exact_checks


def simple_witness(index, removed):
    supports = []
    for j in range(1, 24):
        v = tuple(4 if k in (0, j) else 0 for k in range(24))
        if not removed[shell_index(v, index)]:
            supports.append([1, j+1])
        if len(supports) == 2:
            return supports
    raise ValueError('Expected two retained positive shell vectors sharing coordinate 1')


def verify(path):
    raw = path.read_bytes()
    cert = json.loads(raw)
    shell, sizes, starts, index = shell_orbits()
    pts, circles, classes, removed = construct(cert, shell, index)
    kept = shell[~removed]
    total = len(kept) + len(pts)
    require(total == integer(cert['points']), 'Point count differs from the certificate')
    shell_contacts, full_shell_contacts = shell_certificate(shell, sizes, starts, removed)
    cir_contacts, circle_degrees = circle_shell_contacts(shell, kept, circles)
    n = 3 * len(circles)
    sm_contacts, sm_margin, sm_exact = rational_shell_audit(kept, pts[n:])
    ex_contacts, nonstruct, ex_margin, ex_exact = exceptional_audit(pts, classes)
    pair_classes = {
        'retained_shell__retained_shell': (comb(len(kept), 2), shell_contacts),
        'retained_shell__circle': (len(kept)*n, cir_contacts),
        'retained_shell__rational': (len(kept)*(len(pts)-n), sm_contacts),
        'exceptional__exceptional': (comb(len(pts), 2), ex_contacts),
    }
    require(sum(count for count, _ in pair_classes.values()) == comb(total, 2),
            'Incomplete unordered-pair partition')
    return {
        'result': 'PASS',
        'certificate_sha256': hashlib.sha256(raw).hexdigest(),
        'dimension': 25, 'points': total, 'squared_norm': 32,
        'maximum_distinct_inner_product': 16, 'unit_maxdot': '1/2',
        'shell_points_before_deletions': len(shell), 'deleted_shell_points': int(removed.sum()),
        'retained_shell_points': len(kept), 'shell_sign_orbits': len(sizes),
        'full_shell_pairs_at_16_before_deletions': full_shell_contacts,
        'circles_per_class': [int(np.count_nonzero(classes == k)) for k in range(len(cert['classes']))],
        'circle_points': n, 'additional_rational_points': len(pts)-n,
        'circle_point_counts_by_number_of_retained_shell_contacts': circle_degrees,
        'unordered_pairs': comb(total, 2),
        'pairs_at_16': sum(e for _, e in pair_classes.values()),
        'pair_classes': {k: {'pairs': p, 'at_16': e} for k, (p, e) in pair_classes.items()},
        'exact_equality_witness_positive_4_supports_one_based': simple_witness(index, removed),
        'exceptional_pairs_escalated_to_exact_field_comparison': ex_exact,
        'rational_shell_pairs_escalated_to_exact_rational_comparison': sm_exact,
        'additional_margin_check': {
            'unscaled_threshold': f'16 - 1/{MARGIN_DEN}',
            'scope': 'every rational/shell pair and every exceptional pair except different circles of one class',
            'pairs': len(kept)*(len(pts)-n) + nonstruct,
            'pairs_above_threshold': sm_margin + ex_margin,
        },
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path, nargs='?',
                        default=Path(__file__).parent / 'exact.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = json.dumps(verify(args.certificate), indent=2) + '\n'
    print(report, end='')
    if args.output:
        args.output.write_text(report, encoding='utf-8')
