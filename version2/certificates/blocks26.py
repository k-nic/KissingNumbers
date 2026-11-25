"""Check the 26-dimensional construction from the 27-dimensional section and a 26-row template."""
import itertools
import json
from fractions import Fraction

import numpy as np

from common import I, J, ROOT, canonical_rationals, integer_array, lexsort, require
from construct import conflict_set


def check(v, x, numerators, denominators):
    spec = json.loads((ROOT / 'data/d26_blocks.json').read_text())
    K = I + [24, 25]
    require(spec['kernel_coordinate_indices'] == K, '26D coordinate frame')
    frame = integer_array(np.asarray(spec['frame_rows']), 'ten frame vectors')
    require(frame.shape == (10, 10) and np.max(np.abs(frame)) <= 8 and
            np.array_equal(frame @ frame.T, 128 * np.eye(10, dtype=int)), 'frame Gram matrix')

    # The section rows already have their middle tail coordinate removed.
    with np.load(ROOT / 'data/d26_section.npz', allow_pickle=False) as data:
        section = integer_array(data['section'], 'section rows')
    require(section.shape == (9028, 26) and np.all(np.sum(section**2, axis=1) == 128),
            'section cardinality or norm')
    empty = np.empty((0, 26), dtype=np.int64)
    removed = conflict_set(v, section, empty, np.empty(0, dtype=np.int64))
    baseline = np.vstack((np.pad(np.delete(v, removed, axis=0), ((0, 0), (0, 2))), section))
    outside = np.any(baseline[:, J] != 0, axis=1)
    exterior = baseline[outside]
    require(len(baseline) == 201172 and len(exterior) == 200864, 'section and exterior counts')
    require(np.array_equal(lexsort(exterior), lexsort(x[np.any(x[:, J] != 0, axis=1)])),
            'final exterior differs from section')
    require(not np.any(numerators[:, J]), 'nonintegral row outside ten-dimensional subspace')
    projections = np.unique(exterior[:, K], axis=0)
    require(len(projections) == 2601, 'number of exterior projections')
    axis_products = projections @ frame.T
    require(np.max(np.abs(axis_products)) <= 64, 'exterior versus axes')

    template = integer_array(np.asarray(spec['template_numerators_and_denominators']), 'template')
    require(template.shape == (26, 6), 'template size')
    T = [tuple(Fraction(int(n), int(row[-1])) for n in row[:-1]) for row in template
         if row[-1] > 0]
    require(len(set(T)) == len(T) == 26, 'template duplicates or nonpositive denominators')
    require(all(sum(t*t for t in row) == 1 and max(map(abs, row)) <= Fraction(1, 2) for row in T),
            'template norms and coordinate bound')
    products = [sum(vv*ww for vv, ww in zip(u, w)) for u, w in itertools.combinations(T, 2)]
    require(max(products) == Fraction(1, 2), 'template maximum inner product')

    quads, quints = spec['four_coordinate_supports'], spec['five_coordinate_supports']
    require(len(quads) == 14 and len(quints) == 4, 'support counts')
    supports = quads + quints
    for s, size in zip(supports, [4] * 14 + [5] * 4):
        require(len(s) == size and sorted(set(s)) == s and 0 <= s[0] <= s[-1] < 10,
                'frame support indices')
        require(np.max(np.abs(axis_products[:, s]).sum(axis=1)) <= 128, 'exterior versus block')
    require(max(len(set(a) & set(b)) for a, b in itertools.combinations(supports, 2)) == 2,
            'block support intersections')

    cubes = []
    signs = np.array(list(itertools.product((-1, 1), repeat=4)), dtype=np.int64)
    for support in quads:
        sums = signs @ frame[support]
        require(np.all(sums % 2 == 0), 'half-sum not integral')
        cubes.append(sums // 2)
    fixed = np.vstack([frame, -frame, *cubes])
    require(np.array_equal(lexsort(fixed), lexsort(x[~np.any(x[:, J] != 0, axis=1)][:, K])),
            'signed axes and cubes differ from supplied points')
    lifted = np.vstack([template[:, :5] @ frame[s] for s in quints])
    q = np.tile(template[:, 5], len(quints))
    require(np.array_equal(canonical_rationals(lifted, q),
                           canonical_rationals(numerators[:, K], denominators)), 'four template copies')
    return dict(starting_section=len(baseline), section_off_equator=len(section),
                starting_interior=len(baseline)-len(exterior), fixed_exterior=len(exterior),
                exterior_projections=len(projections), signed_axes=20, cubes=len(quads),
                five_dimensional_copies=len(quints), template_size=len(T),
                template_contact_pairs=products.count(Fraction(1, 2)),
                final_interior=len(fixed)+len(lifted),
                largest_reduced_denominator=int(canonical_rationals(lifted, q)[:, -1].max()))
