"""Leech equators, contact midpoints, frame products, and pole layers."""
from collections import defaultdict
from itertools import combinations, product

import numpy as np

from dim25.verify_independent import require, shell_orbits


OCTAD = [0, 2, 4, 5, 6, 10, 11, 23]
REST = [i for i in range(24) if i not in OCTAD]


def norm2(rows):
    a = np.asarray(rows, dtype=np.int64)
    return np.einsum("ij,ij->i", a, a)


def row_keys(rows):
    rows = np.ascontiguousarray(rows, dtype=np.int16)
    return rows.view(np.dtype((np.void, 2 * rows.shape[1]))).ravel()


def unique_rows(rows):
    _, index = np.unique(row_keys(rows), return_index=True)
    return np.ascontiguousarray(rows[index])


class Shell:
    def __init__(self):
        # The sign-orbit generator uses squared norm 32.
        half, _, _, _ = shell_orbits()
        self.rows = 2 * half
        self.index = {v.tobytes(): i for i, v in enumerate(self.rows)}
        a = self.rows[:, OCTAD]
        b = self.rows[:, REST]
        sizes = norm2(a)
        self.pure_a = np.flatnonzero(sizes == 128)
        self.pure_b = np.flatnonzero(sizes == 0)
        mixed = np.flatnonzero(sizes == 64)
        self.by_a, self.by_b = defaultdict(list), defaultdict(list)
        require((len(self.pure_a), len(self.pure_b), len(mixed)) == (240, 4320, 69120),
                "Unexpected shell decomposition")
        for i in mixed:
            self.by_a[a[i].tobytes()].append(i)
            self.by_b[b[i].tobytes()].append(i)
        frames = defaultdict(list)
        for key, indices in self.by_b.items():
            frames[tuple(sorted(a[i].tobytes() for i in indices))].append(key)
        require(len(frames) == 135, "Unexpected number of frames")
        for heads, partners in frames.items():
            for vectors, count in ((heads, 16), (partners, 32)):
                rows = np.array([np.frombuffer(x, dtype=np.int16) for x in vectors])
                require(len(rows) == count and len(set(vectors)) == count, "Frame cardinality")
                gram = rows @ rows.T
                require(np.all((gram == 0) | (gram == 64) | (gram == -64)) and
                        np.all((gram == 64).sum(1) == 1) and np.all((gram == -64).sum(1) == 1),
                        "Signed orthogonal frame")
        self.frame_count = len(frames)

    def endpoints(self, body, octad_norm):
        if octad_norm == 32:
            candidates = self.by_b[body[REST].tobytes()]
        elif octad_norm == 64:
            candidates = self.by_a[body[OCTAD].tobytes()]
        else:
            require(octad_norm in (0, 96), "Unexpected midpoint type")
            candidates = self.pure_a if octad_norm == 96 else self.pure_b
        indices = np.asarray(candidates, dtype=np.intp)
        shell_rows = self.rows[indices]
        # The product with a midpoint equals 96 at either endpoint.
        hits = indices[shell_rows @ body == 96]
        require(len(hits) == 2, "Midpoint lacks its two shell endpoints")
        u, v = self.rows[hits]
        require(np.array_equal(u + v, 2 * body) and int(u @ v) == 64, "Incorrect midpoint")
        return hits


def analyze(rows, shell):
    d = rows.shape[1]
    r = np.ascontiguousarray(rows, dtype=np.int16)
    equator = np.all(r[:, 24:] == 0, axis=1)
    equator_rows = r[equator, :24]
    kept = {shell.index[v.tobytes()] for v in equator_rows}
    require(len(kept) == len(equator_rows), "Repeated equatorial point")
    missing = set(range(len(shell.rows))) - kept
    lifts = r[~equator]
    types = np.stack([norm2(lifts[:, OCTAD]), norm2(lifts[:, REST]), norm2(lifts[:, 24:])], axis=1)
    triples, codes, counts = np.unique(types, axis=0, return_inverse=True, return_counts=True)
    census, mixed, pure = {}, set(), set()
    factor_endpoints = {32: set(), 64: set()}
    for i, (ha, hb, tail) in enumerate(triples):
        census[f"{ha},{hb},{tail}"] = int(counts[i])
        if tail == 32:
            marks = pure if ha in (0, 96) else mixed
            for body in unique_rows(lifts[codes == i, :24]):
                endpoints = tuple(map(int, shell.endpoints(body, ha)))
                marks.update(endpoints)
                if ha in factor_endpoints:
                    factor_endpoints[ha].update(endpoints)
    require(mixed.isdisjoint(pure) and (mixed | pure) <= missing,
            "A midpoint endpoint is retained")
    if d in (29, 30):
        # A four-to-eight replacement in the coordinate frame, with one fixed partner.
        partner = np.zeros(16, dtype=np.int16)
        partner[0] = 8
        u, v = np.zeros((2, 8), dtype=np.int16)
        u[1], v[6] = -8, -8
        tails = {29: ((0, -4, 4, 0, 0), (0, -4, -4, 0, 0)),
                 30: ((0, 0, 0, -4, 0, 4), (0, 0, 0, -4, 0, -4))}
        coordinate_keys = {x.tobytes() for x in lifts}
        for mid, tail in zip(((u + v)//2, (u - v)//2), tails[d]):
            for s, t in product((-1, 1), repeat=2):
                w = np.zeros(d, dtype=np.int16)
                w[OCTAD], w[REST], w[24:] = s*mid, partner, t*np.asarray(tail)
                require(w.tobytes() in coordinate_keys, "Missing lift from the displayed local replacement")
        require(missing == mixed | pure, "Missing equatorial point unaccounted for")
        poles = {tuple(x) for x in lifts[np.all(lifts[:, :24] == 0, axis=1), 24:]}
        expected = set()
        for i, j in combinations(range(d - 24), 2):
            for s, t in product((-8, 8), repeat=2):
                v = [0] * (d - 24)
                v[i], v[j] = s, t
                expected.add(tuple(v))
        require(poles == expected, "Incorrect pole layer")
    if d == 29:
        extra = lifts[types[:, 0] == 80]
        _, mult = np.unique(row_keys(extra[:, :24]), return_counts=True)
        require(len(mult) == 4 and np.all(mult == 2), "Exceptional octad heads")
    return {"equatorial": len(kept), "deleted": len(missing), "off_equatorial_integral": len(lifts),
            "layers_by_squared_norms": census, "mixed_midpoint_endpoints": len(mixed),
            "pure_midpoint_endpoints": len(pure), "mixed_shell_frames": shell.frame_count,
            "endpoints_of_octad_block_midpoints": len(factor_endpoints[32]),
            "endpoints_of_complementary_block_midpoints": len(factor_endpoints[64]),
            "endpoints_shared_between_mixed_midpoint_families": len(factor_endpoints[32] & factor_endpoints[64])}
