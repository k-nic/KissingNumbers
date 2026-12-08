"""Check the four chamber subspaces and their marked rays."""
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def signed_rows(rows):
    require(rows.ndim == 2 and rows.shape[1] == 26 and rows.dtype.kind == "i",
            "Expected signed integer coordinates in dimension 26")
    return np.ascontiguousarray(rows, dtype=np.int64)


def dot(a, b):
    return sum(int(x)*int(y) for x, y in zip(a, b))


def check_labels(fixed, rays, path):
    full = np.vstack((fixed, rays))
    with np.load(path, allow_pickle=False) as meta:
        frame, subs = meta["frame"].astype(np.int64), meta["supports"]
        new = meta["result_labels"]
        cores, guards = meta["central_rows"], meta["guard_rows"]
        pairs, roots = meta["split_pairs"], signed_rows(meta["split_anchors"])
        anchors = signed_rows(meta["guard_anchors"])
    require(frame.shape == (10, 26) and np.array_equal(frame @ frame.T, 128*np.eye(10)), "Invalid frame")
    require(subs.shape == (4, 5) and np.all((subs >= 0) & (subs < 10)) and
            all(len(set(group)) == 5 for group in subs.tolist()), "Invalid supports")
    require(new.shape == (214,) and np.all(np.isin(new, [-1, 0, 1, 2, 3])), "Result labels")
    require(cores.shape == (4, 32) and guards.shape == (86,), "Label sizes")
    require(np.array_equal(np.sort(np.r_[cores.ravel(), guards]), np.arange(len(fixed), len(full))),
            "Central and guard rows do not partition the rays")
    require(pairs.shape == (64, 3) and roots.shape == (64, 26) and
            len(set(pairs[:, 1].tolist())) == len(set(pairs[:, 2].tolist())) == 64, "Split indices")
    require(anchors.shape == (86, 26) and np.all(anchors[:, 24:] == 0) and
            np.all((np.abs(anchors) <= 11)) and np.all((anchors*anchors).sum(axis=1) == 128),
            "Expected norm-128 equatorial anchors")
    require(np.all(frame[:8, 24:] == 0) and np.all(frame[8:, :24] == 0),
            "Frame factors")
    require(np.all(subs[:, :4] < 8) and np.all(subs[:, 4] >= 8), "Chamber axis order")
    require(len({tuple(x) for x in anchors}) == 86, "Distinct guard anchors")
    guard_at = {int(row): i for i, row in enumerate(guards)}
    require(np.all(new[guards-len(fixed)] == -1), "Guard label")
    for k, group in enumerate(cores):
        require(np.all(new[group-len(fixed)] == k), "Central label")
        selected = np.flatnonzero(pairs[:, 0] == k)
        require(len(selected) == 16 and np.all(np.isin(pairs[selected, 1], group)), "Chamber split count")
        split = set(map(int, pairs[selected, 1]))
        corners = set()
        for i in group:
            h = [dot(full[i], axis) for axis in frame]
            scores = [sum(h[j]**2 for j in sub) for sub in subs]
            require(all(scores[k] > scores[t] for t in range(4) if t != k), "Chamber projection")
            if i not in split:
                require(1000*scores[k] > 996*128*dot(full[i], full[i]), "Corner projection")
                require(all(h[j] != 0 for j in subs[k, :4]), "Zero corner sign")
                corners.add(tuple(h[j] > 0 for j in subs[k, :4]))
        require(len(corners) == 16, "Four-axis corner sign patterns")
        for j in selected:
            _, a, b = pairs[j]
            require(int(b) in guard_at and np.array_equal(roots[j], anchors[guard_at[int(b)]]),
                    "Split anchor mismatch")
            for row in (full[a], full[b]):
                v = dot(row, roots[j])
                require(v > 0 and (100*v)**2 > 83**2 * 128 * dot(row, row), "Split-to-owner angle")


