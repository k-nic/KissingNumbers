"""Verify the four kissing configurations, their coordinates and their geometric counts."""
import argparse
from hashlib import sha256
import json
from math import comb, isqrt
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from dim25 import verify_independent as exact25
from dim25.unit_coordinates import unit_coordinates
from dim26.chambers import check_labels
from structure import Shell, analyze, norm2

ROOT = Path(__file__).resolve().parent
SIZES = {25: 197595, 26: 201236, 29: 232392, 30: 249300}
require = exact25.require


def verify25():
    folder = ROOT / "dim25"
    path = folder / "exact.json"
    cert = json.loads(path.read_bytes())
    report = exact25.verify(path)
    require(report["points"] == SIZES[25] and report["pairs_at_16"] > 0, "Dimension 25 cardinality or contact")
    reconstructed = unit_coordinates(path)
    with np.load(folder / "r25_197595_unit.npz", allow_pickle=False) as data:
        floats = data["X"]
        require(data["certificate_sha256"].item() == sha256(path.read_bytes()).hexdigest()
                and data["parent_certificate_sha256"].item() == cert["parent_certificate_sha256"],
                "Dimension 25 provenance hashes")
        require(floats.dtype == np.float64 and floats.shape == (SIZES[25], 25)
                and floats.tobytes() == reconstructed.tobytes(), "Rounded coordinates differ")
    require([len(group["owners"]) for group in cert["classes"]] == [552, 286, 133]
            and len(cert["local_owners"]) == 59 and len(cert["small"]) == 123,
            "Dimension 25 layer counts")
    # The first three rational rows are auxiliary, followed by two deformed
    # heads for each of 59 distinct deleted roots and two further auxiliaries.
    owners = cert["local_owners"]
    closest = []
    for r in cert["small"][3:121]:
        body = list(map(int, r["numerator"][:24]))
        products = [sum(a*b for a, b in zip(body, u)) for u in owners]
        largest = max(products)
        require(products.count(largest) == 1, "Ambiguous split owner")
        closest.append(products.index(largest))
    require(Counter(closest) == Counter({i: 2 for i in range(59)})
            and closest[::2] == closest[1::2], "Incorrect split pairs")
    report["split_owners"] = 59
    report["auxiliary_rational_points"] = 5
    special = cert["small"][-1]
    n = [107] * 24 + [-360]
    n[1] = 351
    require(list(map(int, special["numerator"])) == n and int(special["denominator"]) == 127,
            "Dimension 25 auxiliary point")
    report["binary64_coordinates_reproduced"] = True
    return report


def integral_block_contacts(left, right, within, unsigned):
    """Count contacts, testing only earlier indices in a triangular block."""
    contacts = 0
    for start in range(0, len(left), 512):
        stop = min(start + 512, len(left))
        end = stop if within else len(right)
        for j in range(0, end, 8192):
            last = min(j + 8192, end)
            dots = left[start:stop] @ right[j:last].T
            if unsigned:
                np.abs(dots, out=dots)
            if within and last > start:
                # Ignore the diagonal and upper triangle, including within a boundary tile.
                for i in range(max(0, j - start), stop - start):
                    dots[i, max(0, start + i - j):] = -129
                if j > start:
                    dots[:j-start] = -129
            require(dots.max() <= 64, "Integral inner product exceeds 64")
            contacts += int(np.count_nonzero(dots == 64))
    return contacts


def integral_pairs(rows):
    require(rows.ndim == 2 and rows.dtype.kind == "i", "Signed integer coordinate matrix required")
    require(np.all((rows >= -11) & (rows <= 11)) and np.all(norm2(rows) == 128),
            "Invalid norm-128 row")
    # Orient a line by its first nonzero coordinate and record the two possible signs.
    signs = {}
    for row in rows.astype(np.int8):
        positive = row[np.flatnonzero(row)[0]] > 0
        key = (row if positive else -row).tobytes()
        mask = 1 if positive else 2
        old = signs.get(key, 0)
        require(old & mask == 0, "Duplicate integral row")
        signs[key] = old | mask
    paired, singles = [], []
    for key, mask in signs.items():
        v = np.frombuffer(key, dtype=np.int8)
        if mask == 3:
            paired.append(v)
        else:
            singles.append(v if mask == 1 else -v)
    d = rows.shape[1]
    p = np.asarray(paired, dtype=np.float32).reshape(-1, d)
    s = np.asarray(singles, dtype=np.float32).reshape(-1, d)
    m, n = len(p), len(s)
    # The sum of absolute products is <= 128 by Cauchy-Schwarz.
    # IEEE binary32 therefore represents every product and partial sum exactly.
    require(4*comb(m, 2) + 2*m*n + comb(n, 2) + m == comb(len(rows), 2), "Integral pair coverage")
    contacts = 2 * integral_block_contacts(p, p, within=True, unsigned=True)
    contacts += integral_block_contacts(p, s, within=False, unsigned=True)
    contacts += integral_block_contacts(s, s, within=True, unsigned=False)
    require(contacts > 0, "Maximum is not attained")
    return contacts, m


def check_rays(fixed, rays):
    p, q = 499999955, 1000000000
    require(rays.dtype.kind == "i" and rays.shape == (214, 26), "Invalid ray array")
    directions = [tuple(map(int, row)) for row in rays]
    lengths = [sum(a*a for a in v) for v in directions]
    require(min(lengths) > 0, "Zero ray")
    largest = max(max(map(abs, v)) for v in directions)
    require(26 * int(np.abs(fixed).max()) * largest < 2**63, "64-bit dot product could overflow")
    bounds = [isqrt(128 * p*p * a) // q for a in lengths]
    require(max(bounds) < 2**63, "Integer threshold does not fit")
    bounds = np.asarray(bounds, dtype=np.int64)
    for j in range(0, len(fixed), 2048):
        dots = rays @ fixed[j:j+2048].astype(np.int64).T
        require(np.all(dots <= bounds[:, None]), "Fixed/ray inner product exceeds the bound")
    for i, u in enumerate(directions):
        for j in range(i):
            dot = sum(a*b for a, b in zip(u, directions[j]))
            require(dot <= 0 or (q*dot)**2 <= p*p*lengths[i]*lengths[j], "Ray/ray bound exceeded")
    return f"{p}/{q}"


def verify_lift(d, shell):
    folder = ROOT / f"dim{d}"
    path = folder / f"coordinates{d}_{SIZES[d]}.npz"
    report = {"result": "PASS", "dimension": d, "points": SIZES[d]}
    with np.load(path, allow_pickle=False) as data:
        if d == 26:
            fixed, rays = data["fixed_integer"], data["integer_rays"]
            require(fixed.shape == (201022, d) and len(fixed) + len(rays) == SIZES[d], "Dimension 26 size")
            require(np.all(np.any(rays[:, 24:] != 0, axis=1)), "Equatorial general ray")
            bound = check_rays(fixed, rays)
            check_labels(fixed, rays, folder / "chambers.npz")
            with np.load(folder / "chambers.npz", allow_pickle=False) as metadata:
                for a in metadata["guard_anchors"]:
                    require(np.asarray(a[:24], dtype=np.int16).tobytes() in shell.index, "Guard anchor outside shell")
            report.update(general_rays=len(rays), central_rays=128, guards=86, marked_splits=64,
                          maximum_cosine_involving_a_ray_at_most=bound)
        else:
            require(int(data["squared_norm"]) == 128 and int(data["inner_product_limit"]) == 64,
                    "Coordinate scale")
            fixed = data["points"]
            require(fixed.shape == (SIZES[d], d), f"Dimension {d} size")
    contacts, antipodes = integral_pairs(fixed)
    report.update(analyze(fixed, shell))
    report.update(unordered_pairs=comb(SIZES[d], 2), unit_maxdot="1/2", contacts=contacts,
                  antipodal_pairs_among_integral_rows=antipodes, coordinate_file_sha256=sha256(path.read_bytes()).hexdigest())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, nargs="+", choices=list(SIZES), default=list(SIZES))
    parser.add_argument("--output", type=Path, help="also save the resulting JSON report here")
    args = parser.parse_args()
    reports, shell = [], None
    for d in dict.fromkeys(args.dimensions):
        if d == 25:
            report = verify25()
        else:
            if shell is None:
                shell = Shell()
            report = verify_lift(d, shell)
        reports.append(report)
        print(f"PASS  dimension {d}  |  {report['points']:,} points  |  {report['unordered_pairs']:,} pairs", file=sys.stderr, flush=True)
    result = json.dumps(reports, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
