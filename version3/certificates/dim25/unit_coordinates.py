"""Export the certified points as a float64 unit-vector array in shell, circle and rational-point order."""
from decimal import Decimal, localcontext
from itertools import combinations, product
import json

import numpy as np

from . import verify_independent as v


def source_shell_order():
    """The SCF seed lists Golay words in message order and sign masks in bit order."""
    generator = sum(1 << i for i in (0, 2, 4, 5, 6, 10, 11))
    words = []
    for message in range(4096):
        word = 0
        for j in range(12):
            if message & (1 << j):
                word ^= generator << j
        words.append(word | ((word.bit_count() & 1) << 23))
    pairs = np.zeros((1104, 24), dtype=np.int16)
    for k, (axes, signs) in enumerate(product(combinations(range(24), 2),
                                               product((-4, 4), repeat=2))):
        pairs[k, list(axes)] = signs
    bits = np.arange(24)
    masks = np.array([m for m in range(256) if m.bit_count() % 2 == 0])
    octad_signs = 2 * (1 - 2 * ((masks[:, None] >> bits[:8]) & 1))
    octads = []
    for word in words:
        if word.bit_count() == 8:
            block = np.zeros((128, 24), dtype=np.int16)
            block[:, ((word >> bits) & 1) != 0] = octad_signs
            octads.append(block)
    signs = (1 - 2 * ((np.array(words)[:, None] >> bits) & 1)).astype(np.int16)
    odd = np.repeat(signs[:, None, :], 24, axis=1)
    odd[:, bits, bits] *= -3
    shell = np.vstack([pairs, *octads, odd.reshape(-1, 24)])
    v.require(shell.shape == (196560, 24), "Incorrect shell enumeration")
    return shell


def unit_coordinates(certificate):
    raw = certificate.read_bytes()
    doc = json.loads(raw)
    shell = source_shell_order()
    index = {s.tobytes(): j for j,s in enumerate(shell)}
    points, circles, _, removed = v.construct(doc, shell, index)
    ncir = 3 * len(circles)
    nord = (3 + 2 * len(doc["head_owner_shell_indices"])
            + int(doc.get("additional_unpaired_rational_points", 0)))
    nlift = len(points) - ncir - nord
    v.require(nlift >= 0 and len(doc["local_owners"]) == len(doc["head_owner_shell_indices"]) + nlift,
              "Unexpected lift block")
    lift_owners = doc["local_owners"][len(doc["head_owner_shell_indices"]):]
    source_ids = np.array([v.shell_index(row, index) for row in lift_owners], dtype=np.int64)
    v.require(np.all(removed[source_ids]) and len(set(source_ids)) == nlift, "Unexpected lift owners")
    keep = ~removed
    keep[source_ids] = True
    selected = np.flatnonzero(keep)
    ns = len(selected)
    with localcontext() as ctx:
        ctx.prec = 110
        norm = Decimal(32).sqrt()
        radicals = [Decimal(k).sqrt() for k in (1,2,3,6)]
        lookup = np.array([float(Decimal(k)/norm) for k in range(-4,5)])
        exceptional = np.empty((len(points),25), dtype=np.float64)
        for i,p in enumerate(points):
            den = Decimal(p.denominator)*norm
            for j,coeff in enumerate(p.coefficients):
                a = sum(int(x)*r for x,r in zip(coeff,radicals))
                exceptional[i,j] = float(a/den)
    X = np.zeros((ns + ncir + nord,25), dtype=np.float64)
    X[:ns, :24] = lookup[shell[selected]+4]
    X[np.searchsorted(selected,source_ids)] = exceptional[ncir+nord:]
    X[ns:] = exceptional[:ncir+nord]
    v.require(len(X) == doc["points"] and np.max(abs(np.linalg.norm(X,axis=1)-1))<5e-15,
              "Unexpected array shape or row norms")
    return X
