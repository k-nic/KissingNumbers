# Lower bounds for kissing numbers between dimensions 25 and 31

**Version 0.3 · 8 December 2026**  
Rustem Takhanov, Nazarbayev University

[Read the paper](paper.pdf) · [Certificate files and verification guide](certificates/README.md)

The paper gives four explicit kissing configurations. The gain in the last column is measured against Kravatskiy’s register at revision `f0399e5`, dated 5 December 2026. A dash marks a dimension outside the scope of version 0.2.

| Dimension | Version 0.2 | Kravatskiy | Version 0.3 | Gain |
|---:|---:|---:|---:|---:|
| 25 | — | 197,586 | **197,595** | **+9** |
| 26 | 201,212 | 201,214 | **201,236** | **+22** |
| 29 | 232,230 | 232,272 | **232,392** | **+120** |
| 30 | — | 248,508 | **249,300** | **+792** |

[Comparison register at the cited revision](https://github.com/alexlegeartis/KissingNumbers/blob/f0399e5dcf6b1312f34c24b8c839ecc51d0dfe1b/README.md) · [Version 0.2 at its publication revision](https://github.com/k-nic/KissingNumbers/tree/77f0860bf93a745140e6e25481d3f60773b11441/version2)

In dimension 25, the configuration uses 971 circles and 123 further rational points. In dimension 26, four chambers organize 128 central rays, accompanied by 86 guards. In dimensions 29 and 30, the smaller mixed midpoint family needs only two and twenty further equatorial deletions, respectively. Each configuration has maximum unit inner product exactly 1/2. The paper gives the four constructions and the exact pair and contact counts.

## Check the release

Run these commands from this directory after extracting the archive. The first checks every other release file, including the PDF and both READMEs. The second checks the certificate folder on its own.

```sh
sha256sum -c SHA256SUMS.txt
(cd certificates && sha256sum -c SHA256SUMS.txt)
sha256sum certificates/SHA256SUMS.txt
```

The SHA-256 of the certificate manifest, also printed in Section 7 of the paper, is

```text
58b995b56c98590bdac6d0952ac07ed96e362e628fdb031e9edd5aafc62a9f91
```

## Verify the geometry

With Python 3.10 or later and NumPy installed, run

```sh
OPENBLAS_NUM_THREADS=4 python3 -B certificates/verify.py
```

The verifier covers all 97,847,681,431 unordered pairs across the four configurations. It reconstructs the algebraic dimension-25 witness, relates it byte for byte to the supplied binary64 coordinate array, and verifies the normalized integer witnesses in the other three dimensions. The complete output is included in [verification.json](certificates/verification.json).
