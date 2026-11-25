# Certificate schema

All indices begin at zero. The body occupies the first 24 coordinates. The remaining coordinates form the tail. The octad is `I = [0,2,4,5,6,10,11,23]`, and `J` is its complement in the body. Layer triples give squared projection norms on the octad, its complement and the tail. All NPZ files load with NumPy's `allow_pickle=False`.

## Supplied coordinates

| File | Exact rows | Metadata |
|---|---|---|
| `d26_coordinates.npz` | `numerators[i]/denominators[i]`. Shapes are (201212,26) and (201212,). Denominator one gives the 201,108 integral rows. The other 104 rows have positive denominators. | `norm_squared=128`. The additional array `X` is the derived floating-point unit-vector view. Exact verification reads the integer arrays. |
| `d29_coordinates.npz` | `points` is an int16 matrix of shape (232230,29). Use the rows as stored. | `squared_norm=128`, `inner_product_limit=64`. The legacy metadata field `coordinate_denominator=2` describes the upstream lattice convention. Unit vectors are obtained by division by the square root of 128. |

A file rebuilt with `construct.py --output` can store a mixed record in split form using `integer_points`, `fraction_numerators` and `fraction_denominators`. Both full coordinate representations are supported by `verify.py --coordinates`.

## Compact coordinates

For each `dN_certificate.npz`, let `d` be the dimension, `a` the number of added integral rows, `r` the number of added nonintegral rows and `m` the number of lifted midpoints.

| Array | Shape | Meaning |
|---|---|---|
| `added_integer` | (a,d) | Numerically lexicographically sorted integral off-equator points. |
| `fraction_numerators` | (r,d) | Numerators of additional points with nonzero tails. |
| `fraction_denominators` | (r,) | Positive row denominators. The two fraction arrays are empty in dimension 29. |
| `deleted_leech_indices` | (b,) | Sorted unique indices of exactly the conflicting vectors in the generated 196,560-row shell. Shell vectors are sorted numerically and lexicographically. |
| `midpoint_rows` | (m,) | Indices in `added_integer` of the points whose squared tail norm is 32. |
| `midpoint_endpoints` | (m,2) | Shell indices for a midpoint in the preceding array. The two endpoints have inner product 64 and sum to twice the midpoint body. |

The reconstructed witness is the union of all retained shell vectors with zero tail, the integral additions and the rational additions. Compact row counts (a,r,b,m) are (9028,104,4480,8832) for dimension 26 and (67868,0,32198,64905) for dimension 29.

## Geometric data

`d26_section.npz` contains the (9028,26) signed-byte array `section` derived from the public parent. Its coordinates already omit the vanished middle tail coordinate. All data needed for this replay are shipped in 26 dimensions. In `d26_blocks.json`, the ten frame rows are given in the order of `kernel_coordinate_indices`. Every support is listed in increasing frame-index order. In the 26 template rows, the first five entries are numerators and the last is a positive common denominator.

For each pair of values (deleted, inserted), the fibre histograms report how many fibres have that many actual shell deletions and inserted fibre midpoints. Several midpoint layers can share an endpoint. A verified lift multiplicity counts the number of tails used for one unordered pair of shell endpoints.

## Hash encodings

The original NPZ digests identify exact file bytes. The canonical hashes in `manifest.json` identify coordinate sets independently of row order or compression. For the integral hash, sort rows numerically and lexicographically, encode row-major as little-endian signed 16-bit integers, then hash the headerless bytes with SHA-256. For the rational hash, divide each numerator row and its positive denominator by their common gcd, append the denominator as the last entry, sort the resulting tuples numerically and lexicographically, and hash row-major little-endian signed 64-bit integers. An empty list hashes the empty byte string.

The separate digest of Kravatskiy's 232,157-point reference in `provenance/comparison.json` uses the published output order and the reference's own little-endian int16 convention. The two SHA256SUMS.txt files use standard SHA-256, relative paths and LF line endings.
