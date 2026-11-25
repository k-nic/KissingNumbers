# Exact certificates for dimensions 26 and 29

The two witnesses establish lower bounds of 201,212 and 232,230. Each full coordinate file is byte-for-byte identical to the author's supplied NPZ. The compact certificate for each dimension regenerates the same point set from the Leech shell. All rows represent points of squared norm 128. The corresponding unit vectors have inner products at most 1/2 between distinct points.

| Dimension | Total | Retained Leech points | Added integral points | Added nonintegral points | Unordered pairs checked |
|---|---:|---:|---:|---:|---:|
| 26 | 201,212 | 192,080 | 9,028 | 104 | 20,243,033,866 |
| 29 | 232,230 | 164,362 | 67,868 | 0 | 26,965,270,335 |

## Replay

Run these commands from `version2/certificates/` with Python 3.9 or newer and NumPy 1.24 or newer. The replay runs offline. The relative paths below write new results outside the release folder.

```sh
python3 -B run_all.py --reports ../../v02-replay
```

The final summary should report `ALL CHECKS PASS` and 47,208,304,201 unordered pairs. This checks every norm and pairwise inequality, verifies the actual Leech deletion sets and reconstructs the two geometries described in the paper. Small invalid configurations and positive boundary examples exercise the verifier as well. The distributed results are in `reports/`.

To reconstruct one point set and verify the rebuilt coordinates directly, run

```sh
python3 -B construct.py d29 --output ../../rebuilt29.npz
python3 -B verify.py d29 --coordinates ../../rebuilt29.npz
```

Replace `d29` with `d26` for the mixed rational witness. The default integral kernel uses binary64 with a checked bound that makes every partial sum exact. The `--direct` option on the three commands above selects signed integer products for reconstruction and full integral pair verification. For rational rows the verifier clears positive denominators, using bounded integer arithmetic for mixed products and arbitrary-precision integers for rational norms and rational–rational products.

## Construction data

| File | Contents |
|---|---|
| `manifest.json` | Witness paths, cardinalities, canonical coordinate hashes, shell deletions and layer counts. |
| `data/d26_certificate.npz`, `data/d29_certificate.npz` | Integral and rational off-equator points, deleted shell indices and lifted midpoint endpoint pairs. |
| `data/d26_coordinates.npz`, `data/d29_coordinates.npz` | Full original coordinates. |
| `data/d26_section.npz`, `data/d26_blocks.json` | The 9,028 section rows and the frame, supports and 26-row template for the four five-dimensional copies. |
| `data/d26_structure.json`, `data/d29_structure.json` | Layer counts, fibre occupancy histograms and shell endpoint counts. |
| `SCHEMA.md` | Array layouts, notation and canonical hash encodings. |
| `provenance/` | Original input identities, fixed public revisions and the figures behind the comparison table. |

## Reproducing the comparison with the previous bounds

`reports/comparison.json` records a separate check against Kravatskiy's fixed public witnesses. The following optional command repeats it after obtaining the two comparison files. The source revisions and file hashes appear in `provenance/comparison.json`. Use the 26-dimensional `kernel.txt` as it appears in the published proof. For dimension 29, run its published `verify.py --output coordinates29_232157.npz` from a checkout with the parent data, preserving the exported row order. [26-dimensional proof](https://github.com/alexlegeartis/KissingNumbers/tree/2a06f9629c99daa4d45f94396f81ea1244bd644f/verifications/improved/dim26-section-rational-kernel) · [29-dimensional proof](https://github.com/alexlegeartis/KissingNumbers/tree/4e148069246da34e4326168e7e9f9dae745705ca/verifications/improved/dim29-even-grid-exchange)

```sh
python3 -B check_comparison.py --kernel26 /path/to/kernel.txt --coordinates29 /path/to/coordinates29_232157.npz
```

The 26-dimensional check identifies the 244 common interior points and the 96-to-104 replacement. The 29-dimensional check recomputes each layer count and the net gain of 73.

## File integrity

`SHA256SUMS.txt` lists every other distributed file under `certificates/`. The paper prints the SHA-256 of this checksum file. From this directory, `sha256sum -c SHA256SUMS.txt` verifies the individual file bytes.
