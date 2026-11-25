# Lower bounds for kissing numbers between dimensions 25 and 31

**Version 0.2 · 25 November 2026**  
Rustem Takhanov, Nazarbayev University

This release gives two kissing-number lower bounds. The last column compares the new construction with Kravatskiy’s latest recorded bound in the corresponding dimension.

| Dimension | Version 0.1 | Kravatskiy | Version 0.2 | Gain |
|---|---:|---:|---:|---:|
| 26 | 201,192 | 201,204 | **201,212** | **+8** |
| 29 | 232,153 | 232,157 | **232,230** | **+73** |

In dimension 26, the two interiors share 244 points. Four copies of a rational 26-point code replace the remaining 96 points of the comparison construction. In dimension 29, the new witness retains 120 more equatorial points and has 193 more auxiliary points, 233 fewer midpoints and seven fewer exceptional points. The comparison data are pinned to [Kravatskiy’s register of 25 November 2026](https://github.com/alexlegeartis/KissingNumbers/blob/b752a6fd7c9b34b63fe027970ab391aacc5c659a/README.md).

## Contents

| Path | Contents |
|---|---|
| [`paper.pdf`](paper.pdf) | The paper, including the construction, geometric verification and certificate digest in Section 4. |
| [`certificates/`](certificates/) | Two original coordinate files, compact reconstruction data, Python verifiers, provenance and reports. See the [certificate guide](certificates/README.md). |
| [`SHA256SUMS.txt`](SHA256SUMS.txt) | SHA-256 checksums for every other distributed file in this release, including the PDF and the certificate manifest. |

## Verify the download

From `version2/`, run

```sh
sha256sum certificates/SHA256SUMS.txt
(cd certificates && sha256sum -c SHA256SUMS.txt)
sha256sum -c SHA256SUMS.txt
```

The first command should print the following SHA-256 value, also printed in Section 4 of the PDF. It identifies the exact bytes of `certificates/SHA256SUMS.txt`. The second command checks every file listed in that manifest. The third checks all release files, including the paper.

```text
bcc0076d589197d169f31058600b28d2202ade9669a7ff44030d3df1db337ec8
```

On macOS use `shasum -a 256` in place of `sha256sum`. The checksum files use LF line endings.

## Reproduce the mathematical verification

Use Python 3.9 or newer and NumPy 1.24 or newer. All proof inputs are included. With NumPy installed, run from `version2/`

```sh
python3 -B certificates/run_all.py --reports ../v02-replay
```

The final summary should report `ALL CHECKS PASS` for `d26` and `d29`. The two checks cover all 20,243,033,866 and 26,965,270,335 unordered pairs, respectively. The largest unit inner product in both cases is exactly 1/2. Fresh reports are written alongside the release folder. The distributed reports, including [the verification summary](certificates/reports/summary.json), record the run used for this release.
