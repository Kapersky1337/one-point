# One Point

**Zeel Patel · Local papyrus tracing · PHerc. 0139**

The published w047 and w048 surfaces cross twice in one CT section of PHerc. 0139. A bright band runs between them and continues beyond the crossing. Which trace should a segmenter follow?

One Point takes a seed in a CT scan, follows the local direction of the material and exports a TIFXYZ patch. The tracing pass uses the scan and the point alone. You can inspect the proposal in VC3D before making a decision about sheet identity.

[Interactive results](https://kapersky1337.github.io/one-point/) · [Inspect the crossing](#inspect-the-crossing) · [Trace another patch](#trace-another-patch) · [Read the tests](METHOD.md) · [Data and credits](DATA.md)

## Inspect the crossing

At **X 2853** the two published traces exchange Y order between Z 4645 and 4646 and again between 4740 and 4741. This is a local geometric conflict. A fold, a split sheet or an error in either trace could account for the appearance.

The example uses a seed at **(2852, 2456, 4862)** in volume `20250728140407`. The commands below fetch 505 MB of public CT blocks and mesh components, verify their checksums and write all results to `private/`. Use Python 3.14 with a CPU and a few GB of free memory. No credentials are needed.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_one.py
python patch.py
python figures.py
python check.py
```

1. Open `private/sections.png`. The left column shows w047 in cyan and w048 in yellow. The right column shows the candidate in orange on the same sections of the second scan.
2. Open `private/texture.png`. Compare fibers, tears and blank areas at the same X and Z coordinates. The four views use the same sharpening.
3. **Look for the dark void in the upper center of the bottom right panel.** The dense tracker crosses that gap. The orange rectangle in `private/screen.png` marks the region excluded by hand, X 2820 through 2964 and Z 4612 through 4840. The adjoining panel shows exactly which complete cells survive every check.
4. Load `private/pherc0139-4862-review-screened.tifxyz` separately against the original 9.362 µm scan in VC3D. Preserve the holes. The dense experimental output `private/pherc0139-4862-review.tifxyz` documents failures and allows the comparison to be repeated. **Neither patch is a drop-in correction to a winding.**

The full proposal spans X 2704 to 3056 and Z 4612 to 4988. Its 8,272 complete cells cover 12.68 mm² of mesh area. Only **1,248 cells** survive the review screen. This area can overlap existing traces. No text, sheet identity or amount of new papyrus is established.

## Trace another patch

Give the tracer an uncompressed Zarr v2 array directory, such as level 0 inside an OME-Zarr volume, or a multipage TIFF with one image per Z slice. Both inputs must be 8-bit grayscale, isotropic and ordered Z, Y, X. Enter the seed as local X, Y, Z. Supply the offset of voxel zero with `--origin` for cropped files. The output parent directory must be new.

```sh
python one_point.py /path/to/scan.zarr/0 --seed 2852 2456 4862 --axis y --voxel-um 9.362 --out private/my-patch
```

This example traces a smaller square around the same seed. To run the exact rectangular study, use `patch.py`. The generic tool chooses the depth axis from CT gradients by default. Use `--radius 72` for a 145-voxel input cube and a 33 × 33 patch with four-voxel pitch. The mask in the generic export marks coordinate validity only. The two-scan review filter is specific to the PHerc. 0139 study.

Choose a clear band away from a fold. A surface that doubles back along the selected axis cannot be represented by a single depth per grid site. The solver can follow the wrong layer or span empty space. Always inspect the scan in both directions.

## What changed on labeled surfaces?

In both sets of public recto cubes, coupling each row produced more complete cells close to annotations than advancing each column separately. A cell passes only if all four corners, four edge midpoints and the diagonal midpoint are within two voxels of a label.

| Matched cells | Local tangent plane | Independent columns | Coupled rows |
|---|---:|---:|---:|
| First set, 28 cubes | 2,653 / 11,778 | 3,763 / 11,778 | **4,427 / 11,778** |
| Second set, 27 cubes | 3,166 / 13,697 | 4,621 / 13,697 | **4,961 / 13,697** |

I added the cell check **after** point accuracy improved on the first set and declined on the second. On the second set 45.93% of individual points fell within two voxels versus 46.75% with independent columns. Pointwise proximity can reward disconnected jumps. Even a passing cell can lie on the wrong sheet. [The full method](METHOD.md) includes failure cases, exclusions, alternative thresholds and the independent scan comparison.

To rerun both sets, allow roughly 3.2 GB of network transfer. The first command caches pairs. The second streams pairs individually.

```sh
python bench.py
python repeat.py
python check.py --cubes
```

The [MIT license](LICENSE) covers the original code. The repository contains no scan blocks, source meshes, annotated cubes or generated surfaces. Follow the [source data terms](DATA.md) for any material you download or generate.
