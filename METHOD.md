# What one seed can establish

## From a point to a surface

The method assumes the patch can be represented locally as Y = f(X, Z), after exchanging axes if needed. It computes a structure tensor from CT gradients. For each in-plane axis U, the predicted slope is −Jᵤᵧ / (Jᵧᵧ + 5), clipped to ±0.85. Gaussian scales in Z, Y, X are 0.85, 0.8, 0.85 voxels for the input and 3, 2, 3 for the gradient products.

A dynamic program selects depths along the seed row. It minimizes a clipped intensity cost plus a quadratic penalty for disagreement with the predicted lateral slope. A soft constraint attracts the row to the seed. Tracking then advances in both Z directions at two-voxel steps. Each new row receives a depth prediction from the preceding row, with a quadratic cost for deviations and a large penalty past 2.6 voxels. Along X, adjacent sites are four voxels apart. The row search permits a depth change of up to four voxels. A final light smoothing precedes export at four-voxel pitch in both axes. The exact penalties are in [tracker.py](tracker.py).

The independent-column comparison keeps the same input, seed-row solver, intensity and forward costs, smoothing and output grid. It removes lateral coupling while advancing. The tangent-plane control uses only the principal CT gradient direction near the seed, with depths clipped to the crop.

## A crossing in PHerc. 0139

This location was selected during exploration. I looked for coherent interior ridges in the public m7 surface prediction between nominally adjacent windings and inspected the corresponding scan sections. This workflow led to the selected seed. The reproducible example starts from that fixed point. It does not attempt automatic discovery of all such sites.

The w047 and w048 coordinates use the public t2 meshes. Each complete grid quadrilateral is divided along its top-left to bottom-right diagonal. At each fixed X and Z, I intersect those triangles along Y. If either reference has multiple distinct intersections in the study window, the comparison stops. In the full four-voxel grid, 1,376 of 8,455 vertices have w047 at lower Y than w048. The reversal occurs in 73 of 89 columns. A second trace entering an adjacent density band can produce this geometry. It is insufficient to choose a winding number for the candidate.

### A different physical scan

The primary scan was collected at 113 keV. I transformed the proposed XYZ coordinates to a 78 keV acquisition of the same object with the catalogue affine. I sampled level 1 of that acquisition, converting from level 0 with the half-voxel center correction. The second acquisition was available during exploration. It was excluded from the primary solver but contributed to the final review screen. These are registered intensity comparisons, not blinded validation.

I tested all 16,726 horizontal and vertical grid edges at nine evenly spaced locations including both endpoints. The table gives the number whose minimum 8-bit intensity on the second scan reached each cutoff. Counts refer to the complete proposal before screening.

| Surface | At least 40 | At least 50 | At least 60 |
|---|---:|---:|---:|
| Published w047 | 10,159 | 8,457 | 7,220 |
| Published w048 | 11,285 | 9,608 | 8,269 |
| Midpoint in Y | 10,896 | 9,202 | 7,768 |
| Brightest within ±4 Y of w047 | 13,609 | 12,588 | 11,684 |
| Brightest within ±4 Y of w048 | 14,424 | 13,545 | 12,628 |
| Independent columns | 14,135 | 13,018 | 11,537 |
| Coupled rows | 15,034 | 14,005 | 12,612 |
| Coupled rows shifted −12 Y | 7,506 | 6,008 | 5,163 |
| Coupled rows shifted +12 Y | 5,260 | 3,269 | 2,793 |

The brightest-neighbor controls search the primary scan. The w048 search wins by 16 edges at 60. It also has higher mean secondary intensity at the vertices, 104.7 against 92.1. A bright fragment can belong to a different sheet. Axis shifts, registration error, beam settings, thickness and contrast affect these diagnostics. The intensity cutoffs are illustrative. The comparison does not rank anatomical correctness.

Re-running the tracker on the registered second acquisition from the same seed agreed within two primary voxels in Y at 5,224 of 8,455 vertices. Median absolute difference was 1.33 voxels, the 90th percentile was 9.22 and 1,270 differences exceeded six. Moving only the seed by three voxels either way in Y on the primary scan left every exported vertex within two voxels.

### The review screen

For the separated review patch I kept vertices where both tracings agree within two voxels, both registered intensities reach 50 and all available w045 through w050 intersections along Y are over six voxels away. I used the nearest intersection when a trace repeats. A missing intersection provides no evidence for a collision. This is an axial clearance test against six local traces only.

The three tests left 2,454 vertices. The visible upper void motivated the manual exclusion rectangle shown in `private/screen.png`. That removed 260 further vertices. Another 230 failed at least one adjoining edge between otherwise retained vertices at the 50 cutoff on the second scan. I removed both ends of each such edge. I kept vertices participating in components of at least eight complete cells connected by shared edges. The final 1,631 vertices form 1,248 complete cells. The screen is conservative and specific to this case. It uses the secondary scan, so its survivors cannot serve as an unbiased test of that scan.

## A separate test on labeled cubes

The two public lists were fixed in an earlier study. They contain 32 and 31 distinct scan cubes. The present tracker and one-point task differ from that earlier two-boundary experiment. There was no model training. The same physical scroll or winding can occur in multiple cubes. There is no claim of blind independent samples.

For each cube I supplied just the foreground voxel nearest (160,160,160) within the central 128³ search box. The depth axis comes from CT gradients within a 15³ window around that coordinate. No other label reaches the solver. Four cubes per set lacked a usable central seed or supported input shape. They remain visible as null records. The remaining 28 and 27 cubes are scored at positions at least 16 voxels from the seed row. Each run contributes 1,650 point queries and 768 four-voxel cells. The cells omit the middle strip and never bridge across it.

The nearest labeled foreground voxel in a 153³ scoring box determines Euclidean distance. Unknown labels have value 2. Comparisons use the common footprint where all three methods land on known labels at every sample for that check. This excludes difficult areas. The row marked “all” below counts unknown hits as failures for each method individually. Positions, cells and cubes are correlated. Large cubes with broader labels can carry more weight.

| Test | First set, independent | First set, coupled | Second set, independent | Second set, coupled |
|---|---:|---:|---:|---:|
| Points within 2 | 12,194 / 26,661 | 12,834 / 26,661 | 14,227 / 30,430 | 13,975 / 30,430 |
| Cells within 1 | 1,622 / 11,778 | 2,215 / 11,778 | 2,053 / 13,697 | 2,360 / 13,697 |
| Cells within 2 | 3,763 / 11,778 | 4,427 / 11,778 | 4,621 / 13,697 | 4,961 / 13,697 |
| Cells within 3 | 5,596 / 11,778 | 6,303 / 11,778 | 6,557 / 13,697 | 6,881 / 13,697 |
| Cells within 2, all | 6,095 / 21,504 | 7,140 / 21,504 | 6,272 / 20,736 | 6,876 / 20,736 |
| Cells with any side longer than six voxels, all | 2,981 / 21,504 | 173 / 21,504 | 2,950 / 20,736 | 55 / 20,736 |

The point criterion came first. I added the complete-cell check after the inconsistent point result. It samples the four vertices, four edge midpoints and midpoint of the triangulation diagonal. Every position must pass. Coupled rows improved this count in 20 of 28 and 18 of 27 cubes. A local slope constraint directly favors short edges. It cannot guarantee a continuous physical sheet. In cube 674, coupling reduced the cell count from 192 to 105 of 702. In cube 466 it fell from 93 to 30 of 242. A locally consistent path can be consistently wrong.

## Attribution

Data for the cube comparison were obtained from the Vesuvius Challenge surface collection, including material credited to [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084). PHerc. 0139 is separately credited to Angelotti and colleagues. See [Data and credits](DATA.md) for sources, terms, modifications and earlier work.
