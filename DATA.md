# Data and credits

**Original software and analysis by Zeel Patel.** The [MIT license](LICENSE) covers this software. Original data and derived scan material remain subject to their respective terms. This repository ships code, source addresses, checksums, the catalogue registration and aggregate results. It contains no scan images, labels, model weights or TIFXYZ surfaces.

## PHerc. 0139

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite). Vesuvius Challenge.

The [open data catalogue](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.min.json) lists the two CT volumes under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [official data terms](https://scrollprize.org/data#licenses). The [registration](registration.json) reproduces the public affine from the first volume into the second. [Input hashes](inputs.json) identify all 255 files. The download root is [the public AWS bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/).

| Material | Resolution and purpose |
|---|---|
| [20250728140407](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/.zarray) | 9.362 µm, 113 keV, level 0. Seed coordinates and primary tracking. |
| [20260930100252](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20260930100252-2.399um-0.2m-78keV-masked.zarr/1/.zarray) | Second acquisition 20251205005141, 2.399 µm native, 78 keV, level 1. Registered comparison and independent retracing. |
| [w047](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20260206000001-w047_2026020613/mesh/20260206000001-on-20250728140407-9.362um-t2.tifxyz/meta.json) and [w048](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20260219000001-w048_2026021912/mesh/20260219000001-on-20250728140407-9.362um-t2.tifxyz/meta.json) | Registered t2 surfaces. The review screen also checks w045, w046, w049 and w050. |
| [Public m7 prediction](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/1/.zarray) | Used in exploratory site selection only. |

The scripts extract local regions, align scans, estimate a surface, screen it and produce contrast-scaled registered views. The texture views average three Y offsets and add an unsharp mask. The source files remain unchanged. Keep generated outputs separate from the public code.

## Labeled cubes

The additional tests read TIFF pairs from the [Vesuvius Challenge surface bucket](https://huggingface.co/buckets/scrollprize/datasets/tree/surfaces/kaggle). The [surface description](https://scrollprize.org/data/datasets/surface-labels-README.md) describes voxelized recto labels. The two manifests [cubes.json](cubes.json) and [more.json](more.json) pin separate pairs. Public filenames do not establish independence across physical scrolls.

Credit EduceLab and the University of Kentucky for EduceLab-Scrolls material. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., and Seales, W. B. (2023). [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084). The [surface dataset terms](https://dl.ash2txt.org/LICENSE.txt) restrict redistribution and disclosure of hidden writing. The scripts compute geometry and aggregate evaluation counts. They perform no ink detection or reading. Review the applicable terms before downloading or sharing anything.

## Earlier work

- [Villa issue 1547](https://github.com/ScrollPrize/villa/issues/1547) identifies overlap of w045 and w046. [Villa issue 3076](https://github.com/ScrollPrize/villa/issues/3076) describes the neighboring w046 to w047 interval. The present example concerns the local crossing of w047 with w048.
- [Scroll Layers](https://github.com/andreaenea0/scroll-layers/blob/9dc4f2f1a548ab5436f2b5a527818ee99c3b4c02/recto/winding/results.md) and [Interleaf](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-7895581104) investigate intermediate winding proposals from enclosing surfaces. Their benchmarks and overlap with this area informed site selection. This work makes no head-to-head performance claim against either project.
- The [earlier two-boundary study](https://github.com/Kapersky1337/papyrus-gap/tree/main/gaps) supplied the lists of public cubes. Its solver used two labeled cross-sections. One Point starts with a single labeled voxel on these tests. The task and accuracy measures differ.
