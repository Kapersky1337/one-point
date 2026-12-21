"""Track one seed in an 8-bit local ZYX CT scan. Export a review-only TIFXYZ patch."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import tifffile

from tifxyz import write
from tracker import features, grow


def read_roi(source, center, radius):
    """Read a ZYX TIFF or uncompressed Zarr v2 array. No implicit axis conversion."""
    lo = center - radius
    hi = center + radius + 1
    if np.any(lo < 0):
        raise ValueError("Seed too close to low boundary")
    if source.is_file():
        with tifffile.TiffFile(source) as file:
            if file.series[0].dtype != np.uint8 or len(file.series[0].shape) != 3:
                raise ValueError("Expected a single 8-bit ZYX CT series")
            if np.any(hi > file.series[0].shape):
                raise ValueError("Seed too close to high boundary")
            if len(file.series[0].pages) != file.series[0].shape[0]:
                raise ValueError("Expected one page per Z")
            return np.stack(
                [
                    file.series[0].pages[i].asarray()[lo[1] : hi[1], lo[2] : hi[2]]
                    for i in range(lo[0], hi[0])
                ]
            )
    d = json.loads((source / ".zarray").read_text())
    if (
        np.dtype(d["dtype"]) != np.uint8
        or len(d["shape"]) != 3
        or d["compressor"]
        or d["filters"]
        or d["order"] != "C"
        or d["zarr_format"] != 2
    ):
        raise ValueError("Expected uncompressed uint8 C-order ZYX Zarr v2")
    shape = np.asarray(d["chunks"])
    sep = d.get("dimension_separator", ".")
    if sep not in (".", "/"):
        raise ValueError("Unknown chunk separator")
    if np.any(hi > d["shape"]):
        raise ValueError("Seed too close to high boundary")
    crop = np.empty(tuple(hi - lo), "u1")
    for key in product(
        *[range(a, b + 1) for a, b in zip(lo // shape, (hi - 1) // shape)]
    ):
        p = source / sep.join(map(str, key))
        arr = np.fromfile(p, "u1").reshape(shape)
        origin = np.asarray(key) * shape
        start = np.maximum(origin, lo)
        end = np.minimum(origin + shape, hi)

        def roi(o, start=start, end=end):
            return tuple(slice(a, b) for a, b in zip(start - o, end - o))

        crop[roi(lo)] = arr[roi(origin)]
    return crop


def trace(image, seed_zyx, global_origin_zyx, axis="auto"):
    r = image.shape[0] // 2
    if image.shape != (2 * r + 1,) * 3 or r < 24 or r % 4:
        raise ValueError("Use a cube with radius divisible by four")
    if axis == "auto":
        g = np.array(
            np.gradient(image[(slice(r - 7, r + 8),) * 3].astype("f"))
        ).reshape(3, -1)
        _, v = np.linalg.eigh(g @ g.T)
        depth = int(np.argmax(abs(v[:, -1])))
    else:
        depth = "zyx".index(axis)
    axes = np.array([0, 1, 2])
    axes[[1, depth]] = axes[[depth, 1]]
    x = np.arange(8, 2 * r - 7, 4)
    z = np.arange(8, 2 * r - 7, 2)
    f = features(image.transpose(axes), x, z)
    depth_map = grow(f, len(x) // 2, r, len(z) // 2)
    a, b = np.meshgrid(x, z)
    q = np.stack([b, depth_map, a], axis=-1)[::2]
    global_zyx = q[..., np.argsort(axes)] - r + seed_zyx + global_origin_zyx
    return global_zyx[..., ::-1].astype("f"), "zyx"[depth]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "input",
        type=Path,
        help="Local 3-D TIFF or uncompressed Zarr v2 array directory",
    )
    ap.add_argument(
        "--seed",
        nargs=3,
        type=int,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Local voxel coordinate",
    )
    ap.add_argument(
        "--origin",
        nargs=3,
        type=int,
        default=(0, 0, 0),
        metavar=("X", "Y", "Z"),
        help="Global XYZ of voxel 0,0,0",
    )
    ap.add_argument(
        "--radius",
        type=int,
        default=72,
        help="Cube radius, 24 to 192, multiple of four",
    )
    ap.add_argument("--axis", choices=("auto", "x", "y", "z"), default="auto")
    ap.add_argument(
        "--voxel-um", type=float, required=True, help="Isotropic spacing in micrometers"
    )
    ap.add_argument("--out", type=Path, required=True, help="New parent directory")
    args = ap.parse_args()
    if not (24 <= args.radius <= 192 and args.radius % 4 == 0):
        ap.error("Radius must be 24 to 192 and divisible by four")
    if not np.isfinite(args.voxel_um) or args.voxel_um <= 0:
        ap.error("Use positive spacing")
    if args.out.exists():
        ap.error("Select an unused output directory")
    seed = np.array(args.seed[::-1])
    origin = np.array(args.origin[::-1])
    try:
        image = read_roi(args.input, seed, args.radius)
        p, axis = trace(image, seed, origin, args.axis)
        result = write(
            p,
            args.out,
            "seed-" + "-".join(map(str, (seed + origin)[::-1])),
            args.voxel_um,
        )
        print(json.dumps(dict(result, axis=axis, review_only=True), indent=2))
    except (OSError, ValueError, KeyError) as err:
        ap.error(str(err))


if __name__ == "__main__":
    main()
