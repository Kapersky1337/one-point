"""Read only SHA-256 pinned Vesuvius Challenge CT blocks and public meshes."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import tifffile
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PINS = json.loads((HERE / "inputs.json").read_text())
M = np.asarray(json.loads((HERE / "registration.json").read_text())["matrix"], float)
PRIMARY = np.asarray([4608, 2304, 2688])
SECONDARY = np.asarray([60, 64, 53]) * 128


def ensure(path):
    key, cache = path
    file = cache / key
    if not file.is_file():
        file.parent.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            try:
                response = requests.get(ROOT + key, timeout=60)
                response.raise_for_status()
                if hashlib.sha256(response.content).hexdigest() != PINS[key]:
                    raise ValueError(key)
                tmp = file.with_suffix(".tmp")
                tmp.write_bytes(response.content)
                tmp.replace(file)
                break
            except requests.RequestException:
                if i == 3:
                    raise
                time.sleep(2**i)
    if hashlib.sha256(file.read_bytes()).hexdigest() != PINS[key]:
        raise ValueError("Checksum mismatch " + key)


def retrieve(cache):
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(ensure, [(k, cache) for k in PINS]))


def volume(cache, secondary=False):
    prefix = "PHerc0139/volumes/" + (
        "20260930100252" if secondary else "20250728140407"
    )
    lo = SECONDARY if secondary else PRIMARY
    shape = (7, 5, 6) if secondary else (3, 3, 3)
    arr = np.empty(tuple(np.array(shape) * 128), dtype="u1")
    keys = [k for k in PINS if k.startswith(prefix)]
    assert len(keys) == np.prod(shape)
    for k in keys:
        pos = np.array([int(i) for i in k.split("/")[-3:]]) * 128 - lo
        arr[tuple(slice(i, i + 128) for i in pos)] = np.fromfile(
            cache / k, "u1"
        ).reshape(128, 128, 128)
    return arr


def mesh(cache, k):
    p = np.stack(
        [
            tifffile.imread(
                cache
                / next(
                    name
                    for name in PINS
                    if f"-w{k:03}_" in name and name.endswith("/" + axis + ".tif")
                )
            )
            for axis in "xyz"
        ],
        axis=-1,
    )
    p[p.min(-1) < 0] = np.nan
    return p


def depths(cache, k, x, z, nearest=None):
    """Intersect positive Y rays with complete quads. Record ambiguity explicitly."""
    p = mesh(cache, k)
    quad = np.stack([p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]], axis=-2).reshape(
        -1, 4, 3
    )
    lo = quad.min(axis=1)
    hi = quad.max(axis=1)
    good = (
        (lo[:, 0] <= x[-1])
        & (hi[:, 0] >= x[0])
        & (lo[:, 2] <= z[-1])
        & (hi[:, 2] >= z[0])
        & (hi[:, 1] > 2240)
        & (lo[:, 1] < 2750)
    )
    grid = np.full((len(z), len(x)), np.nan, dtype="f")
    for q in quad[good]:
        for a, b, c in (q[[0, 1, 2]], q[[0, 2, 3]]):
            u = b - a
            v = c - a
            det = u[0] * v[2] - u[2] * v[0]
            if abs(det) < 1e-6:
                continue
            xi = slice(
                x.searchsorted(min(a[0], b[0], c[0])),
                x.searchsorted(max(a[0], b[0], c[0]), "right"),
            )
            zi = slice(
                z.searchsorted(min(a[2], b[2], c[2])),
                z.searchsorted(max(a[2], b[2], c[2]), "right"),
            )
            dx = x[None, xi] - a[0]
            dz = z[zi, None] - a[2]
            s = (v[2] * dx - v[0] * dz) / det
            t = (u[0] * dz - u[2] * dx) / det
            hit = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1.000001)
            y = a[1] + u[1] * s + v[1] * t
            region = grid[zi, xi]
            if nearest is not None:
                ref = nearest[zi, xi]
                hit &= np.isnan(region) | (abs(region - ref) > abs(y - ref))
            elif np.any(hit & (abs(region - y) > 0.02)):
                raise ValueError(f"Multiple intersections on w{k}")
            region[hit] = y[hit]
    return grid


def sample(v, points, secondary):
    if secondary:
        # S3 level 1 averages neighboring pairs. Convert centers after registration.
        q = (np.einsum("...i,ji->...j", points, M[:, :3]) + M[:, 3] - 0.5) / 2
        coords = q[..., ::-1] - SECONDARY
    else:
        coords = points[..., ::-1] - PRIMARY
    return map_coordinates(
        v, np.moveaxis(coords, -1, 0), order=1, output="f", mode="constant", cval=np.nan
    )
