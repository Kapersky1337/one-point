"""Test a single-seed surface tracker on publicly annotated recto cubes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import requests
import tifffile
from scipy.spatial import cKDTree

from tracker import features, grow

HERE = Path(__file__).resolve().parent
BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/surfaces/kaggle/"


def source(cache, key, digest):
    path = cache / key
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(BASE + key, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(key)
    return tifffile.imread(path, maxworkers=1)


def choose(lbl):
    # The only label information supplied to the model is this one coordinate.
    pts = np.argwhere(lbl[96:224, 96:224, 96:224] == 1) + 96
    if len(pts) == 0:
        return None
    return pts[np.argmin(((pts - 160) ** 2).sum(1))]


def predict(image, seed):
    # Pick the depth axis directly from CT gradients in a seed neighborhood.
    region = image[tuple(slice(i - 7, i + 8) for i in seed)].astype("f")
    g = np.array(np.gradient(region)).reshape(3, -1)
    _, v = np.linalg.eigh(g @ g.T)
    depth_axis = np.argmax(abs(v[:, -1]))
    axes = np.array([0, 1, 2])
    axes[[1, depth_axis]] = axes[[depth_axis, 1]]
    local = image.transpose(axes)[tuple(slice(i - 72, i + 73) for i in seed[axes])]
    x = np.arange(8, 137, 4)
    z = np.arange(8, 137, 2)
    fts = features(local, x, z)
    a, b = np.meshgrid(x, z)
    norm = v[axes, -1]
    tangent = 72 - ((a - 72) * norm[2] + (b - 72) * norm[0]) / norm[1]
    estimates = [np.clip(tangent, 0, 144)] + [
        grow(fts, 16, 72, 32, k) for k in ("independent", "joint")
    ]
    pts = np.stack([np.stack([b, y, a], axis=-1) for y in estimates], axis=-2)
    # Score away from the user-specified point. Include neither the seed row nor a 16-voxel near zone.
    sel = abs(b - 72) >= 16
    return pts[sel][..., np.argsort(axes)] - 72 + seed


def cells(coords, lbl, tree):
    # 25 rows per half. Preserve the empty interval around the seed.
    grid = coords.reshape(2, 25, 33, 3, 3)[:, ::2]
    a, b, c, d = (
        t.reshape(-1, 3, 3)
        for t in (
            grid[:, :-1, :-1],
            grid[:, 1:, :-1],
            grid[:, 1:, 1:],
            grid[:, :-1, 1:],
        )
    )
    pts = np.stack(
        [a, b, c, d, (a + b) / 2, (b + c) / 2, (c + d) / 2, (d + a) / 2, (a + c) / 2],
        axis=1,
    )
    # The mesh uses diagonal a to c. Its center is that diagonal midpoint.
    vals = lbl[tuple(np.moveaxis(np.rint(pts).astype(int), -1, 0))]
    use = np.all(vals != 2, axis=(1, 2))
    dist = tree.query(pts)[0]
    worst = dist.max(axis=1)
    sides = np.linalg.norm(np.roll(pts[:, :4], 1, axis=1) - pts[:, :4], axis=-1)
    stretch = sides.max(axis=1) > 6
    ok = worst <= 2
    return {
        "n": len(use),
        "matched": int(use.sum()),
        "within2": ok[use].sum(0).tolist(),
        "within1": (worst[use] <= 1).sum(0).tolist(),
        "within3": (worst[use] <= 3).sum(0).tolist(),
        "within2_all": (ok & np.all(vals != 2, axis=1)).sum(0).tolist(),
        "safe2": (ok & ~stretch)[use].sum(0).tolist(),
        "long_edges": stretch.sum(0).tolist(),
    }


def score(lbl, seed, coords):
    # Truncation to a local box is safe for a two-voxel distance threshold.
    sl = tuple(slice(i - 76, i + 77) for i in seed)
    pos = np.argwhere(lbl[sl] == 1) + seed - 76
    tree = cKDTree(pos)
    dist = tree.query(coords)[0]
    vals = lbl[tuple(np.moveaxis(np.rint(coords).astype(int), -1, 0))]
    keep = np.all(vals != 2, axis=1)
    return {
        "total": len(keep),
        "matched": int(keep.sum()),
        "within2": ((dist[keep] <= 2).sum(axis=0)).tolist(),
        "within2_all": ((dist <= 2) & (vals != 2)).sum(axis=0).tolist(),
        "on_label": (vals[keep] == 1).sum(axis=0).tolist(),
        "cells": cells(coords, lbl, tree),
    }


def run(cache):
    pins = json.loads((HERE / "cubes.json").read_text())
    results = {}
    for name in sorted(pins):
        image, lbl = [
            source(cache, k + "/" + name, pins[name][k]) for k in ("images", "labels")
        ]
        seed = choose(lbl)
        result = None if seed is None else score(lbl, seed, predict(image, seed))
        results[name] = result
        print(name, result, flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("private/cubes"))
    ap.add_argument("--out", type=Path, default=Path("private/benchmark.json"))
    args = ap.parse_args()
    result = run(args.cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
