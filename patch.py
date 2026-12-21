"""Rebuild a one-seed PHerc0139 review surface and conditional diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np

from source import depths, retrieve, sample, volume
from tifxyz import write
from tracker import features, grow

X = np.arange(2704, 3057, 4)
Z = np.arange(4612, 4989, 2)
Y = np.arange(2340, 2560)
SEED = (2852, 2456, 4862)
NAME = "pherc0139-4862-review"


def coords(y, x=X, z=Z):
    a, b = np.meshgrid(x, z)
    return np.stack([a, y, b], axis=-1)


def track(fts, seed=SEED, method="joint"):
    x, y, z = seed
    return grow(fts, X.searchsorted(x), y - Y[0], Z.searchsorted(z), method) + Y[0]


def inputs(v, secondary=False):
    if not secondary:
        crop = v[:, 36:256, 12:373]
    else:
        crop = np.empty((384, 220, 361), "f")
        for i in range(0, 384, 8):
            a, b, c = np.meshgrid(
                np.arange(4608 + i, 4616 + i), Y, np.arange(2700, 3061), indexing="ij"
            )
            crop[i : i + 8] = sample(v, np.stack([c, b, a], axis=-1), True)
        if not np.isfinite(crop).all():
            raise ValueError("Secondary volume is incomplete")
    return features(crop, X - 2700, Z - 4608)


def export(y, out):
    # A four-voxel grid in both local coordinates. Preserve global XYZ.
    p = coords(y)[::2].astype("f")
    return write(p, out, NAME, 9.362)


def stats(v, w, y):
    p = coords(y)[::2]
    raw = sample(v, p, False)
    val = sample(w, p, True)
    if not np.isfinite(val).all():
        raise ValueError("Comparison extent")
    # Edges share vertices. Adjacent samples are correlated.
    edge = np.concatenate(
        [
            np.minimum.reduce(
                [sample(w, a + t * (b - a), True) for t in np.arange(9) / 8]
            ).ravel()
            for a, b in [(p[1:], p[:-1]), (p[:, 1:], p[:, :-1])]
        ]
    )
    return {
        "mean_113": float(raw.mean()),
        "mean_78": float(val.mean()),
        "nodes": int(val.size),
        "edges": int(edge.size),
        "dark_nodes": {i: int((val < i).sum()) for i in (40, 50, 60)},
        "supported_edges": {i: int((edge >= i).sum()) for i in (40, 50, 60)},
        "mean_78_shift_y": [
            float(sample(w, p + [0, t, 0], True).mean()) for t in range(-2, 3)
        ],
    }


def disagreement(a, b):
    d = np.abs(a[::2] - b[::2])
    return {
        "within2": int((d <= 2).sum()),
        "median": float(np.median(d)),
        "p90": float(np.percentile(d, 90)),
        "over6": int((d > 6).sum()),
    }


def main(cache, out):
    retrieve(cache)
    v = volume(cache)
    w = volume(cache, True)
    fts = inputs(v)
    y = track(fts)
    result = {"mesh": export(y, out)}
    original = {f"w{k}": depths(cache, k, X, Z) for k in (47, 48)}
    a, b = original.values()
    axis = np.arange(4612, 4989)
    line = (
        depths(cache, 48, np.array([2853]), axis)[:, 0]
        - depths(cache, 47, np.array([2853]), axis)[:, 0]
    )
    result["crossings"] = {
        "reversed_nodes": int((a[::2] < b[::2]).sum()),
        "columns_with_reversal": int(np.any(a[::2] < b[::2], axis=0).sum()),
        "z_sign_change_intervals_at_x2853": [
            [int(k), int(k + 1)] for k in axis[:-1][np.diff(np.sign(line)) != 0]
        ],
    }

    def snap(q):
        offsets = np.arange(-4, 5)
        r = sample(v, coords(q)[..., None, :] + np.eye(3)[1] * offsets[:, None], False)
        return q + offsets[np.argmax(r, axis=-1)]

    solutions = {
        **original,
        "midpoint": (a + b) * 0.5,
        "snap47": snap(a),
        "snap48": snap(b),
        "independent": track(fts, method="independent"),
        "tracked": y,
        "minus12": y - 12,
        "plus12": y + 12,
    }
    result["support"] = {key: stats(v, w, q) for key, q in solutions.items()}
    second = track(inputs(w, True))
    result["repeat"] = {
        k: disagreement(y, t)
        for k, t in {
            "secondary": second,
            "seed_minus3": track(fts, (2852, 2453, 4862)),
            "seed_plus3": track(fts, (2852, 2459, 4862)),
        }.items()
    }
    delta = np.minimum(abs(a - y), abs(b - y))
    result["away_by_6"] = int((delta[::2] > 6).sum())
    result["other_traces"] = {}
    for k in (45, 46, 47, 48, 49, 50):
        g = depths(cache, k, X, Z, nearest=y)[::2]
        result["other_traces"][k] = {
            "valid": int(np.isfinite(g).sum()),
            "within4": int((abs(g - y[::2]) <= 4).sum()),
        }
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez(out / "paths.npz", **solutions, secondary=second)
    print(json.dumps(result["mesh"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("private/cache"))
    ap.add_argument("--out", type=Path, default=Path("private"))
    args = ap.parse_args()
    main(args.cache, args.out)
