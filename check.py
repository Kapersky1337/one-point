"""Verify locally regenerated outputs. Nothing is downloaded."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from patch import NAME


def read(d):
    return json.loads(d.read_text())


def case(d):
    result = read(d / "results.json")
    screen = read(d / "screen.json")
    assert result["crossings"]["z_sign_change_intervals_at_x2853"] == [
        [4645, 4646],
        [4740, 4741],
    ]
    assert result["support"]["tracked"]["supported_edges"]["50"] == 14005
    assert screen["kept"] == 1631 and screen["quads"] == 1248

    def xyz(path):
        meta = read(path / "meta.json")
        assert meta["scale"] == [0.25, 0.25] and meta["format"] == "tifxyz"
        return np.stack([tifffile.imread(path / (k + ".tif")) for k in "xyz"], axis=-1)

    p = xyz(d / (NAME + ".tifxyz"))
    q = xyz(d / (NAME + "-screened.tifxyz"))
    mask = tifffile.imread(d / (NAME + "-screened.tifxyz") / "mask.tif") == 255
    assert p.shape == (95, 89, 3)
    assert (np.diff(p[..., 0], axis=1) == 4).all()
    assert (np.diff(p[..., 2], axis=0) == 4).all()
    assert np.array_equal(q[mask], p[mask]) and (q[~mask] == -1).all()
    veto = (p[..., 0] >= 2820) & (p[..., 0] <= 2964) & (p[..., 2] <= 4840)
    assert not np.any(mask & veto)
    quad = mask[1:, 1:] & mask[:-1, 1:] & mask[1:, :-1] & mask[:-1, :-1]
    assert int(quad.sum()) == screen["quads"] and mask.sum() == screen["kept"]
    with np.load(d / "selection.npz") as sel:
        assert np.all(sel["agreement"][mask] & sel["lit"][mask])
        assert np.all(sel["distance"][mask] > 6)
    print("Rebuilt PHerc0139 mesh, crossings and screened mask verified")


def benchmark(path, index):
    all_rows = read(path)
    rows = [q for q in all_rows.values() if q]
    assert len(all_rows) == [32, 31][index] and len(rows) == [28, 27][index]
    groups = [rows, [q["cells"] for q in rows]]
    for k, measures in enumerate(groups):
        den = sum(q["matched"] for q in measures)
        expected = [
            [[8930, 12194, 12834], [10209, 14227, 13975]],
            [[2653, 3763, 4427], [3166, 4621, 4961]],
        ][k][index]
        v = np.array([q["within2"] for q in measures])
        assert den == [[26661, 30430], [11778, 13697]][k][index]
        np.testing.assert_array_equal(v.sum(0), expected)
        print(
            path.name,
            ["points", "cells"][k],
            v.sum(0),
            "/",
            den,
            "better per cube",
            int((v[:, 2] > v[:, 1]).sum()),
            "of",
            len(rows),
        )
    for key in ("within1", "within3", "within2_all", "safe2", "long_edges"):
        print(key, np.sum([v[key] for v in groups[1]], axis=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("private"))
    ap.add_argument("--cubes", action="store_true")
    opts = ap.parse_args()
    if not __debug__:
        ap.error("Do not use Python optimization with verification")
    case(opts.out)
    if opts.cubes:
        benchmark(opts.out / "benchmark.json", 0)
        benchmark(opts.out / "second.json", 1)
