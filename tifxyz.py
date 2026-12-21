"""Export a dense XYZ array sampled at 4 voxel pitch."""

import json

import numpy as np
import tifffile


def write(p, out, name, voxel_um):
    if p.shape[-1] != 3 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Check coordinate range")
    d = out / (name + ".tifxyz")
    d.mkdir(parents=True, exist_ok=True)
    for i, k in enumerate("xyz"):
        tifffile.imwrite(d / (k + ".tif"), p[..., i], metadata=None)
    tifffile.imwrite(d / "mask.tif", np.full(p.shape[:2], 255, "u1"), metadata=None)
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": name,
        "scale": [0.25, 0.25],
        "bbox": [p.min((0, 1)).tolist(), p.max((0, 1)).tolist()],
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    a, b, c, e = p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]
    area = (
        sum(np.linalg.norm(np.cross(k - a, c - a), axis=-1).sum() for k in (b, e)) / 2
    )
    return {
        "vertices": p.shape[0] * p.shape[1],
        "quads": (p.shape[0] - 1) * (p.shape[1] - 1),
        "area_mm2": float(area * (voxel_um / 1000) ** 2),
        "bbox": meta["bbox"],
    }
