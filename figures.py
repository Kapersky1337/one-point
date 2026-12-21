"""Build registered sections, mapped fiber views and a screened review patch."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, label, map_coordinates

from patch import NAME, X, Z, coords
from source import depths, retrieve, sample, volume


def font(size):
    for name in ("/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def gray(v):
    return Image.fromarray(
        np.clip((v.astype("f") - 28) * 1.75, 0, 255).astype("u1")
    ).convert("RGB")


def canvas(size):
    return Image.new("RGB", size, "#11151b")


def put(img, pos, text, size=21, c="#f4f4f2"):
    ImageDraw.Draw(img).text(pos, text, fill=c, font=font(size))


def line(im, y, lo, color, mag=2):
    pts = np.stack([np.arange(len(y)), y - lo], axis=-1) * mag
    ImageDraw.Draw(im).line([tuple(i) for i in pts], fill=color, width=2)


def cross(cache, out, paths, scan):
    im = canvas((1576, 1280))
    put(
        im,
        (32, 24),
        "PHerc. 0139     /     Following one CT band through a trace crossing",
        34,
    )
    put(
        im,
        (32, 77),
        "Second acquisition, 78 keV     •     Registered in the 113 keV frame     •     Vertical coordinate is Y, increasing down",
        21,
        "#c3cbd6",
    )
    for i, (x, z0, axis, title) in enumerate(
        [
            (2853, None, np.arange(4612, 4989), "X 2853    /    Z 4612 to 4988"),
            (2760, None, np.arange(4612, 4989), "X 2760    /    Z 4612 to 4988"),
            (None, 4863, np.arange(2704, 3057), "Z 4863    /    X 2704 to 3056"),
        ]
    ):
        ylo = 2350 if x == 2853 else (2370 if x else 2340)
        yhi = ylo + 156
        a, b = np.meshgrid(
            np.arange(axis[0], axis[-1] + 0.1, 0.5), np.arange(ylo, yhi, 0.5)
        )
        pts = np.stack(
            [np.full_like(a, x), b, a] if x else [a, b, np.full_like(a, z0)], axis=2
        )
        raw = gray(sample(scan, pts, True))
        left, right = raw.copy(), raw.copy()
        xx = np.array([x]) if x else axis
        zz = axis if x else np.array([z0])
        for k, c in [(47, "#02dcea"), (48, "#ffcf4b")]:
            line(left, depths(cache, k, xx, zz).ravel(), ylo, c)
        idx = np.array(
            np.broadcast_arrays((zz[:, None] - Z[0]) / 4, (xx[None, :] - X[0]) / 4)
        )
        y = map_coordinates(paths["tracked"][::2], idx, order=1)
        line(right, y.ravel(), ylo, "#f87755")
        y = 126 + i * 376
        put(im, (32, y), title, 19, "#dddee0")
        if i == 0:
            put(im, (479, y), "w047", 20, "#02dcea")
            put(im, (554, y), "w048", 20, "#ffcf4b")
            put(im, (800, y), "Single point at (2852, 2456, 4862)", 20, "#f87755")
        im.paste(left, (24, y + 36))
        im.paste(right, (798, y + 36))
    put(
        im,
        (32, 1253),
        "Zeel Patel    /    Vesuvius Challenge data, Angelotti et al.    /    CC BY-NC 4.0    /    Proposed local surface. Layer identity unresolved.",
        17,
        "#a9b0bf",
    )
    im.save(out / "sections.png")


def fiber(out, paths, scan):
    a, b = np.meshgrid(
        np.arange(X[0], X[-1] + 0.1, 0.5), np.arange(Z[0], Z[-1] + 0.1, 0.5)
    )
    idx = np.asarray([(b - Z[0]) / 4, (a - X[0]) / 4])
    im = canvas((1490, 1776))
    put(im, (24, 16), "PHerc. 0139     /     CT texture along each surface", 34)
    put(
        im,
        (24, 62),
        "78 keV    /    Same X and Z window, contrast and scale    /    Average of three samples spanning one primary voxel in Y",
        20,
        "#b2becd",
    )
    for i, (k, title) in enumerate(
        [
            ("w47", "Published w047"),
            ("w48", "Published w048"),
            ("independent", "Independent columns"),
            ("tracked", "Coupled rows from one point"),
        ]
    ):
        y = map_coordinates(paths[k][::2], idx, order=1)
        u = np.mean(
            [
                sample(scan, np.stack([a, y + dy, b], axis=2), True)
                for dy in (-0.5, 0, 0.5)
            ],
            axis=0,
        )
        enhanced = np.clip((u - gaussian_filter(u, 6)) * 3 + u * 1.1, 0, 255)
        excerpt = Image.fromarray(enhanced.astype("u1"))
        x0, y0 = 24 + 736 * (i % 2), 102 + 820 * (i // 2)
        put(im, (x0, y0), title, 23)
        im.paste(excerpt, (x0, y0 + 40))
    put(
        im,
        (24, 1735),
        "Same local sharpening on each panel. Mixed fibers and gaps can remain. Zeel Patel    /    Angelotti et al.    /    CC BY-NC 4.0",
        18,
        "#a9b0bf",
    )
    im.save(out / "texture.png")


def screen(out, cache, paths, v, w):
    a = paths["tracked"][::2]
    b = paths["secondary"][::2]
    p = coords(a, X, Z[::2]).astype("f")
    dist = np.full(a.shape, np.inf)
    for k in range(45, 51):
        d = depths(cache, k, X, Z[::2], nearest=a)
        dist = np.fmin(dist, abs(a - d))
    agreement = abs(a - b) <= 2
    support = (sample(v, p, False) >= 50) & (sample(w, p, True) >= 50)
    evidence = (dist > 6) & agreement & support
    # Visual veto defined after inspecting the dark void in the texture panel.
    veto = (p[..., 0] >= 2820) & (p[..., 0] <= 2964) & (p[..., 2] <= 4840)
    ok = evidence & ~veto
    bad = np.zeros_like(ok)
    for first, last in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        a, b = p[first], p[last]
        low = (
            np.minimum.reduce(
                [sample(w, a + t * (b - a), True) for t in np.arange(9) / 8]
            )
            < 50
        )
        reject = low & ok[first] & ok[last]
        bad[first] |= reject
        bad[last] |= reject
    ok &= ~bad
    quads = ok[1:, 1:] & ok[1:, :-1] & ok[:-1, 1:] & ok[:-1, :-1]
    regions, n = label(quads)
    size = np.bincount(regions.ravel())
    complete = quads & (size[regions] >= 8)
    mask = np.zeros_like(ok)
    for i in [0, 1]:
        for j in [0, 1]:
            mask[i : i + len(complete), j : j + complete.shape[1]] |= complete
    quads = mask[1:, 1:] & mask[1:, :-1] & mask[:-1, 1:] & mask[:-1, :-1]
    meta = json.loads((out / (NAME + ".tifxyz") / "meta.json").read_text())
    name = NAME + "-screened"
    d = out / (name + ".tifxyz")
    d.mkdir(exist_ok=True)
    meta.update(uuid=name, bbox=[p[mask].min(0).tolist(), p[mask].max(0).tolist()])
    (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    assert not (mask & veto).any()
    p[~mask] = -1
    for i, k in enumerate("xyz"):
        tifffile.imwrite(d / (k + ".tif"), p[..., i], metadata=None)
    tifffile.imwrite(d / "mask.tif", mask.astype("u1") * 255, metadata=None)
    tally = {
        "distance_over_6": int((dist > 6).sum()),
        "agreed": int(agreement.sum()),
        "lit": int(support.sum()),
        "all_three": int(evidence.sum()),
        "vetoed": int((evidence & veto).sum()),
        "weak_edge": int(bad.sum()),
        "kept": int(mask.sum()),
        "quads": int(quads.sum()),
        "largest_before_filter": int(size[1:].max()),
        "components_before": int(n),
    }
    print(tally)
    (out / "screen.json").write_text(json.dumps(tally, indent=2) + "\n")
    np.savez(
        out / "selection.npz",
        distance=dist,
        agreement=agreement,
        lit=support,
        kept=mask,
        veto=veto,
    )
    # Show the full tracked texture beside exactly the surviving complete quads.
    a, b = np.meshgrid(
        np.arange(X[0], X[-1] + 0.1, 0.5), np.arange(Z[0], Z[-1] + 0.1, 0.5)
    )
    idx = np.asarray([(b - Z[0]) / 4, (a - X[0]) / 4])
    y = map_coordinates(paths["tracked"][::2], idx, order=1)
    u = sample(w, np.stack([a, y, b], axis=-1), True)
    view = gray(u)
    only = view.copy()
    present = quads[
        np.minimum(idx[0].astype(int), quads.shape[0] - 1),
        np.minimum(idx[1].astype(int), quads.shape[1] - 1),
    ]
    only.paste((27, 32, 41), (0, 0, only.width, only.height), Image.fromarray(~present))
    ImageDraw.Draw(view).rectangle((232, 0, 520, 456), outline="#ff886a", width=3)
    panel = canvas((1490, 905))
    put(panel, (24, 16), "PHerc. 0139     /     What survives review", 34)
    put(panel, (24, 70), "Full proposal    /    Manual exclusion in orange", 21)
    put(panel, (760, 70), f"Screened    /    {int(quads.sum()):,} complete quads", 21)
    panel.paste(view, (24, 108))
    panel.paste(only, (760, 108))
    put(
        panel,
        (24, 875),
        "78 keV scan in primary coordinates. Horizontal X, vertical Z. Zeel Patel    /    Angelotti et al.    /    CC BY-NC 4.0",
        18,
        "#a9b0bf",
    )
    panel.save(out / "screen.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("private/cache"))
    ap.add_argument("--out", type=Path, default=Path("private"))
    args = ap.parse_args()
    retrieve(args.cache)
    scan = volume(args.cache, True)
    with np.load(args.out / "paths.npz") as arrays:
        paths = dict(arrays)
    screen(args.out, args.cache, paths, volume(args.cache), scan)
    cross(args.cache, args.out, paths, scan)
    fiber(args.out, paths, scan)
