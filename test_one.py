"""Offline synthetic tests. No papyrus files are required."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from one_point import read_roi, trace
from tifxyz import write
from tracker import row


class TracerTests(unittest.TestCase):
    def test_curve(self):
        z, y, x = np.indices((81, 81, 81))
        center = 40 + (z - 40) * 0.16 + (x - 40) * 0.11
        data = (
            35
            + 116 * np.exp(-0.5 * ((y - center) / 1.45) ** 2)
            + 95 * np.exp(-0.5 * ((y - center - 17) / 1.7) ** 2)
        ).astype("u1")
        for order in ((0, 1, 2), (1, 0, 2), (0, 2, 1)):
            q, axis = trace(
                data.transpose(order), np.array([40] * 3), np.array([3, 5, 7])
            )
            self.assertEqual(axis, "zyx"[order.index(1)])
            zz, yy, xx = np.moveaxis(
                (q[..., ::-1] - [3, 5, 7])[..., np.argsort(order)], -1, 0
            )
            err = abs(yy - 40 - (zz - 40) * 0.16 - (xx - 40) * 0.11)
            self.assertLess(np.mean(err), 1)
            self.assertLess(np.max(err), 2)
        with tempfile.TemporaryDirectory() as t:
            dest = Path(t)
            write(q, dest, "check", 10)
            d = dest / "check.tifxyz"
            self.assertEqual(
                json.loads((d / "meta.json").read_text())["scale"], [0.25, 0.25]
            )
            for i, k in enumerate("xyz"):
                np.testing.assert_array_equal(
                    tifffile.imread(d / (k + ".tif")), q[..., i]
                )

    def test_formats(self):
        volume = np.arange(64**3, dtype="u1").reshape(64, 64, 64)
        center = np.array([27, 29, 32])
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            tifffile.imwrite(root / "scan.tif", volume, photometric="minisblack")
            (root / ".zarray").write_text(
                json.dumps(
                    {
                        "zarr_format": 2,
                        "dtype": "|u1",
                        "shape": [64] * 3,
                        "chunks": [32] * 3,
                        "order": "C",
                        "compressor": None,
                        "filters": None,
                    }
                )
            )
            for i, j, k in itertools.product(range(2), repeat=3):
                volume[
                    i * 32 : i * 32 + 32, j * 32 : j * 32 + 32, k * 32 : k * 32 + 32
                ].tofile(root / f"{i}.{j}.{k}")
            for f in (root, root / "scan.tif"):
                np.testing.assert_array_equal(
                    read_roi(f, center, 24), volume[3:52, 5:54, 8:57]
                )
                with self.assertRaises(ValueError):
                    read_roi(f, center, 33)

    def test_dp_matches_exhaustive(self):
        rng = np.random.default_rng(47)
        cost = rng.random((4, 6))
        d = rng.standard_normal((4, 6))

        def energy(seq):
            seq = np.asarray(seq)
            return cost[np.arange(4), seq].sum() + 0.19 * np.sum(
                (np.diff(seq) - d[np.arange(1, 4), seq[1:]]) ** 2
            )

        expected = min(
            energy(s)
            for s in itertools.product(range(6), repeat=4)
            if max(abs(np.diff(s))) <= 4
        )
        self.assertAlmostEqual(energy(row(cost, d)), expected)


if __name__ == "__main__":
    unittest.main()
