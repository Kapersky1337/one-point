"""One CT point to a local surface in an oriented ZYX crop. Zeel Patel."""

import numpy as np
from scipy.ndimage import gaussian_filter


def features(v, x, z):
    v = gaussian_filter(v.astype("f"), (0.85, 0.8, 0.85))

    def sparse(a):
        return a[z][:, :, x].transpose(0, 2, 1)

    def cov(g, h):
        return sparse(gaussian_filter(g * h, (3, 2, 3)))

    grad = np.gradient(v)
    yy = cov(grad[1], grad[1])
    slopes = [np.clip(-cov(grad[i], grad[1]) / (yy + 5), -0.85, 0.85) for i in (0, 2)]
    return sparse(v), *slopes


def row(cost, offset, penalty=0.19):
    n, k = cost.shape
    adv = np.zeros(cost.shape, dtype=np.int8)
    best = cost[0]
    moves = np.arange(-4, 5, dtype=np.int32)
    idx = np.arange(k)[:, None] - moves
    valid = (idx >= 0) & (idx < k)
    idx = idx.clip(0, k - 1)
    for j in range(1, n):
        r = best[idx] + penalty * (moves - offset[j, :, None]) ** 2
        r[~valid] = np.inf
        choice = np.argmin(r, axis=1)
        best = cost[j] + r[np.arange(k), choice]
        adv[j] = moves[choice]
    depth = np.zeros(n, dtype=np.int32)
    depth[-1] = np.argmin(best)
    for j in range(n - 1, 0, -1):
        depth[j - 1] = depth[j] - adv[j, depth[j]]
    return depth


def grow(fts, x, y, z, method="joint"):
    """x,z are seed indices in a sampled grid. y is a voxel depth in the crop."""
    sig, qz, qx = fts
    nz, nx, ny = sig.shape
    dep = np.zeros((nz, nx), dtype=int)
    loss = np.clip((105 - sig) / 50, 0, 1.3)
    cost = loss[z].copy()
    cost[x] += 0.6 * (np.arange(ny) - y) ** 2
    init = row(cost, qx[z] * 4)
    dep[z] = row(
        loss[z] + 0.1 * (np.arange(ny)[None, :] - init[:, None]) ** 2, qx[z] * 4
    )
    for step in (1, -1):
        for i in range(z + step, nz if step == 1 else -1, step):
            last = dep[i - step]
            est = last + step * 2 * qz[i - step, np.arange(nx), last]
            error = np.arange(ny) - est[:, None]
            cost = loss[i] + 0.22 * error**2
            cost[np.abs(error) > 2.6] = 1e5
            dep[i] = (
                np.argmin(cost, axis=1)
                if method == "independent"
                else row(cost, qx[i] * 4)
            )
    return gaussian_filter(dep.astype("f"), (0.7, 0.55))
