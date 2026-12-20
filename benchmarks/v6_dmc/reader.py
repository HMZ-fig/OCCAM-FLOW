"""Integer token attention and compact response prediction. Inputs are observations and commands."""

from math import isqrt

import numpy as np

from macro import UNIT

Q = 1 << 18


def median(values, axis=0):
    k = values.shape[axis] // 2
    return np.take(np.partition(values, k, axis=axis), k, axis=axis)


def read_tokens(frames, bg, gate):
    # L1 attention over disjoint RGB tokens. Invert the attention CDF at its median.
    sal = np.abs(frames.astype(np.int16) - bg).sum(-1, dtype=np.int32) * gate
    cum = np.cumsum(sal, axis=-1)
    mass = cum[..., -1]
    idx = (cum * 2 < mass[..., None]).sum(-1)

    def take(x):
        return np.take_along_axis(x, idx[..., None], axis=-1)[..., 0]

    rank = (idx + 1) * 128 - (2 * take(cum) - mass) * 64 // np.maximum(take(sal), 1)
    return rank, mass


def divide(n, d):
    return (n + d // 2) // d


def unit_vector(v):
    den = max(isqrt(sum(int(i) ** 2 for i in v)), 1)
    return np.array([divide(int(i) * 2048, den) for i in v], dtype=np.int64)


def axes(values):
    common = np.full(values.shape[1], isqrt(2048**2 // values.shape[1]), dtype=np.int64)
    centered = values - divide(values.sum(1, keepdims=True), values.shape[1])
    cov = centered.T @ centered
    v = cov[:, np.argmax(np.diag(cov))]
    for _ in range(20):
        v = v - divide(int(v.sum()), len(v))
        v = unit_vector(v)
        v = cov @ v
    v = v - divide(int(v.sum()), len(v))
    v = unit_vector(v)
    return np.stack([common, v], axis=1)


class Reader:
    def fit(self, f, g, partial=False):
        sample = f[:, ::5].reshape(-1, *f.shape[-3:]).astype(np.int16)
        self.bg = median(sample)
        self.gate = (
            np.all(sample == self.bg, axis=-1).sum(0) * 5 >= 2 * len(sample)
        ).astype(np.int32)
        z, mass = read_tokens(f, self.bg, self.gate)
        high = g >= 3000
        med = median(mass[high])
        ok = (mass[high] * 5 > med).sum(0)
        reliable = ok * 100 >= high.sum() * 94
        if partial:
            # Lower visibility restricts the neighborhood in which a row
            # has to recur. The full-support criterion remains unchanged.
            self.partial = np.array(True)
            width = self.gate.shape[1]
            for i, count in enumerate(self.gate.sum(1)):
                if count == width:
                    continue
                eligible = (4000 - g) * width <= 1000 * int(count)
                values = mass[..., i][eligible]
                if len(values) < len(f):
                    reliable[i] = False
                    continue
                med[i] = median(values)
                seen = int((values * 5 > med[i]).sum())
                # Square-root weighting interpolates between counting every
                # absence and scaling the required count by sensor availability.
                coverage = int(count) if partial == "weighted" else width
                reliable[i] = (seen * 100) ** 2 * width >= (
                    len(values) * 94
                ) ** 2 * coverage
        ref = median(med[reliable])
        if partial == "robust":
            # Same-support channels should have comparable typical residual
            # mass. Bound the influence of other components with a median
            # absolute deviation and a relative quantization tolerance.
            mad = median(np.abs(med[reliable] - ref))
            reliable &= np.abs(med - ref) <= max(4 * mad, ref // 8)
        self.ids = np.flatnonzero(
            reliable & (med * 3 >= 2 * ref) & (med * 2 <= 3 * ref)
        )
        if len(self.ids) < 3:
            raise ValueError("insufficient reliable tokens")
        self.gate = self.gate[self.ids]
        self.bg = self.bg[self.ids]
        self.floor = med[self.ids] // 5
        z = z[..., self.ids]
        valid = (mass[..., self.ids] > self.floor).all(-1)
        paired = valid[::2] & valid[1::2] & high[::2] & high[1::2]
        self.center = np.full(
            len(self.ids), median(((z[::2][paired] + z[1::2][paired]) // 2).ravel())
        )
        self.w = axes(z[valid & high] - self.center)
        return self.project(z), valid

    def project(self, z):
        return divide((z - self.center) @ self.w, 8192)

    def __call__(self, frame):
        z, mass = read_tokens(frame[self.ids], self.bg, self.gate)
        visible = mass > self.floor
        if getattr(self, "partial", False) and not visible.all() and visible.sum() >= 2:
            # Estimate the same orthogonal coefficients on the visible support.
            w = self.w[visible]
            gram = w.T @ w
            a, b, c = int(gram[0, 0]), int(gram[0, 1]), int(gram[1, 1])
            det = a * c - b * b
            if det > 0:
                x, y = map(int, (z - self.center)[visible] @ w)
                return np.array(
                    [
                        divide(512 * (c * x - b * y), det),
                        divide(512 * (a * y - b * x), det),
                    ]
                ), int(visible.sum())
        return self.project(np.where(mass > self.floor, z, self.center)), int(
            (mass > self.floor).sum()
        )


def linfit(x, y):
    """Fraction-free elimination. The small normal equations have integer entries."""
    n = x.shape[1]
    a = (x.T @ x).tolist()
    b = (x.T @ y).tolist()
    for i in range(n):
        a[i][i] += max(1, a[i][i] // 10000)
        a[i] += b[i]
    prev = 1
    for k in range(n):
        row = a[k]
        for i in range(k + 1, n):
            c = a[i]
            for j in range(k + 1, n + y.shape[1]):
                c[j] = (row[k] * c[j] - c[k] * row[j]) // prev
            c[k] = 0
        prev = row[k]
    out = [[0] * y.shape[1] for _ in range(n)]
    for i in reversed(range(n)):
        for j in range(y.shape[1]):
            out[i][j] = divide(
                a[i][n + j] * Q - sum(a[i][k] * out[k][j] for k in range(i + 1, n)),
                a[i][i],
            )
    return np.array(out, dtype=np.int64).T


def fit_dynamics(z, u, valid, k):
    data = []
    for i, t in zip(*np.where(valid)):
        if (
            t < k
            or t + k >= valid.shape[1]
            or not valid[i, t - k]
            or not valid[i, t + k]
        ):
            continue
        data.append(
            [
                *z[i, t],
                *(z[i, t] - z[i, t - k]),
                *u[i, t - k + 1 : t + k + 1],
                *(z[i, t + k] + z[i, t - k] - 2 * z[i, t]),
            ]
        )
    x = np.array(data, dtype=np.int64)
    x[:, 0] = 0
    x[:, 2] = 0
    weights = linfit(x[:, :-2], x[:, -2:])
    a = np.zeros((4 + k, 4 + k), dtype=np.int64)
    a[:4] = np.vstack((weights[:, :-k],) * 2)
    a[:4, :4] += np.eye(4, dtype=np.int64) * Q
    a[:2, 2:4] += np.eye(2, dtype=np.int64) * Q
    b = np.r_[np.tile(weights[:, -k:].sum(1), 2), np.full(k, Q)]
    return a, b


def feedback(a, b, price=64, w=1, h=30):
    """Minimize a finite sum of predicted squared latent deviations and action effort."""
    n = len(b)
    q = [[0] * n for _ in range(n)]
    q[0][0], q[1][1] = Q, Q * w
    a, b = a.tolist(), b.tolist()
    p = q
    for _ in range(h):
        pb = [divide(sum(row[i] * b[i] for i in range(n)), Q) for row in p]
        den = price * Q + divide(sum(x * y for x, y in zip(pb, b)), Q)
        gain = [divide(sum(pb[i] * col[i] for i in range(n)), den) for col in zip(*a)]
        pa = [
            [
                divide(sum(x * y for x, y in zip(row, col)) - pb[i] * gain[j], Q)
                for j, col in enumerate(zip(*a))
            ]
            for i, row in enumerate(p)
        ]
        p = [
            [
                q[i][j] + divide(sum(x * y for x, y in zip(row, col)), Q)
                for j, col in enumerate(zip(*pa))
            ]
            for i, row in enumerate(zip(*a))
        ]
        p = [[divide(p[i][j] + p[j][i], 2) for j in range(n)] for i in range(n)]
    return np.array(gain, dtype=np.int64)


def command(gain, z, u, k):
    s = np.r_[z[-1], z[-1] - z[-1 - k], u[-k:]]
    return max(-UNIT, min(UNIT, int(divide(-gain @ s, Q))))
