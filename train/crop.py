"""What the network is given: a person cut out of the depth picture, 2.6 m
across around their middle, depth from their middle. Whatever runs the network
must do exactly this."""
import numpy as np

SIDE, ACROSS, DEEP = 192, 2.6, 0.8  # pixels, metres, metres either way


def crop(mm, mask, f):
    """-> (2 x SIDE x SIDE picture, (u, v, pixels across, depth in m) of the crop), or None."""
    ys, xs = np.nonzero(mask & (mm > 0))
    if len(xs) < 200:
        return None
    z0 = float(np.median(mm[ys, xs])) / 1000
    u, v, s = xs.mean() + .5, ys.mean() + .5, ACROSS * f / z0
    g = ((np.arange(SIDE) + .5) / SIDE - .5) * s
    x, y = np.floor(u + g).astype(int), np.floor(v + g).astype(int)
    ix, iy = x.clip(0, mm.shape[1] - 1), y.clip(0, mm.shape[0] - 1)
    here = mask[np.ix_(iy, ix)] & (mm[np.ix_(iy, ix)] > 0) & ((x == ix)[None] & (y == iy)[:, None])
    z = mm[np.ix_(iy, ix)].astype(np.float32) / 1000 - z0
    out = np.empty((2, SIDE, SIDE), np.float32)
    out[0] = np.where(here, (z / DEEP).clip(-1, 1), 1)
    out[1] = here
    return out, np.array([u, v, s, z0], np.float32)


def to_crop(J, c, f, W=512, H=424):
    """Joints (camera space, metres) -> across and down in the crop (-1 to 1 inside), depth from its middle."""
    u, v = W / 2 - J[..., 0] / J[..., 2] * f, H / 2 - J[..., 1] / J[..., 2] * f
    return np.stack([(u - c[0]) / (c[2] / 2), (v - c[1]) / (c[2] / 2), J[..., 2] - c[3]], -1)


def from_crop(q, c, f, W=512, H=424):
    z = q[..., 2] + c[3]
    return np.stack([-(q[..., 0] * c[2] / 2 + c[0] - W / 2) / f * z, -(q[..., 1] * c[2] / 2 + c[1] - H / 2) / f * z, z], -1)
