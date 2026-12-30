#!/usr/bin/env python3
"""The trained network against the test clips' true joints (other
characters, other motions than it was trained on): each picture by itself, no filter.

  score_clips.py <work folder> <clip...>   (on the processor)

The person is cut out with the clip's own answer (what is within 0.8 m of
their middle and off the floor), so finding them is not part of this number.
"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crop import crop, from_crop
from train import Net

W, H = 512, 424


def load(work):
    net = Net().eval()
    net.load_state_dict(torch.load(work + '/last.pt', map_location='cpu')['kept'])
    return net


def person(path, every=1):
    """A clip's focal length, and each frame's seconds, depth, the person's pixels and true joints."""
    m = np.memmap(path, np.uint8, 'r')
    xy = m[8:8 + W * H * 8].view('f4').reshape(H, W, 2)
    rec = np.dtype([('seq', 'u8'), ('t', 'f8'), ('mm', 'u2', (H, W)), ('grey', 'u1', (H, W)), ('n', 'i4'), ('J', 'f4', (6, 25, 3))])

    def frames():
        for k in np.memmap(path, rec, 'r', offset=8 + W * H * 8)[::every]:
            mm, J = np.array(k['mm']), np.array(k['J'][0])
            z = mm / 1000
            up = xy[..., 1] * z + 1.0  # the sensor is 1 m up, level
            yield float(k['t']), mm, (mm > 0) & (np.abs(z - J[0, 2]) < .8) & (up > .05) & (np.abs(xy[..., 0] * z - J[0, 0]) < 1.2), J

    return float((W - 1) / (xy[0, 0, 0] - xy[0, -1, 0])), frames()


if __name__ == '__main__':
    torch.set_num_threads(4)
    net = load(sys.argv[1])
    for path in sys.argv[2:]:
        f, frames = person(path, 6)
        X, C, T = [], [], []
        for _, mm, mask, J in frames:
            got = crop(mm, mask, f)
            if got:
                X.append(got[0]), C.append(got[1]), T.append(J)
        with torch.no_grad():
            q = torch.cat([net(torch.from_numpy(np.stack(X[i:i + 16])))[0] for i in range(0, len(X), 16)]).numpy()
        e = np.linalg.norm(np.stack([from_crop(a, c, f) for a, c in zip(q, C)]) - np.stack(T), axis=-1).mean(0) * 1000
        g = lambda *j: e[list(j)].mean()
        print(f'{os.path.basename(path)[:-5]:9s} {e.mean():4.0f} mm   head {g(3):.0f} shoulders {g(4, 8):.0f} elbows {g(5, 9):.0f} wrists {g(6, 10):.0f} hips {g(12, 16):.0f} knees {g(13, 17):.0f} ankles {g(14, 18):.0f} feet {g(15, 19):.0f}  worst {e.max():.0f}', flush=True)
