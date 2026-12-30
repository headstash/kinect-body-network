#!/usr/bin/env python3
"""The network's answer to every frame of a clip, to try a filter on without a GPU.

  answers.py <work folder> <out folder> <clip...>   (on the processor)

Writes <clip>.answers: for each frame its seconds, then 25 x (x, y, z, the
error the network expects in metres), then the 25 true joints; all floats. The
person is cut out with the clip's own answer, as in score_clips.py.
"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crop import crop, from_crop
from score_clips import W, H, load, person

if __name__ == '__main__':
    torch.set_num_threads(3)
    net = load(sys.argv[1])
    for path in sys.argv[3:]:
        f, frames = person(path)
        rows = []
        for t, mm, mask, J in frames:
            got = crop(mm, mask, f)
            if got:
                rows.append((t, got[0], got[1], J))
        with torch.no_grad():
            out = [net(torch.from_numpy(np.stack([r[1] for r in rows[i:i + 16]])))[:2] for i in range(0, len(rows), 16)]
        q, sure = torch.cat([o[0] for o in out]).numpy(), torch.cat([o[1] for o in out]).exp().numpy()
        name = os.path.join(sys.argv[2], os.path.basename(path)[:-5] + '.answers')
        with open(name, 'wb') as o:
            for (t, _, c, J), a, s in zip(rows, q, sure):
                o.write(np.float32(t).tobytes() + np.concatenate([from_crop(a, c, f), s[:, None]], 1).astype('f4').tobytes() + J.astype('f4').tobytes())
        e = np.stack([np.linalg.norm(from_crop(a, c, f) - J, axis=-1) for (_, _, c, J), a in zip(rows, q)])
        print(os.path.basename(path)[:-5], len(rows), 'frames, error', round(e.mean() * 1000), 'mm; expected', round(float(sure.mean()) * 1000), 'mm; how well they go together', round(float(np.corrcoef(e.ravel(), sure.ravel())[0, 1]), 2), flush=True)
