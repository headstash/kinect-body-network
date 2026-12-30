#!/usr/bin/env python3
"""CMU motion capture (.bvh) as poses the made people take: motions.npz.

  motions.py <folder of .bvh> <out.npz>

For each kept frame (about 10 a second, without the poses much like another:
most of a recording is people standing about): how each of BONES is turned from the
file's T-pose (its first frame), as a 3 x 3 matrix in the world. The data is
from mocap.cs.cmu.edu, "free for use in research and commercial projects
worldwide" (created with funding from NSF EIA-0196217).
"""
import glob, os, sys
import numpy as np
from numba import njit, prange

# ours (the glTF rig's bone) <- CMU's joint, and the joint its direction goes to
BONES = {
    'pelvis': ('Hips', 'LowerBack'), 'spine_02': ('LowerBack', 'Spine'), 'spine_03': ('Spine1', 'Neck1'),
    'neck_01': ('Neck1', 'Head'), 'head': ('Head', None),
    'clavicle_l': ('LeftShoulder', 'LeftArm'), 'upperarm_l': ('LeftArm', 'LeftForeArm'), 'lowerarm_l': ('LeftForeArm', 'LeftHand'), 'hand_l': ('LeftHand', None),
    'clavicle_r': ('RightShoulder', 'RightArm'), 'upperarm_r': ('RightArm', 'RightForeArm'), 'lowerarm_r': ('RightForeArm', 'RightHand'), 'hand_r': ('RightHand', None),
    'thigh_l': ('LeftUpLeg', 'LeftLeg'), 'calf_l': ('LeftLeg', 'LeftFoot'), 'foot_l': ('LeftFoot', 'LeftToeBase'),
    'thigh_r': ('RightUpLeg', 'RightLeg'), 'calf_r': ('RightLeg', 'RightFoot'), 'foot_r': ('RightFoot', 'RightToeBase'),
}


def axis_matrix(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    m = np.zeros((len(deg), 3, 3))
    i = 'XYZ'.index(axis)
    j, k = (i + 1) % 3, (i + 2) % 3
    m[:, i, i] = 1
    m[:, j, j] = m[:, k, k] = c
    m[:, j, k], m[:, k, j] = -s, s
    return m


def read(path):
    """name -> its turn in the world each kept frame (n x 3 x 3); and T-pose places."""
    lines = open(path).read().split('\n')
    joints, stack, at = [], [], 0
    while not lines[at].startswith('MOTION'):
        w = lines[at].split()
        if w and w[0] in ('ROOT', 'JOINT', 'End'):
            joints.append({'name': w[1] if w[0] != 'End' else None, 'parent': stack[-1] if stack else -1, 'channels': []})
            stack.append(len(joints) - 1)
        elif w and w[0] == 'OFFSET':
            joints[stack[-1]]['offset'] = np.array(w[1:4], float)
        elif w and w[0] == 'CHANNELS':
            joints[stack[-1]]['channels'] = w[2:]
        elif w and w[0] == '}':
            stack.pop()
        at += 1
    dt = float(lines[at + 2].split(':')[1])
    rows = [l for l in lines[at + 3:] if l.strip()]
    step = max(1, round(0.1 / dt))
    data = np.array([rows[0].split()] + [r.split() for r in rows[1::step]], float)
    turn, place, c = [], [], 0
    for j in joints:
        local = np.tile(np.eye(3), (len(data), 1, 1))
        for ch in j['channels']:
            if ch.endswith('rotation'):
                local = local @ axis_matrix(ch[0], data[:, c])
            c += 1
        p = j['parent']
        turn.append(local if p < 0 else turn[p] @ local)
        place.append(np.zeros((len(data), 3)) if p < 0 else place[p] + np.einsum('nij,j->ni', turn[p], j['offset']))
    names = {j['name']: i for i, j in enumerate(joints) if j['name']}
    return {n: turn[i] for n, i in names.items()}, {n: place[i][0] for n, i in names.items()}


@njit(parallel=True)
def unlike(p, apart):
    """Which poses to keep: each has some joint at least `apart` metres from where every kept one has it."""
    kept, n = np.empty(len(p), np.int64), 0
    for i in range(len(p)):
        near = np.zeros(16, np.bool_)
        for c in prange(16):
            for k in range(n * c // 16, n * (c + 1) // 16):
                q, far = kept[k], False
                for j in range(p.shape[1]):
                    d = (p[i, j, 0] - p[q, j, 0]) ** 2 + (p[i, j, 1] - p[q, j, 1]) ** 2 + (p[i, j, 2] - p[q, j, 2]) ** 2
                    if d > apart * apart:
                        far = True
                        break
                if not far:
                    near[c] = True
                    break
        if not near.any():
            kept[n] = i
            n += 1
    return kept[:n]


def places(t, d):
    """Hands, elbows, feet, knees and head of a plain skeleton in these poses, turned to face one way."""
    k = {n: i for i, n in enumerate(BONES)}
    way = t[:, k['pelvis']] @ np.array([0, 0, 1.], np.float32)
    a = np.arctan2(way[:, 0], way[:, 2])
    c, s, o = np.cos(a), np.sin(a), np.zeros(len(a))
    back = np.stack([np.stack([c, o, -s], 1), np.stack([o, o + 1, o], 1), np.stack([s, o, c], 1)], 1)
    go = lambda n, m: np.einsum('nij,j->ni', t[:, k[n]], d[k[n]] * m)
    out = []
    chest = go('spine_02', .25) + go('spine_03', .25)
    out.append(chest + go('neck_01', .15))
    for q in 'lr':
        elbow = chest + go('clavicle_' + q, .18) + go('upperarm_' + q, .28)
        out += [elbow + go('lowerarm_' + q, .27), elbow]
        knee = go('thigh_' + q, .43)
        out += [knee + go('calf_' + q, .42), knee]
    return np.einsum('nij,npj->npi', back, np.stack(out, 1)).astype(np.float32)


if __name__ == '__main__':
    turns, whose, tposes = [], [], []
    files = sorted(glob.glob(os.path.join(sys.argv[1], '*.bvh')))
    for f in files:
        t, place = read(f)
        turns.append(np.stack([t[a][1:] @ t[a][0].T for a, _ in BONES.values()], 1).astype(np.float32))
        whose += [int(os.path.basename(f).split('_')[0])] * len(turns[-1])
        d = [(place[b] - place[a]) if b else np.zeros(3) for a, b in BONES.values()]
        tposes.append([v / max(np.linalg.norm(v), 1e-9) for v in d])
    t = np.concatenate(turns)
    every = len(t)
    order = np.random.default_rng(1).permutation(every)
    keep = order[unlike(places(t[order], np.median(tposes, 0)), .10)]
    t, whose = t[keep], np.array(whose)[keep]
    print(every, 'poses,', len(t), 'unlike each other')
    np.savez(sys.argv[2], turns=t, whose=whose, tpose=np.median(tposes, 0).astype(np.float32), bones=list(BONES))
    print(len(files), 'files', t.shape)
    for n, v in zip(BONES, np.median(tposes, 0)):
        print(f'{n:12s}', np.round(v, 2), end='  ')
