"""Made people as the Kinect v2 sees them, with every joint known.

People(...).one(rng) -> depth picture (mm, uint16, 424 x 512), the 25 joints
(the Kinect SDK's order, in camera space: metres, x to the sensor's left, y
up, z away), and the floor (normal, height). Drawn on the processor. The
bodies are MakeHuman's (CC0), posed by motions.py's motions.
"""
import json, os, struct
import numpy as np
from numba import njit

W, H, F = 512, 424, 365.5
GROW = ('shoulders', 'upper arms', 'forearms', 'chest', 'back', 'v shape', 'stomach tone', 'thighs', 'calves', 'muscle', 'weight')


def load_glb(path):
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[12:16])[0]
    j, B = json.loads(b[20:20 + n]), b[28 + n:]
    T = {5126: 'f4', 5123: 'u2', 5121: 'u1', 5125: 'u4'}
    N = {'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'SCALAR': 1, 'MAT4': 16}

    def view(v, t, count, off=0):
        return np.frombuffer(B, T[t], count, j['bufferViews'][v].get('byteOffset', 0) + off)

    def acc(i):
        a, k = j['accessors'][i], N[j['accessors'][i]['type']]
        out = view(a['bufferView'], a['componentType'], a['count'] * k, a.get('byteOffset', 0)).reshape(-1, k).copy() if 'bufferView' in a else np.zeros((a['count'], k), T[a['componentType']])
        if 'sparse' in a:
            s = a['sparse']
            at = view(s['indices']['bufferView'], s['indices']['componentType'], s['count'], s['indices'].get('byteOffset', 0))
            out[at] = view(s['values']['bufferView'], a['componentType'], s['count'] * k, s['values'].get('byteOffset', 0)).reshape(-1, k)
        return out

    mesh, skin = j['meshes'][0], j['skins'][0]
    parts = {k: [] for k in ('v', 'n', 'j', 'w', 'f', 't')}
    base = 0
    for p in mesh['primitives']:
        a = p['attributes']
        parts['v'].append(acc(a['POSITION'])), parts['n'].append(acc(a['NORMAL']))
        parts['j'].append(acc(a['JOINTS_0'])), parts['w'].append(acc(a['WEIGHTS_0']))
        parts['f'].append(acc(p['indices']).reshape(-1, 3).astype(np.int32) + base)
        parts['t'].append(np.stack([acc(t['POSITION']) for t in p['targets']]))
        base += len(parts['v'][-1])
    out = {k: np.concatenate(v, 1 if k == 't' else 0) for k, v in parts.items()}
    w = out['w'].astype(np.float32)
    out['w'] = w / w.sum(1, keepdims=True)
    nodes = j['nodes']
    up = {c: i for i, x in enumerate(nodes) for c in x.get('children', [])}
    ids = skin['joints']
    out['bones'] = [nodes[i]['name'] for i in ids]
    out['parent'] = [ids.index(up[i]) if up.get(i) in ids else -1 for i in ids]
    ib = acc(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
    out['rest'] = np.linalg.inv(ib)[:, :3, 3].astype(np.float32)
    out['sliders'] = mesh['extras']['targetNames']
    return out


@njit(cache=True, fastmath=True)
def skin(v, joints, weights, R, S, P, rest, out):
    for i in range(len(v)):
        x = y = z = 0.0
        for k in range(4):
            w = weights[i, k]
            if w <= 0:
                continue
            b = joints[i, k]
            dx, dy, dz = (v[i, 0] - rest[b, 0]) * S[b], (v[i, 1] - rest[b, 1]) * S[b], (v[i, 2] - rest[b, 2]) * S[b]
            x += w * (R[b, 0, 0] * dx + R[b, 0, 1] * dy + R[b, 0, 2] * dz + P[b, 0])
            y += w * (R[b, 1, 0] * dx + R[b, 1, 1] * dy + R[b, 1, 2] * dz + P[b, 1])
            z += w * (R[b, 2, 0] * dx + R[b, 2, 1] * dy + R[b, 2, 2] * dz + P[b, 2])
        out[i, 0], out[i, 1], out[i, 2] = x, y, z


@njit(cache=True, fastmath=True)
def draw(p, faces, inv, W, H, F):
    """p: camera space (x right in the picture, y down, z away); inv: 1/z kept, 0 for nothing."""
    for t in range(len(faces)):
        a, b, c = faces[t, 0], faces[t, 1], faces[t, 2]
        if p[a, 2] < 0.3 or p[b, 2] < 0.3 or p[c, 2] < 0.3:
            continue
        ia, ib, ic = 1 / p[a, 2], 1 / p[b, 2], 1 / p[c, 2]
        ax, ay = p[a, 0] * F * ia + W / 2 - .5, p[a, 1] * F * ia + H / 2 - .5
        bx, by = p[b, 0] * F * ib + W / 2 - .5, p[b, 1] * F * ib + H / 2 - .5
        cx, cy = p[c, 0] * F * ic + W / 2 - .5, p[c, 1] * F * ic + H / 2 - .5
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-9:
            continue
        x0, x1 = max(0, int(np.ceil(min(ax, bx, cx)))), min(W - 1, int(np.floor(max(ax, bx, cx))))
        y0, y1 = max(0, int(np.ceil(min(ay, by, cy)))), min(H - 1, int(np.floor(max(ay, by, cy))))
        k = 1 / area
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((bx - x) * (cy - y) - (by - y) * (cx - x)) * k
                v = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) * k
                w = 1 - u - v
                if u >= -1e-6 and v >= -1e-6 and w >= -1e-6:
                    q = u * ia + v * ib + w * ic
                    if q > inv[y, x]:
                        inv[y, x] = q


def turn(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def between(a, b):
    """The least turn taking direction a to b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = np.cross(a, b)
    s = np.linalg.norm(c)
    return np.eye(3) if s < 1e-8 else turn(c, np.arctan2(s, a @ b))


def sensor_faults(mm, rng):
    """Noise growing with distance; no depth, or a depth between, where it steps."""
    step = np.zeros(mm.shape, bool)
    d = np.abs(np.diff(mm, axis=1)) > 80
    step[:, 1:] |= d
    step[:, :-1] |= d
    d = np.abs(np.diff(mm, axis=0)) > 80
    step[1:] |= d
    step[:-1] |= d
    z = mm / 1000
    out = mm + rng.standard_normal(mm.shape, np.float32) * (1 + rng.uniform(.3, .9) * z * z)
    r = rng.random(mm.shape, np.float32)
    out[step & (r < rng.uniform(.3, .8))] = 0
    out[(mm == 0) | (r > 1 - rng.choice([0, .002, .02, .2], p=[.4, .3, .2, .1]))] = 0
    return np.clip(out + .5, 0, 65535).astype(np.uint16)


class People:
    def __init__(self, bodies, motions, keep=None):
        self.bodies = [load_glb(b) for b in bodies]
        m = np.load(motions)
        self.turns = m['turns'] if keep is None else m['turns'][np.isin(m['whose'], keep)]
        self.names = [str(b) for b in m['bones']]
        self.other = [self.names.index(n[:-1] + {'l': 'r', 'r': 'l'}[n[-1]] if n[-2:] in ('_l', '_r') else n) for n in self.names]
        self.tpose = m['tpose'].astype(float)
        for b in self.bodies:
            i = {n: k for k, n in enumerate(b['bones'])}
            b['i'] = i
            ends = {'pelvis': 'spine_01', 'spine_02': 'spine_03', 'spine_03': 'neck_01', 'neck_01': 'head'}
            for s in 'lr':
                ends |= {f'clavicle_{s}': f'upperarm_{s}', f'upperarm_{s}': f'lowerarm_{s}', f'lowerarm_{s}': f'hand_{s}', f'thigh_{s}': f'calf_{s}', f'calf_{s}': f'foot_{s}', f'foot_{s}': f'ball_{s}'}
            # Each driven bone turned to the motions' T-pose first.
            b['toT'] = []
            for n, d in zip(self.names, m['tpose']):
                if n in ('pelvis', 'spine_02', 'spine_03', 'neck_01', 'head', 'foot_l', 'foot_r', 'clavicle_l', 'clavicle_r'):
                    b['toT'].append(np.eye(3))  # the two rigs stand alike here
                elif n.startswith('hand'):
                    b['toT'].append(b['toT'][-1])
                else:
                    b['toT'].append(between(b['rest'][i[ends[n]]] - b['rest'][i[n]], d.astype(float)))
            b['drives'] = [self.names.index(n) if n in self.names else -1 for n in b['bones']]
            head = b['w'] * (b['j'] == i['head'])
            b['head'] = head.sum(1)
            b['top'] = b['v'][b['head'] > .9][:, 1].max()
            part = np.array([0 if n.startswith(('thigh', 'calf')) else 1 if n.startswith(('spine', 'pelvis', 'clavicle', 'upperarm', 'lowerarm')) else 2 for n in b['bones']])
            b['part'] = part[b['j'][np.arange(len(b['j'])), b['w'].argmax(1)]]

    def body(self, rng):
        """A body standing at the origin, y up, in some pose: points, faces, 25 joints."""
        b = self.bodies[rng.integers(len(self.bodies))]
        i = b['i']
        v = b['v'].copy()
        for k, name in enumerate(b['sliders']):
            if name[-1] in '+-':
                if name[-1] == '+' and rng.random() < .6:  # one side of each pair
                    v += b['t'][k + rng.integers(2)] * rng.uniform(0, 1)
        # Clothes and hair: the surface pushed out, in folds.
        out = np.zeros(len(v), np.float32)
        for part, p, most in ((0, .7, .035), (1, .75, .04)):
            if rng.random() < p:
                f = rng.uniform(8, 30, 3)
                folds = .6 + .4 * np.sin(b['v'] @ f + rng.uniform(0, 6))
                out += (b['part'] == part) * folds.astype(np.float32) * rng.uniform(.005, most)
        if rng.random() < .12:  # a coat, a wide skirt: chest to thighs as one loose shape
            y = b['v'][:, 1]
            coat = np.clip((y - rng.uniform(.4, .8)) * 8, 0, 1) * np.clip((1.5 - y) * 8, 0, 1) * (b['part'] < 2)
            out += coat.astype(np.float32) * rng.uniform(.03, .09)
        if rng.random() < .75:
            hair = np.clip((b['v'][:, 1] - b['top'] + rng.uniform(.1, .3)) * 12, 0, 1) * np.clip(1 - (b['v'][:, 2] - .08) * rng.uniform(5, 14), 0, 1)
            out += b['head'] * hair.astype(np.float32) * rng.uniform(.005, .06)
        v += b['n'] * out[:, None]

        t = self.turns[rng.integers(len(self.turns))].astype(float)
        if rng.random() < .5:  # the other way round, left for right
            m = np.diag([-1., 1, 1])
            t = np.stack([m @ t[self.other[x]] @ m for x in range(len(t))])
        # Beyond the motions recorded: arms and legs moved from where they were.
        more = rng.random()
        k = {n: x for x, n in enumerate(self.names)}
        for s in 'lr':
            if more < .55:
                d = turn(rng.standard_normal(3), rng.normal(0, .35))
                for n in ('upperarm_', 'lowerarm_', 'hand_'):
                    t[k[n + s]] = d @ t[k[n + s]]
                d = turn(rng.standard_normal(3), rng.normal(0, .35))
                for n in ('lowerarm_', 'hand_'):
                    t[k[n + s]] = d @ t[k[n + s]]
            if more < .3:
                d = turn(rng.standard_normal(3), rng.normal(0, .2))
                for n in ('thigh_', 'calf_', 'foot_'):
                    t[k[n + s]] = d @ t[k[n + s]]
        # Its bones in the world: turned, each part of the body a little longer or shorter.
        size = rng.uniform(.82, 1.1) if rng.random() < .9 else rng.uniform(.55, .82)
        arm, leg, neck = rng.normal(1, .05, 3).clip(.88, 1.12)
        n = len(b['bones'])
        R, S, P = np.zeros((n, 3, 3)), np.ones(n), np.zeros((n, 3))
        # Hands in front of the body (arms crossed, a phone, a drink, on the decks): what depth cameras get wrong.
        front = rng.random() < .15
        for again in range(2 if front else 1):
          if again:
            facing = t[k['spine_03']] @ [0, 0, 1.]
            across, up = t[k['spine_03']] @ [1., 0, 0], t[k['spine_03']] @ [0, 1., 0]
            chest = (P[i['upperarm_l']] + P[i['upperarm_r']]) / 2
            for s, sign in (('l', 1), ('r', -1)):
                if rng.random() < .2:
                    continue
                a, l, h = (P[i[x + s]] for x in ('upperarm_', 'lowerarm_', 'hand_'))
                L1, L2 = np.linalg.norm(l - a), np.linalg.norm(h - l)
                to = chest + (facing * rng.uniform(.13, .4) + across * sign * rng.uniform(-.22, .2) + up * rng.uniform(-.45, .15)) * size - a
                far = np.clip(np.linalg.norm(to), abs(L1 - L2) + .02, (L1 + L2) * .99)
                to = to / np.linalg.norm(to)
                bend = across * sign * rng.uniform(.3, 1.2) - up * rng.uniform(.2, 1.2) - facing * rng.uniform(-.2, .5)  # the elbow: out and down
                bend = bend - to * (bend @ to)
                bend /= np.linalg.norm(bend)
                x = (L1 ** 2 + far ** 2 - L2 ** 2) / (2 * far)
                elbow = to * x + bend * np.sqrt(max(L1 ** 2 - x ** 2, 0))
                for bone, way in (('upperarm_', elbow), ('lowerarm_', to * far - elbow)):
                    q = k[bone + s]
                    t[q] = between(t[q] @ self.tpose[q], way) @ t[q]
                t[k['hand_' + s]] = turn(rng.standard_normal(3), rng.normal(0, .3)) @ t[k['lowerarm_' + s]]
          for j, name in enumerate(b['bones']):
            p = b['parent'][j]
            d = b['drives'][j]
            R[j] = t[d] @ b['toT'][d] if d >= 0 else (R[p] if p >= 0 else np.eye(3))
            if name == 'spine_01':
                R[j] = t[k['pelvis']]
            S[j] = size * (arm if 'arm_' in name else leg if name.startswith(('thigh', 'calf')) else neck if name.startswith(('neck', 'head')) else 1)
            P[j] = P[p] + R[p] @ (b['rest'][j] - b['rest'][p]) * S[p] if p >= 0 else b['rest'][j] * size
        # Fingers curled by some amount.
        for s, sign in (('l', 1), ('r', -1)):
            curl = rng.uniform(-.1, .7)
            across = R[i['hand_' + s]] @ np.cross(b['rest'][i['middle_01_' + s]] - b['rest'][i['hand_' + s]], b['rest'][i['index_01_' + s]] - b['rest'][i['pinky_01_' + s]])
            along = R[i['hand_' + s]] @ (b['rest'][i['index_01_' + s]] - b['rest'][i['pinky_01_' + s]])
            for f in ('index', 'middle', 'ring', 'pinky'):
                for q in (1, 2, 3):
                    j = i[f'{f}_0{q}_{s}']
                    p = b['parent'][j]
                    P[j] = P[p] + R[p] @ (b['rest'][j] - b['rest'][p]) * S[p]
                    R[j] = turn(along, sign * curl * q) @ R[i['hand_' + s]]
        points = np.empty_like(v)
        skin(v, b['j'], b['w'], R.astype(np.float32), S.astype(np.float32), P.astype(np.float32), b['rest'], points)

        def tip(j, d):  # past a bone's own place, along its rest direction
            return P[i[j]] + R[i[j]] @ np.asarray(d) * S[i[j]]

        half = lambda a, c: (a + c) / 2
        at = lambda name: P[i[name]]
        rest = lambda name: b['rest'][i[name]]
        J = np.zeros((25, 3))
        J[0], J[1], J[20] = at('pelvis'), at('spine_03'), at('neck_01')
        J[2] = half(at('neck_01'), at('head'))
        J[3] = tip('head', [0, (b['top'] - rest('head')[1]) / 2, 0])
        for s, a, l, tips in (('l', 4, 12, 21), ('r', 8, 16, 23)):
            J[a], J[a + 1], J[a + 2] = at('upperarm_' + s), at('lowerarm_' + s), at('hand_' + s)
            J[a + 3] = half(at('hand_' + s), at('middle_01_' + s))
            J[tips] = tip('middle_03_' + s, (rest('middle_03_' + s) - rest('middle_02_' + s)) * .9)
            J[tips + 1] = tip('thumb_03_' + s, (rest('thumb_03_' + s) - rest('thumb_02_' + s)) * .8)
            J[l], J[l + 1], J[l + 2], J[l + 3] = at('thigh_' + s), at('calf_' + s), at('foot_' + s), at('ball_' + s)
        low = points[:, 1].min()
        points[:, 1] -= low
        J[:, 1] -= low
        middle = J[0] * [1, 0, 1]
        return points - middle.astype(np.float32), b['f'], J - middle

    def one(self, rng):
        points, faces, J = self.body(rng)
        # The sensor somewhere, looking about at them; most people face it.
        distance = rng.uniform(1.2, 4.3)
        side = rng.uniform(-.45, .45) * distance
        height = rng.uniform(.4, 2.2)
        # (the motions face any way already)
        A = turn([0, 1, 0], rng.uniform(0, 2 * np.pi))
        # sensor's space: x to its left, y up, z away
        pitch = np.arctan2(height - rng.uniform(.6, 1.2), distance) + rng.normal(0, .06)
        C = turn([0, 0, 1], rng.normal(0, .02)) @ turn([1, 0, 0], -pitch)
        # The body's y is up, right-handed; the sensor's x (left), y, z (away) is right-handed too.
        put = lambda q: (q @ A.T + [side, -height, distance]) @ C.T
        points, J = put(points).astype(np.float32), put(J)
        floor = C @ np.array([0, 1., 0])
        inv = np.zeros((H, W), np.float32)
        flip = np.array([-1, -1, 1], np.float32)
        draw(points * flip, faces, inv, W, H, F)
        person = inv > 0
        return inv, person, J, floor, height
