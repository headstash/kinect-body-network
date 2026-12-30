#!/usr/bin/env python3
"""The readme's pictures, made from the real things: the people maker, the network, the clips and the log.

  make.py people|bodies|damage|steps|votes|inside|joints|charts
  make.py learning <folder with last.pt>...    one column each, in this order
  make.py clips <clip>...                      with the .answers of train/answers.py beside each

They are written beside this file. On the processor; people, bodies,
damage, steps, votes, inside, joints and learning take what train.py takes (the
bodies, data/motions.npz), and all but the first three work/last.pt.
"""
import math, os, re, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault('KINECT_BODIES', ROOT + '/data/bodies')
sys.path.insert(0, ROOT + '/train')

BACK, INK, SOFT, LINE = '#191919', '#efefef', '#9c9c9c', '#333333'
BLUE, ORANGE = '#338ced', '#e76624'
BONES = [(0, 1), (1, 20), (20, 2), (2, 3), (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22), (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (10, 24),
         (0, 12), (12, 13), (13, 14), (14, 15), (0, 16), (16, 17), (17, 18), (18, 19)]
LEFT, RIGHT = {4, 5, 6, 7, 21, 22, 12, 13, 14, 15}, {8, 9, 10, 11, 23, 24, 16, 17, 18, 19}


def font(size, bold=False):
    for path in (f"/usr/share/fonts/truetype/noto/NotoSans-{'Bold' if bold else 'Regular'}.ttf", f"/System/Library/Fonts/Supplemental/Arial{' Bold' if bold else ''}.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def smooth(a, on, times):
    """Each pixel the mean of those of the body around it."""
    for _ in range(times):
        n = sum(np.roll(on, (i, j), (0, 1)).astype(np.float32) for i in (-1, 0, 1) for j in (-1, 0, 1))
        a = sum(np.roll(np.where(on, a, 0), (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)) / np.maximum(n, 1)
    return a


def lit(mm, f, near=None, far=None, soft=0):
    """A depth picture (mm) as something to look at: near is light, far is dark, and its slopes are shaded."""
    z = mm.astype(np.float32) / 1000
    on = z > 0
    if not on.any():
        return Image.new('RGB', mm.shape[::-1], BACK)
    a, b = (near, far) if near else np.percentile(z[on], [1, 99])
    s = smooth(z, on, soft)
    gx, gy = np.zeros_like(z), np.zeros_like(z)  # no slope across an edge
    gx[:, 1:-1] = np.where(on[:, 1:-1] & on[:, 2:] & on[:, :-2], (s[:, 2:] - s[:, :-2]) / 2, 0)
    gy[1:-1] = np.where(on[1:-1] & on[2:] & on[:-2], (s[2:] - s[:-2]) / 2, 0)
    k = f / np.maximum(z, .3)
    gx, gy = np.clip(gx * k, -4, 4), np.clip(gy * k, -4, 4)
    shade = np.clip((.45 * gx + .6 * gy + .8) / np.sqrt(gx * gx + gy * gy + 1), .12, 1)
    t = np.clip((z - a) / max(b - a, .15), 0, 1)[..., None]
    col = np.array([190, 215, 240.]) * (1 - t) + np.array([85, 95, 165.]) * t
    out = np.where(on[..., None], col * shade[..., None], [25, 25, 25])
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def bones(im, p, wide=3, halo=None, plain=None):
    """A skeleton on a picture; p: 25 x (across, down) in its pixels. The person's left is orange, right blue."""
    k = 3
    big = Image.new('RGBA', (im.width * k, im.height * k))
    d = ImageDraw.Draw(big)
    p = np.asarray(p) * k
    of = lambda j: plain or (ORANGE if j in LEFT else BLUE if j in RIGHT else '#ffffff')
    if halo is not None:
        for j in range(25):
            r = halo[j] * k
            d.ellipse([p[j, 0] - r, p[j, 1] - r, p[j, 0] + r, p[j, 1] + r], fill=(255, 255, 255, 40))
    for a, b in BONES:
        d.line([*p[a], *p[b]], fill='#101010', width=int((wide + 2) * k))
    for a, b in BONES:
        d.line([*p[a], *p[b]], fill=of(b), width=int(wide * k))
    for j in range(25):
        r = wide * k * .95
        d.ellipse([p[j, 0] - r, p[j, 1] - r, p[j, 0] + r, p[j, 1] + r], fill=of(j), outline='#101010', width=k)
    im = im.convert('RGBA')
    im.alpha_composite(big.resize(im.size, Image.LANCZOS))
    return im.convert('RGB')


def flat(J, f, w, h):
    return np.stack([w / 2 - J[..., 0] / J[..., 2] * f, h / 2 - J[..., 1] / J[..., 2] * f], -1)


def cut(im, p, side, out):
    """The square `side` pixels across around these points, `out` pixels big; and the points in it."""
    c = (p.min(0) + p.max(0)) / 2
    x, y = c - side / 2
    return im.transform((out, out), Image.AFFINE, (side / out, 0, x, 0, side / out, y), Image.BICUBIC, fillcolor=BACK), (p - [x, y]) * out / side


def maker(held, sharp=1):
    import people, train
    people.W, people.H, people.F = 512 * sharp, 424 * sharp, 365.5 * sharp
    who = np.unique(np.load(ROOT + '/data/motions.npz')['whose'])
    return people.People(train.BODIES, ROOT + '/data/motions.npz', [w for w in who if (w in train.HELD_OUT) == held])


def zoom(p, room=1.3):
    return float((p.max(0) - p.min(0)).max()) * room


def whole(J, inv):
    """All of them in the picture."""
    p = flat(J, 365.5 * inv.shape[1] / 512, inv.shape[1], inv.shape[0])
    return (p > 8).all() and (p < np.array(inv.shape[::-1]) - 8).all()


def millimetres(inv):
    return np.where(inv > 0, 1000 / np.maximum(inv, 1e-6), 0)


def save(im, name):
    im.save(f'{HERE}/{name}', quality=88, method=6)
    print(name, im.size, os.path.getsize(f'{HERE}/{name}') >> 10, 'KB')


def people_sheet(across=7, down=3, cell=200):
    P, rng, s = maker(False, 3), np.random.default_rng(12), 3
    sheet = Image.new('RGB', (across * cell, down * cell), BACK)
    n = 0
    while n < across * down:
        inv, _, J, _, _ = P.one(rng)
        if not whole(J, inv):
            continue
        p = flat(J, 365.5 * s, 512 * s, 424 * s)
        ends = np.argwhere(inv > 0)[:, ::-1].astype(float)
        im, _ = cut(lit(millimetres(inv), 365.5 * s, soft=2), ends, zoom(ends, 1.1), cell)
        q = (p - (ends.min(0) + ends.max(0)) / 2 + zoom(ends, 1.1) / 2) * cell / zoom(ends, 1.1)
        sheet.paste(bones(im, q, 1.6) if n % 2 else im, (n % across * cell, n // across * cell))
        n += 1
    save(sheet, 'people.webp')


def ask(work, pictures):
    import torch
    from score_clips import load
    with torch.no_grad():
        at, sure, _ = load(work)(torch.from_numpy(np.stack(pictures)))
    return at.numpy(), sure.exp().numpy()


def spoiled(P, rng):
    """One made person, and the cut-out as the network gets it."""
    import train
    from crop import crop, to_crop
    while True:
        inv, person, J, floor, height = P.one(rng)
        if not whole(J, inv):
            continue
        mm, mask = train.damage(inv, person, J, floor, height, rng)
        got = crop(mm, mask, 365.5)
        if got:
            return inv, J, mm, got[0], got[1], to_crop(J, got[1], 365.5)


def given(x):
    """The network's picture, to look at."""
    return lit(np.where(x[1] > 0, x[0] * 800 + 2400, 0), 192 / 2.6 * 2.4, 1.9, 2.9, soft=2)


def in_cut(q, out):
    return (np.asarray(q)[..., :2] + 1) / 2 * out


def titled(cells, names, cell, gap=14, top=46, size=19):
    out = Image.new('RGB', (len(cells[0]) * (cell + gap) + gap, top + len(cells) * (cell + gap)), BACK)
    d = ImageDraw.Draw(out)
    for c, n in enumerate(names):
        d.text((gap + c * (cell + gap), 12), n, INK, font(size))
    for r, row in enumerate(cells):
        for c, im in enumerate(row):
            out.paste(im, (gap + c * (cell + gap), top + r * (cell + gap)))
    return out


def steps(work, seed=12, name='steps.webp', cell=300):
    """From a body to an answer."""
    inv, J, mm, x, c, y = spoiled(maker(True), np.random.default_rng(seed))
    at, sure = ask(work, [x])
    print('off by', apart(at[0], y), 'mm')
    p, f = flat(J, 365.5, 512, 424), 365.5
    side = zoom(p)
    one, q = cut(lit(millimetres(inv), f, soft=1), p, side, cell)
    raw, _ = cut(lit(mm, f, soft=2), p, side, cell)
    y2 = in_cut(y, 192)
    side = side * 192 / c[2]
    three, _ = cut(given(x), y2, side, cell)
    said = (in_cut(at[0], 192) - (y2.min(0) + y2.max(0)) / 2 + side / 2) * cell / side
    row = [one, bones(one, q, 3), raw, three, bones(three, said, 3, halo=sure[0] / 2.6 * 192 * cell / side)]
    save(titled([row], ['1. A synthetic person', '2. Their true joints', '3. Through the sensor', '4. Cut out, 192 × 192', '5. The answer'], cell), name)


def apart(q, y):
    return int(round(float(np.linalg.norm((q - y) * [1.3, 1.3, 1], axis=-1).mean() * 1000)))


def bodies(pose=1200, across=7, cell=200):
    """One pose, many bodies: only the shape, the clothes and the hair change much."""
    import people
    P, s = maker(False), 3
    P.turns = P.turns[pose:pose + 1]
    row = []
    for seed in range(40, 40 + across):
        points, faces, J = P.body(np.random.default_rng(seed))
        d = J[4] - J[8]
        a = np.arctan2(d[2], d[0])  # their shoulders along the picture
        A = people.turn([0, 1, 0], a + np.pi + .35)
        put = lambda q: (q @ A.T + [0, -1, 2.6]).astype(np.float32)
        points, J = put(points), put(J)
        inv = np.zeros((424 * s, 512 * s), np.float32)
        people.draw(points * np.array([-1, -1, 1], np.float32), faces, inv, 512 * s, 424 * s, 365.5 * s)
        im = lit(millimetres(inv), 365.5 * s, soft=2)
        mid = np.array([256 * s, 212 * s + 365.5 * s * .1 / 2.6])
        half = 1.16 * 365.5 * s / 2.6
        row.append(cut(im, np.array([mid - half, mid + half]), 2 * half, cell)[0])
    sheet = Image.new('RGB', (across * cell, cell), BACK)
    for n, im in enumerate(row):
        sheet.paste(im, (n * cell, 0))
    save(sheet, 'bodies.webp')


def damage(seed=9, across=6, down=2, cell=220):
    """One person, and the worst their cut-out was spoiled in 60 goes."""
    import train
    from crop import crop
    rng = np.random.default_rng(seed)
    P = maker(True)
    inv, person, J, floor, height = P.one(rng)
    while not whole(J, inv) or J[0, 2] > 2.6 or abs(J[4, 0] - J[8, 0]) < .28:
        inv, person, J, floor, height = P.one(rng)
    p = flat(J, 365.5, 512, 424)
    ims = [cut(lit(millimetres(inv), 365.5, soft=1), p, zoom(p), cell)[0]]
    goes = [train.damage(inv, person, J, floor, height, rng)[0] for _ in range(60)]
    changed = [((mm > 0) != person).sum() for mm in goes]
    for n in sorted(np.argsort(changed)[::-1][:across * down - 1]):
        mm = goes[n]
        ims.append(cut(lit(mm, 365.5, soft=2), p, zoom(p), cell)[0])
    sheet = Image.new('RGB', (across * cell, down * cell), BACK)
    for n, im in enumerate(ims):
        sheet.paste(im, (n % across * cell, n // across * cell))
    save(sheet, 'damage.webp')


def looked_into(work, x):
    """What goes on inside: each level's maps, and how much each place of the grid is listened to for each joint."""
    import torch
    from score_clips import load
    net, kept = load(work), {}
    for n in ('stem', 'a', 'b', 'c', 'd', 'out'):
        getattr(net, n).register_forward_hook(lambda m, i, o, n=n: kept.__setitem__(n, o[0]))
    with torch.no_grad():
        at = net(torch.from_numpy(x[None]))[0][0].numpy()
    return kept, kept['out'].reshape(25, 4, 576)[:, 0].softmax(-1).reshape(25, 24, 24).numpy(), at


def votes(work, seed=13, cell=240):
    """Who is listened to about five joints."""
    _, _, _, x, _, y = spoiled(maker(True), np.random.default_rng(seed))
    _, w, at = looked_into(work, x)
    row = []
    y2 = in_cut(y, 192)
    side = zoom(y2)
    base = np.asarray(cut(given(x), y2, side, cell)[0]).astype(np.float32) * .55 + 6
    for j in (3, 6, 10, 13, 18):
        big = Image.fromarray(w[j] / w[j].max()).resize((192, 192), Image.BICUBIC)
        h = np.asarray(cut(Image.fromarray((np.asarray(big).clip(0, 1) * 255).astype(np.uint8)).convert('RGB'), y2, side, cell)[0])[..., :1] / 255
        im = Image.fromarray((base * (1 - h * .85) + np.array([255, 120, 40.]) * h * .85).clip(0, 255).astype(np.uint8))
        q = (in_cut(at[j], 192) - (y2.min(0) + y2.max(0)) / 2 + side / 2) * cell / side
        d = ImageDraw.Draw(im)
        d.ellipse([q[0] - 5, q[1] - 5, q[0] + 5, q[1] + 5], fill='#ffffff', outline='#101010', width=2)
        row.append(im)
    save(titled([row], ['Head', 'Left wrist', 'Right wrist', 'Left knee', 'Right ankle'], cell), 'votes.webp')


def inside(work, seed=13, cell=112):
    """The strongest maps at each level."""
    _, _, _, x, _, _ = spoiled(maker(True), np.random.default_rng(seed))
    kept, _, _ = looked_into(work, x)
    rows, names, gap, left = [], [], 6, 150
    for n in ('stem', 'a', 'b', 'c', 'd'):
        m = kept[n].numpy()
        order = np.argsort(-m.reshape(len(m), -1).std(1))[:9]
        k = m[order]
        k = (k - k.min((1, 2), keepdims=True)) / np.maximum(np.ptp(k, (1, 2), keepdims=True), 1e-6)
        t = k[..., None]
        col = np.array([25, 25, 25.]) * (1 - t) + np.array([51, 140, 237.]) * np.minimum(t * 1.6, 1) * t + np.array([150, 110, 18.]) * np.clip(t * 2 - 1, 0, 1)
        rows.append([Image.fromarray(c.clip(0, 255).astype(np.uint8)).resize((cell, cell), Image.NEAREST) for c in col])
        names.append((f'{m.shape[1]} × {m.shape[2]}', f'{len(m)} maps'))
    im = Image.new('RGB', (left + 9 * (cell + gap), 5 * (cell + gap)), BACK)
    d = ImageDraw.Draw(im)
    for r, (row, (a, b)) in enumerate(zip(rows, names)):
        d.text((16, r * (cell + gap) + cell / 2 - 14), a, INK, font(18), anchor='lm')
        d.text((16, r * (cell + gap) + cell / 2 + 12), b, SOFT, font(15), anchor='lm')
        for c, q in enumerate(row):
            im.paste(q, (left + c * (cell + gap), r * (cell + gap)))
    save(im, 'inside.webp')


def joints(work, many=512):
    """How far off each joint is, on a body: the circles are as big as the error."""
    P, rng = maker(True), np.random.default_rng(77)
    made = [spoiled(P, rng)[3::2] for _ in range(many)]
    at = np.concatenate([ask(work, [x for x, _ in made[i:i + 32]])[0] for i in range(0, many, 32)])
    e = np.linalg.norm((at - np.stack([y for _, y in made])) * [1.3, 1.3, 1], axis=-1).mean(0) * 1000
    print('mean', round(float(e.mean())), 'mm', dict(enumerate(np.round(e).astype(int).tolist())))
    # someone standing with their arms a little out, metres; seen from the front, their left at the right
    half = {0: (0, .95), 1: (0, 1.22), 20: (0, 1.45), 2: (0, 1.53), 3: (0, 1.72), 4: (.18, 1.42), 5: (.36, 1.2), 6: (.52, 1.0), 7: (.58, .92), 21: (.65, .83), 22: (.52, .84),
            12: (.09, .93), 13: (.13, .5), 14: (.16, .1), 15: (.2, .03)}
    twin = {4: 8, 5: 9, 6: 10, 7: 11, 21: 23, 22: 24, 12: 16, 13: 17, 14: 18, 15: 19}
    half |= {b: (-half[a][0], half[a][1]) for a, b in twin.items()}
    k, W, H, scale = 2, 1000, 620, 300
    im = Image.new('RGB', (W * k, H * k), BACK)
    d = ImageDraw.Draw(im)
    p = {j: ((330 + x * scale) * k, (H - 30 - y * scale) * k) for j, (x, y) in half.items()}
    for a, b in BONES:
        d.line([*p[a], *p[b]], fill='#666666', width=3 * k)
    for j, (x, y) in p.items():
        r = e[j] / 1000 * scale * k
        o = Image.new('RGBA', im.size)
        ImageDraw.Draw(o).ellipse([x - r, y - r, x + r, y + r], fill=(51, 140, 237, 105), outline=(51, 140, 237, 255), width=k)
        im.paste(o, (0, 0), o)
    d = ImageDraw.Draw(im)
    d.text((16 * k, 14 * k), 'How far off each joint is', INK, font(19 * k, True))
    d.text((16 * k, 42 * k), f'To scale with the body; {many} synthetic people it never saw', SOFT, font(14 * k))
    names = (('Head', (3,)), ('Shoulders', (4, 8)), ('Elbows', (5, 9)), ('Wrists', (6, 10)), ('Hand tips', (21, 23)), ('Hips', (12, 16)), ('Knees', (13, 17)), ('Ankles', (14, 18)), ('Feet', (15, 19)))
    most = max(e[list(j)].mean() for _, j in names)
    for n, (name, j) in enumerate(names):
        y, v = 120 + n * 48, e[list(j)].mean()
        d.text((690 * k, y * k), name, INK, font(14 * k), anchor='rm')
        d.rounded_rectangle([704 * k, (y - 9) * k, (704 + v / most * 220) * k, (y + 9) * k], 4 * k, fill=BLUE, corners=(False, True, True, False))
        d.text(((711 + v / most * 220) * k, y * k), f'{v:.0f} mm' if not n else f'{v:.0f}', INK, font(13 * k), anchor='lm')
    d.line([704 * k, 100 * k, 704 * k, (120 + 8 * 48 + 20) * k], fill='#555555', width=k)
    save(im, 'joints.webp')


def learning(works, seeds=(21, 4, 33), cell=200):
    P = maker(True)
    made = [spoiled(P, np.random.default_rng(s)) for s in seeds]
    import torch
    X, sides, mids = [m[3] for m in made], [], []
    for m in made:
        y2 = in_cut(m[5], 192)
        sides.append(zoom(y2)), mids.append((y2.min(0) + y2.max(0)) / 2)
    looks = [cut(given(x), in_cut(m[5], 192), s, cell)[0] for x, m, s in zip(X, made, sides)]
    show = lambda q, n: bones(looks[n], (in_cut(q, 192) - mids[n] + sides[n] / 2) * cell / sides[n], 2)
    cols, names = [], []
    for w in works:
        at, _ = ask(w, X)
        n = torch.load(w + '/last.pt', map_location='cpu')['step']
        cols.append([show(q, i) for i, q in enumerate(at)]), names.append(f'Step {n:,}')
        print(n, [apart(q, m[5]) for q, m in zip(at, made)], 'mm')
    cols.append([show(m[5], i) for i, m in enumerate(made)]), names.append('The truth')
    save(titled([[c[r] for c in cols] for r in range(len(made))], names, cell), 'learning.webp')


def clips(paths, cell=300, seconds=5, start=60):
    from score_clips import person
    rows = []
    for path in paths:
        f, frames = person(path)
        said = np.fromfile(path[:-5] + '.answers', 'f4').reshape(-1, 1 + 25 * 4 + 25 * 3)[:, 1:101].reshape(-1, 25, 4)
        ims = []
        for n, (_, mm, _, J) in enumerate(frames):
            if n < start or n >= start + seconds * 30 or n % 2:
                continue
            # what of the room is near them, darker
            z = J[0, 2]
            im = lit(np.where((mm > (z - 1.2) * 1000) & (mm < (z + 1.0) * 1000), mm, 0), f, z - .7, z + 1, soft=3)
            p = flat(said[n][:, :3], f, 512, 424)
            side, mid = 2.3 * f / z, flat(J[0], f, 512, 424) - [0, .05 * f / z]
            box = np.array([mid - side / 2, mid + side / 2])
            im, _ = cut(im, box, side, cell)
            ims.append(bones(im, (p - box[0]) * cell / side, 2.4))
        rows.append(ims)
    work = HERE + '/frames.rgb'
    with open(work, 'wb') as o:
        for one in zip(*rows):
            w = Image.new('RGB', (len(one) * cell, cell), BACK)
            for i, im in enumerate(one):
                w.paste(im, (i * cell, 0))
            o.write(w.tobytes())
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{len(rows) * cell}x{cell}', '-r', '15', '-i', work, '-vf',
                    'split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle', HERE + '/clips.gif'], check=True)
    os.remove(work)
    print('clips.gif', os.path.getsize(HERE + '/clips.gif') >> 10, 'KB')


def charts():
    k = 2  # drawn twice as big, for sharp screens
    # How the error fell
    at = [(int(a), int(b)) for a, b in re.findall(r'^step (\d+) .*?motions (\d+) mm', open(ROOT + '/results/training.txt').read(), re.M)]
    W, H, l, r, t, b = 1000, 400, 60, 80, 78, 46
    im = Image.new('RGB', (W * k, H * k), BACK)
    d = ImageDraw.Draw(im)
    X, Y = lambda s: (l + s / 20000 * (W - l - r)) * k, lambda v: (H - b - v / 120 * (H - t - b)) * k
    d.text((l * k, 14 * k), 'How far off the joints are, on motions it never trained on', INK, font(19 * k, True))
    d.text((l * k, 42 * k), 'Mean error in millimetres, by training step', SOFT, font(14 * k))
    for v in range(0, 121, 40):
        d.line([X(0), Y(v), X(20000), Y(v)], fill=LINE, width=k)
        d.text((X(0) - 10 * k, Y(v)), str(v), SOFT, font(13 * k), anchor='rm')
    for s in range(0, 20001, 5000):
        d.text((X(s), Y(0) + 10 * k), f'{s:,}', SOFT, font(13 * k), anchor='mt')
    d.line([(X(s), Y(v)) for s, v in at], fill=BLUE, width=2 * k, joint='curve')
    for s, v, words, where, dy in ((500, 108, '108 mm', 'lm', 0), (4000, 75, 'Harder people from step 3,500', 'lm', -13), (19000, 46, '46 mm', 'lm', 0)):
        d.ellipse([X(s) - 7 * k, Y(v) - 7 * k, X(s) + 7 * k, Y(v) + 7 * k], fill=BACK)
        d.ellipse([X(s) - 5 * k, Y(v) - 5 * k, X(s) + 5 * k, Y(v) + 5 * k], fill=BLUE)
        d.text((X(s) + (12 * k if not dy else 0), Y(v) + dy * k), words, INK, font(14 * k), anchor=where)
    save(im, 'error.webp')
    # The tracker before and with it: the readme's own table
    rows = re.findall(r'^\| ([\w-]+)[^|]*\| (\d+) / ([\d.]+) \| (\d+) / ([\d.]+) \|$', open(ROOT + '/README.md').read(), re.M)
    assert len(rows) == 7, rows
    row, top, name, wide = 50, 108, 90, 380
    H = top + row * len(rows) + 8
    im = Image.new('RGB', (W * k, H * k), BACK)
    d = ImageDraw.Draw(im)
    d.text((16 * k, 14 * k), 'The whole tracker on the test clips, in millimetres', INK, font(19 * k, True))
    x = 16
    for c, words in ((ORANGE, 'Before the network'), (BLUE, 'With it')):
        d.rounded_rectangle([x * k, 49 * k, (x + 12) * k, 61 * k], 3 * k, fill=c)
        d.text(((x + 19) * k, 55 * k), words, INK, font(14 * k), anchor='lm')
        x += 175
    for side, (title, i) in enumerate((('How far off', 1), ('How much it shakes', 2))):
        x0, most = name + side * (wide + 70), max(float(q[i]) for q in rows)
        d.text((x0 * k, 78 * k), title, SOFT, font(14 * k))
        for n, q in enumerate(rows):
            y = top + n * row
            if not side:
                d.text(((x0 - 12) * k, (y + 17) * k), q[0], INK, font(14 * k), anchor='rm')
            for m, (v, c) in enumerate(((q[i], ORANGE), (q[i + 2], BLUE))):
                e, y0 = x0 + max(float(v) / most * (wide - 40), 2), y + m * 18
                d.rounded_rectangle([x0 * k, y0 * k, e * k, (y0 + 16) * k], min(4, (e - x0) / 2) * k, fill=c, corners=(False, True, True, False))
                d.text(((e + 6) * k, (y0 + 8) * k), v, INK, font(12 * k), anchor='lm')
        d.line([x0 * k, (top - 4) * k, x0 * k, (H - 14) * k], fill='#555555', width=k)
    save(im, 'before-after.webp')


if __name__ == '__main__':
    what, rest = sys.argv[1], sys.argv[2:]
    one = {'people': people_sheet, 'bodies': bodies, 'damage': damage, 'charts': charts, 'learning': lambda: learning(rest), 'clips': lambda: clips(rest)}
    one |= {f.__name__: lambda f=f: f(ROOT + '/work', *(int(r) if r.isdigit() else r for r in rest)) for f in (steps, votes, inside, joints)}
    one[what]()
