"""strokes : the last pass, the same for every portrait. FLUX leaves one head almost a photo, paints the next one smooth and the third one with slashes. Here the
finished picture is painted over once more with real strokes: the same brushes for every pet, laid along the fur, wide ones first and thin ones only where the
picture needs them (after Hertzmann 1998). Eyes, nose, mouth and whiskers keep FLUX's own lines, the background stays flat.
"""

import math
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

#        width, length, spacing, laid only where the canvas is off by more than this (0..1); for a picture 1344 wide
BRUSHES = ((34, 150, 24.0, -1.0), (20, 104, 16.0, 0.022), (11, 62, 9.4, 0.032), (6, 34, 5.6, 0.048))
VARY = 0.016  # one stroke is a little lighter or darker than the next
BRISTLE = 0.012  # and so are the bristles in it


def blur(x, s):
    r = max(1, math.ceil(3 * s))
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2) / (2 * s * s))
    k, c = k / k.sum(), x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def fur(x, s):
    """Angle along the fur, from the smoothed structure tensor. x: 1, 3, H, W in 0..1; s: 5 for a picture 1344 wide"""
    k = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype) / 8
    c = x.shape[1]
    p = F.pad(blur(x, 0.3 * s), (1, 1, 1, 1), mode="replicate")
    gx, gy = (F.conv2d(p, q.reshape(1, 1, 3, 3).expand(c, 1, 3, 3), groups=c) for q in (k, k.T))
    t = blur(torch.cat([(gx * gx - gy * gy).sum(1, True), 2 * (gx * gy).sum(1, True), (gx * gx + gy * gy).sum(1, True)], 1), s)
    t = t[:, :2] * t[:, 2:] / (t[:, 2:] + 1e-5)  # without what is only noise: calm places take the direction of their surroundings
    far = F.avg_pool2d(t, 8, ceil_mode=True, count_include_pad=False)
    far = 0.25 * blur(far, 0.5 * s) + 0.20 * blur(far, 1.5 * s) + 0.10 * blur(far, 4.5 * s)
    t = t + F.interpolate(far, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return 0.5 * torch.atan2(t[:, 1:2], t[:, :1]) + math.pi / 2


def faces(heads, x):
    """1 at the eyes and from the nose to the chin of every head that the pet detector found, fading out around them"""
    h, w = x.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype), torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij")
    m = torch.zeros_like(xx)
    for d in heads:
        (x1, y1, x2, y2), k = d["box"], d["kps"]
        for a, b, r in (("eye_a", "eye_a", 0.13), ("eye_b", "eye_b", 0.13), ("nose", "chin", 0.17)):
            (ax, ay), (bx, by) = k[a][:2], k[b][:2]
            t = (((xx - ax) * (bx - ax) + (yy - ay) * (by - ay)) / max(1.0, (bx - ax) ** 2 + (by - ay) ** 2)).clamp(0, 1)
            far = torch.hypot(xx - ax - t * (bx - ax), yy - ay - t * (by - ay)) / (r * math.sqrt((x2 - x1) * (y2 - y1)))
            m = torch.maximum(m, ((1.6 - far) / 0.6).clamp(0, 1))
    return m[None, None]


def lines(x, s, face, lo=0.030, hi=0.085):
    """1 where thin strong lines are. In dark fur a weaker line counts as much, at eyes, nose and mouth much weaker ones do."""
    f = (blur(x, 0.8 * s) - blur(x, 5 * s)).abs().amax(1, True) / (0.4 + 0.96 * blur(x.mean(1, True), 8 * s)).clamp(0.3, 1)
    e = 1 - 0.6 * face
    return ((blur(f, 2 * s) - lo * e) / ((hi - lo) * e)).clamp(0, 1)


def whiskers(x, heads, ways=16):
    """1 on whiskers. A single thin line at least 40 pixels long that is much stronger than everything around it counts everywhere. Beside a muzzle, where
    whiskers grow, faint lines that point away from it count too, and each one is followed to its tip. Works on a picture 672 wide."""
    h, w = x.shape[-2:]
    s = 672 / w
    y = blur(F.interpolate(x.mean(1, True), size=(round(h * s), 672), mode="area"), 0.6)
    d = torch.arange(-16, 17, device=x.device, dtype=x.dtype)
    dy, dx = torch.meshgrid(d, d, indexing="ij")
    t = torch.arange(ways, device=x.device, dtype=x.dtype).view(-1, 1, 1) * math.pi / ways
    along, across = dx * torch.cos(t) + dy * torch.sin(t), dy * torch.cos(t) - dx * torch.sin(t)
    line = torch.exp(-(across**2) / (2 * 0.9**2)) / 0.9 - torch.exp(-(across**2) / (2 * 2.4**2)) / 2.4
    step = across * torch.exp(-(across**2) / (2 * 2.0**2))
    k = torch.cat([line, step]) * torch.exp(-((along / 13) ** 4)).repeat(2, 1, 1)
    k = k - k.mean((1, 2), True)
    k = 2 * k / k.abs().sum((1, 2), True)
    line, step = F.conv2d(F.pad(y, (16, 16, 16, 16), mode="replicate"), k[:, None])[0].abs().split(ways)
    a = line.amax(0)[None, None]
    sure = (a - 1.9 * blur(a, 9.0) - 0.010) / 0.012
    best, root = sure, torch.full_like(a, 9.0)
    yy, xx = torch.meshgrid(*(torch.arange(n, device=x.device, dtype=x.dtype) for n in y.shape[-2:]), indexing="ij")
    for q in heads:
        (x1, y1, x2, y2), p = q["box"], q["kps"]
        mx, my = (s * (0.6 * p["nose"][j] + 0.4 * p["chin"][j]) for j in (0, 1))
        far = torch.hypot(xx - mx, yy - my) / (s * math.sqrt((x2 - x1) * (y2 - y1)))
        down = torch.atan2(yy - my, (xx - mx).abs()) * 180 / math.pi
        off = ((t - torch.atan2(yy - my, xx - mx) + math.pi / 2) % math.pi - math.pi / 2).abs()
        zone = ((1 - far) / 0.15).clamp(0, 1) * ((far - 0.14) / 0.06).clamp(0, 1) * ((down + 38) / 10).clamp(0, 1) * ((66 - down) / 10).clamp(0, 1)
        b = ((line - 0.35 * step).clamp(min=0) * ((0.75 - off) / 0.25).clamp(0, 1)).amax(0)[None, None]  # a step from light to dark is no whisker
        best = torch.maximum(best, (b - 2.0 * blur(b, 10.0) - 0.001) / 0.002 * zone + 9 * (zone - 1))
        root = torch.minimum(root, far)
    best, sure, root = (v[0, 0].cpu().numpy() for v in (best, sure, root))
    part, n = ndi.label(best > 0, np.ones((3, 3)))
    if not n:
        return torch.zeros_like(x[:, :1])
    long = np.array([0.0] + [math.hypot(i.stop - i.start, j.stop - j.start) for i, j in ndi.find_objects(part)])
    top, clear, start = (f(v, part, np.arange(n + 1)) for f, v in ((ndi.maximum, best), (ndi.maximum, sure), (ndi.minimum, root)))
    keep = (clear >= 1) | (top >= 1) & (long > 14 + 40 * np.clip(start - 0.35, 0, None))  # far from the muzzle only long ones: the rest is fur
    keep[0] = False
    m = torch.from_numpy((keep[part] * np.clip(2 * best + 0.5, 0, 1)).astype(np.float32)).to(x)[None, None]
    return F.interpolate(blur(F.max_pool2d(m, 3, 1, 1), 0.7).clamp(0, 1), size=(h, w), mode="bilinear", align_corners=False)


def pet(x, bg, s, tol):
    """1 on the pets, 0 on the flat background and on whiskers in front of it"""
    solid = blur(((x - bg).abs().amax(1, True) > tol).to(x.dtype), 2.5 * s)[0, 0].cpu().numpy() > 0.5
    gaps, n = ndi.label(~solid)
    if n:
        size = np.bincount(gaps.ravel())
        size[0] = 0
        solid |= ((size > 0) & (size < 0.002 * solid.size))[gaps]  # fur in the colour of the background
    return blur(torch.from_numpy(solid.astype(np.float32)).to(x)[None, None], 1.0 * s)


def marks(n, h, w, seed, like):
    """n brush marks, h across and w along: how much paint (0..1), and how much lighter or darker (mean 0)"""
    g = torch.Generator().manual_seed(seed)
    k = torch.exp(-(torch.arange(-60, 61.0) ** 2) / (2 * 26.0**2))
    streak = F.conv2d(blur(torch.randn(n, 1, h + 8, w + 160, generator=g), 0.9), (k / k.sum()).view(1, 1, 1, -1))[:, :, 4:-4, 20 : 20 + w]
    streak = (streak - streak.mean((2, 3), True)) / streak.std((2, 3), keepdim=True)
    u, v = ((torch.arange(w) + 0.5) / w).view(1, 1, 1, -1), ((torch.arange(h) + 0.5) / h).view(1, 1, -1, 1)

    def ramp(t, d):
        return (t / d).clamp(0, 1)

    def rough(s):
        e = blur(torch.randn(n, 1, h, 1, generator=g).expand(n, 1, h, 3), s)[..., :1]
        return e / (e.std((2,), keepdim=True) + 1e-6)

    # every bristle starts and ends a little earlier or later, the mark runs out to a tip, and at its end the paint gets thin
    a = ramp(u - 0.06 - 0.025 * rough(1.2), 0.05) * ramp(0.92 + 0.04 * rough(0.9) - u, 0.06)
    a = a * ramp(0.49 * (1 - 0.62 * ((u - 0.35) / 0.65).clamp(0, 1) ** 2) - (v - 0.5).abs(), 0.10)
    a = a * (1 - ramp(u - 0.62, 0.30) * ramp(0.15 - streak, 0.5) * 0.85)
    return a.reshape(n, h, w).to(like), streak.reshape(n, h, w).to(like)


def lay(canvas, x, angle, brush, area, g, bank):
    """One brush over the whole picture. canvas, x: 1, 3, H, W; angle, area: 1, 1, H, W"""
    width, length, gap, limit = brush
    paint, streak = bank
    kinds, bh, bw = paint.shape
    h, w = canvas.shape[-2:]
    dev, dt = canvas.device, canvas.dtype
    want = blur(x, 0.30 * width)
    ny, nx = math.ceil(h / gap), math.ceil(w / gap)

    def draw(f):
        return f(ny, nx, generator=g).to(dev, dt)

    cy = ((torch.arange(ny, device=dev, dtype=dt).view(-1, 1) + draw(torch.rand)) * gap).clamp(0, h - 1)
    cx = ((torch.arange(nx, device=dev, dtype=dt).view(1, -1) + draw(torch.rand)) * gap).clamp(0, w - 1)
    iy, ix = cy.long(), cx.long()
    ang = angle[0, 0]
    a0 = ang[iy, ix]

    def turn(s):  # how far the fur has turned at this distance before or behind the middle of the stroke
        d = s * 0.33 * length
        b = ang[(cy + d * torch.sin(a0)).long().clamp(0, h - 1), (cx + d * torch.cos(a0)).long().clamp(0, w - 1)]
        return (b - a0 + math.pi / 2) % math.pi - math.pi / 2

    bend = ((turn(1) - turn(-1)) / 2).clamp(-0.7, 0.7)
    back = draw(torch.rand) < 0.5
    a = a0 + 0.10 * draw(torch.randn) + math.pi * back
    bend = torch.where(back, -bend, bend)
    value = VARY * draw(torch.randn)
    kind = (draw(torch.rand) * kinds).long().clamp(max=kinds - 1)
    size = 0.8 + 0.4 * draw(torch.rand)
    colour = want[0][:, iy, ix]
    on = area[0, 0][iy, ix] > 0.5
    if limit > 0:
        on &= blur((canvas - want).abs().mean(1, True), 0.30 * width)[0, 0][iy, ix] > limit
    # the points of a mark, close enough to leave no pixel out when it is turned and enlarged
    nu, nv = math.ceil(length / 0.58), math.ceil(width / 0.58)
    u, v = ((torch.arange(n, device=dev, dtype=dt) + 0.5) / n for n in (nu, nv))
    at = ((v * bh).long().view(-1, 1) * bw + (u * bw).long().view(1, -1)).reshape(-1)
    u, v = u.repeat(nv) - 0.5, v.repeat_interleave(nu) - 0.5
    paint, streak = paint.reshape(kinds, -1)[:, at], streak.reshape(kinds, -1)[:, at]
    some = (paint.amax(0) > 0.02).nonzero()[:, 0]
    u, v, paint, streak = u[some], v[some], paint[:, some], streak[:, some] * BRISTLE
    step = math.ceil((1.2 * math.hypot(length, width) + 3 + gap) / gap)  # strokes this many cells apart never touch: they are laid at the same time
    flat, room = F.pad(canvas.reshape(3, -1), (0, 1)), F.pad(area.reshape(-1), (0, 1))  # the last one takes what falls beside the picture
    last, n = torch.zeros(h * w + 1, device=dev, dtype=torch.long), 1
    for c in torch.randperm(step * step, generator=g).tolist():
        q = on[c // step :: step, c % step :: step].nonzero()
        if not len(q):
            continue
        q = (q[:, 0] * step + c // step, q[:, 1] * step + c % step)
        ca, sa, sz, bn, py, px, va = (t[q].view(-1, 1) for t in (torch.cos(a), torch.sin(a), size, bend, cy, cx, value))
        along = u * (length * sz)
        across = v * (width * (0.5 + 0.5 * sz)) + 1.5 * bn * length * sz * u * u
        tx, ty = (px + along * ca - across * sa).floor().long(), (py + along * sa + across * ca).floor().long()
        to = torch.where((tx >= 0) & (tx < w) & (ty >= 0) & (ty < h), ty * w + tx, h * w).view(-1)
        # where a mark meets a pixel twice its last point counts, so that the same seed always gives the same picture
        i = torch.arange(n, n + len(to), device=dev)
        i = (last.scatter_reduce_(0, to, i, "amax")[to] == i).nonzero()[:, 0]
        to, k, at, n = to[i], i // len(u), i % len(u), n + len(to)
        p, tone = paint[kind[q][k], at] * room[to], streak[kind[q][k], at] + va[k, 0]
        flat[:, to] = flat[:, to] * (1 - p) + (colour[:, q[0][k], q[1][k]] + tone).clamp(0, 1) * p
    return flat[:, :-1].reshape(1, 3, h, w)


@torch.inference_mode()
def over(picture, bg, heads=(), seed=0, device="cpu", tol=0.02):
    """picture: H, W, 3 in 0..255 on the flat colour bg; heads: what the pet detector finds on it -> the same portrait in strokes"""
    x = torch.from_numpy(np.ascontiguousarray(picture, np.float32)).to(device).permute(2, 0, 1)[None].contiguous() / 255
    s = x.shape[-1] / 1344
    area = pet(x, torch.tensor([float(v) for v in bg], device=x.device).view(1, 3, 1, 1) / 255, s, tol)
    g = torch.Generator().manual_seed(seed)
    angle = fur(x, 5 * s)
    bank = marks(12, 40, 128, 7, x)
    c = blur(x, 0.45 * BRUSHES[0][0] * s)
    for w, l, gap, limit in BRUSHES:
        c = lay(c, x, angle, (w * s, l * s, gap * s, limit), area, g, bank)
    face = faces(heads, x)
    c = x + area * (1 - 0.3 * face) * (1 - torch.maximum(lines(x, s, face), whiskers(x, heads))) * (c - x)
    if not torch.isfinite(c).all():
        raise ValueError("the strokes went wrong")  # engine.finish keeps the portrait without them
    return (255 * c[0].permute(1, 2, 0)).clamp(0, 255).cpu().numpy()
