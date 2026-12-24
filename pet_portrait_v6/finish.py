"""finish : paintings -> the final picture. The painted background is flat but never the exact pastel; C = I + (1-a)(B-S) moves it there (or onto another
pet) without a cut-out edge and keeps whiskers. Groups: every pet was painted alone in its own part of the canvas and is laid down back to front."""

import math
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def background(I, a):
    """Smooth painted background: a quadratic surface through the pixels far from the animal (robust)."""
    h, w = a.shape
    q = 4
    sm = np.asarray(Image.fromarray(I.clip(0, 255).astype(np.uint8)).resize((w // q, h // q), Image.BOX), np.float32)
    m = np.asarray(Image.fromarray(a.astype(np.float32)).resize((w // q, h // q), Image.BOX))
    far = ~ndi.binary_dilation(m > 0.04, iterations=max(2, int(0.012 * h / q)))
    hh, ww = m.shape
    if far.sum() < 0.01 * far.size:
        far = m < 0.02
    if far.sum() < 40:
        return np.broadcast_to(np.median(I[a < 0.1] if (a < 0.1).any() else I[:8].reshape(-1, 3), 0), I.shape).astype(np.float32), 3.0
    Y, X = np.mgrid[:hh, :ww]
    x, y = X[far] / ww - 0.5, Y[far] / hh - 0.5
    T = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], 1)
    V = sm[far]
    W_ = np.ones(len(V))
    for _ in range(4):
        k, *_r = np.linalg.lstsq(T * W_[:, None], V * W_[:, None], rcond=None)
        r = np.abs(T @ k - V).max(1)
        W_ = 1 / (1 + (r / max(1.0, 1.5 * np.median(r))) ** 2)
    ax, ay = np.arange(w, dtype=np.float32)[None] / w - 0.5, np.arange(h, dtype=np.float32)[:, None] / h - 0.5
    S = np.empty_like(I)
    for c in range(3):
        S[..., c] = k[0, c] + k[1, c] * ax + k[2, c] * ay + k[3, c] * ax * ax + k[4, c] * ay * ay + k[5, c] * ax * ay
    lo, hi = np.percentile(V, 1, 0) - 6, np.percentile(V, 99, 0) + 6
    S = S.clip(lo, hi)
    f = np.asarray(Image.fromarray(far).resize((w, h), Image.NEAREST))
    return S, float(np.percentile(np.abs(I - S).max(-1)[f], 95))


def layer(I, a):
    """Painting -> (L, k): the picture over any background B is L + k * B. L is premultiplied, k = 1 - alpha."""
    I = I.astype(np.float32)
    a = np.clip((a.astype(np.float32) - 0.02) / 0.96, 0, 1)
    S, noise = background(I, a)
    d = np.abs(I - S).max(-1)
    t0 = min(26.0, max(7.0, 1.6 * noise))
    w = np.clip((d - t0) / (1.4 * t0), 0, 1)
    w = w * w * (3 - 2 * w)
    body = a > 0.5
    lab, n = ndi.label(body)
    if n > 1:
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        big = sz.argmax()
        keep = sz >= 0.03 * sz[big]
        keep[0] = False
        body = keep[lab]
        a = np.where((a > 0.5) & ~body, 0, a)  # stray islands
    near = ndi.distance_transform_edt(~body) if body.any() else np.full(a.shape, 1e9)
    thin, n = ndi.label((w > 0.25) | body)  # whiskers hang on the animal, specks and signatures do not
    if n:
        ok = np.zeros(n + 1, bool)
        ok[np.unique(thin[body])] = True
        ok[0] = False
        w = w * ndi.binary_dilation(ok[thin], iterations=2)
    # the matte often takes a few pixels of painted background along the silhouette with it: they would stay as a dark outline on the pastel
    din = ndi.distance_transform_edt(a > 0.3)
    band = (din > 0) & (din < 0.014 * a.shape[0])
    inner = din > 0.016 * a.shape[0]
    if inner.any():
        j = ndi.distance_transform_edt(~inner, return_distances=False, return_indices=True)
        y, x = np.nonzero(band)
        G = np.stack([ndi.gaussian_filter(I[..., c], 2.0) for c in range(3)], -1)[j[0][y, x], j[1][y, x]] - S[y, x]
        n2 = (G * G).sum(1)
        own = np.zeros_like(band)
        own[y, x] = np.abs(G).max(1) > 36  # only where the fur behind the edge is another colour than the background
        out = a <= 0.3
        flood = ndi.binary_propagation(out, mask=out | band & own & (d < max(24.0, 3.0 * noise))) & band
        if flood.any():
            e = np.ones_like(a)
            e[y, x] = np.where(n2 > 1200, np.clip(1.15 * ((I[y, x] - S[y, x]) * G).sum(1) / np.maximum(n2, 1.0), 0, 1), 1.0)
            rim = band & ndi.binary_dilation(flood, iterations=3) & ~flood
            a = np.where(flood, 0.0, np.where(rim, np.minimum(a, e), a))
            w = np.where(flood, 0.0, w)
    w = w * np.clip(1.5 - near / (0.16 * a.shape[0]), 0, 1)
    w = np.maximum(w, np.clip((a - 0.05) / 0.25, 0, 1))
    k = 1 - a
    return I * a[..., None] + (k * w)[..., None] * (I - S), k, {"bg": [float(v) for v in np.median(S.reshape(-1, 3)[::97], 0)], "noise": noise}


def _place(x, s, ox, oy, size, chin, st):
    """Layer -> canvas: scale s, origin (ox, oy); below `chin` (layer row) the chest is lengthened by up to st."""
    w, h = size
    H, W = x.shape[:2]
    ch = x[..., None] if x.ndim == 2 else x
    yo = (np.arange(h, dtype=np.float32) + 0.5 - oy) / s - 0.5
    if st > 1.001:
        c = chin
        r = 0.25 * (H - c)
        u = np.maximum(0, yo - c)
        k = 1 / st - 1
        yo = np.where(yo <= c, yo, c + u + k * np.where(u < r, u * u / (2 * r), u - r / 2))  # slope 1 -> 1/st
    x0, x1 = max(0, math.floor(ox)), min(w, math.ceil(ox + W * s))
    out = np.zeros((h, w, ch.shape[-1]), np.float32)
    box = (max(0.0, (x0 - ox) / s), 0, min(float(W), (x1 - ox) / s), H)
    n = max(1, int(round(H * max(1.0, s))))
    q = n / H
    yq = (yo + 0.5) * q - 0.5
    ok = (yq > -0.5) & (yq < n - 0.5)
    i0 = np.clip(np.floor(yq).astype(int), 0, n - 1)
    i1 = np.clip(i0 + 1, 0, n - 1)
    t = (yq - np.floor(yq))[:, None]
    for c in range(ch.shape[-1]):
        r = np.asarray(Image.fromarray(ch[..., c].astype(np.float32)).resize((x1 - x0, n), Image.LANCZOS, box=box), np.float32)
        out[:, x0:x1, c] = (r[i0] * (1 - t) + r[i1] * t) * ok[:, None]
    return out[..., 0] if x.ndim == 2 else out


def _to_lab(rgb):
    c = np.clip(rgb / 255.0, 0, 1)
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    x = (
        c
        @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], np.float32)
        / np.array([0.9505, 1.0, 1.089], np.float32)
    )
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _to_rgb(l):
    fy = (l[..., 0] + 16) / 116
    f = np.stack([fy + l[..., 1] / 500, fy, fy - l[..., 2] / 200], -1)
    x = np.where(f > 0.206893, f**3, (f - 16 / 116) / 7.787) * np.array([0.9505, 1.0, 1.089], np.float32)
    c = (x @ np.array([[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.2040], [-0.4986, 0.0415, 1.0570]], np.float32)).clip(0, 1)
    return 255 * np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)


def _sat(l, lo, hi=118):
    """Colour strength of a Lab picture relative to its lightness (does not change with the exposure), only for hues between lo and hi degrees"""
    h = np.degrees(np.arctan2(l[..., 2], l[..., 1])) % 360
    return np.hypot(l[..., 1], l[..., 2]) * np.clip((h - lo) / 12, 0, 1) * np.clip((hi - h) / 12, 0, 1) / (np.maximum(l[..., 0], 12.0) + 16)


KNOTS = np.linspace(0, 1, 13)


def colours(rgb, m):
    """How strong do orange/brown and blue get in the fur of the photo, from its darkest to its lightest parts? rgb: picture, m: fur (bool) -> (13, 2) or None"""
    q = max(1, int(round(math.sqrt(m.sum() / 9000.0))))
    h, w = m.shape
    z = (max(1, w // q), max(1, h // q))
    dn = lambda x: np.asarray(Image.fromarray(x.astype(np.float32)).resize(z, Image.BOX), np.float32)
    k = dn(m) > 0.9
    if k.sum() < 150:
        return None
    l = _to_lab(np.stack([dn(rgb[..., c]) for c in range(3)], -1)[k])
    l = l[np.argsort(l[:, 0])]
    r = (np.arange(len(l)) + 0.5) / len(l)
    s = np.stack([_sat(l, 18.0), _sat(l, 200.0, 325.0)], -1)
    return np.array([np.percentile(s[np.abs(r - v) <= 0.13], 95, axis=0) for v in KNOTS])


def calm(I, a, head, body, face, keep):
    """Painters like orange and blue strokes, also in grey, black and white fur: what is far more colourful than anything equally light in the photo is toned down.
    head, body: colours() of the photo, face: painted head mask (any size), keep: 1 where nothing may change (eyes, nose, tongue). -> (picture, share changed)
    """
    if head is None:
        return I, 0.0
    h, w = a.shape
    z = np.asarray(Image.fromarray(ndi.gaussian_filter(face.astype(np.float32), 0.012 * face.shape[0])).resize((w, h), Image.BILINEAR), np.float32)
    body = head if body is None else np.maximum(head, body)
    l = _to_lab(I.astype(np.float32))
    W, B = _sat(l, 34.0), _sat(l, 200.0, 325.0)
    ew, eb = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    fur = (a > 0.6) & (keep < 0.3)
    for g, c, m in ((z, head, fur & (z > 0.5)), (1 - z, body, fur & (z <= 0.5))):
        if m.sum() < 500:
            m = fur
        if not m.any():
            return I, 0.0
        s = np.sort(l[..., 0][m][::7])
        r = np.searchsorted(s, l[..., 0]) / len(s)
        ew += g * np.maximum(0, W - 1.2 * np.interp(r, KNOTS, c[:, 0]) - 0.05)
        eb += g * np.maximum(0, B - 1.2 * np.interp(r, KNOTS, c[:, 1]) - 0.07)
    g = np.clip(a, 0, 1) * (1 - keep)
    ew, eb = ew * g, eb * g
    part = float((np.maximum(ew, eb) > 0.03).sum() / max(1.0, (a > 0.5).sum()))
    if part < 0.01:
        return I, 0.0
    q = 1 - 0.8 * np.maximum(ew / np.maximum(W, 1e-3), eb / np.maximum(B, 1e-3))
    l[..., 1] *= q
    l[..., 2] *= q
    return _to_rgb(l).astype(np.float32), round(part, 3)


def tone(I, a, m):
    """Limited correction of the fur towards the photo: only what goes beyond a painter's freedom. m = check.compare(). -> (picture, what was done)"""
    if not m or not m.get("shift") or not m.get("chroma"):
        return I, None
    dL = m["shift"][0]
    ex = math.copysign(min(14.0, 0.8 * max(0.0, abs(dL) - (9.0 if dL > 0 else 7.0))), dL)
    ca, cb = m["chroma"]
    k = max(0.62, (ca + 3.5) / cb) if cb > ca + 3.5 else min(1.30, (ca - 5) / cb) if ca > cb + 5 and cb > 2 else 1.0
    if abs(ex) < 0.8 and abs(k - 1) < 0.04:
        return I, None
    l = _to_lab(I.astype(np.float32))
    t = l[..., 0] / 100
    l[..., 0] -= ex * np.clip(4 * t * (1 - t), 0, 1) * np.clip(a, 0, 1)
    if k != 1.0:
        d = np.abs((np.degrees(np.arctan2(l[..., 2], l[..., 1])) - m["hue"] + 180) % 360 - 180)
        w = np.clip((55 - d) / 20, 0, 1) * np.clip(a, 0, 1)
        q = 1 + (k - 1) * w
        l[..., 1] *= q
        l[..., 2] *= q  # eyes, tongue and nose keep their colour
    return _to_rgb(l).astype(np.float32), {"L": round(-ex, 1), "chroma": round(k, 2)}


def _fit(a, p):
    """Painted head box a -> planned head box p: (scale, x and y of the layer's corner)."""
    rh, rw = (p[3] - p[1]) / (a[3] - a[1]), (p[2] - p[0]) / (a[2] - a[0])
    s = min(math.sqrt(rh * rw), 1.12 * rw, 1.12 * rh)
    return s, (p[0] + p[2]) / 2 - s * (a[0] + a[2]) / 2, p[1] - s * a[1]


def arrange(alphas, faces, heads, plan, z, size=(1344, 1680), most=0.05):
    """Order and small shifts so that no body covers another pet's face. alphas: mattes of the single paintings, faces: head masks (any size) on them,
    z: rows, 0 = back. -> (order back to front, plan, covered share of every face)"""
    import itertools

    q = 8
    w, h = size[0] // q, size[1] // q
    n = len(plan)
    plan = [list(p) for p in plan]
    rows = [[i for i in range(n) if z[i] == v] for v in sorted(set(z))]

    def put(m, i):
        H, W = alphas[i].shape
        s, ox, oy = _fit(heads[i], plan[i])
        kx, ky = m.shape[1] / W, m.shape[0] / H
        return np.asarray(
            Image.fromarray(m.astype(np.float32)).transform(
                (w, h), Image.AFFINE, (q / s * kx, 0, -ox / s * kx, 0, q / s * ky, -oy / s * ky), Image.BILINEAR
            ),
            np.float32,
        )

    best = None
    for it in range(14):
        A, F = [put(alphas[i], i) for i in range(n)], [put(faces[i], i) > 0.5 for i in range(n)]
        F = [f & (a > 0.5) for f, a in zip(F, A)]
        hid = np.array([[(F[i] & (A[j] > 0.5)).sum() / max(1, F[i].sum()) if i != j else 0 for j in range(n)] for i in range(n)])
        order = []
        for r in rows:
            order += list(
                min(
                    itertools.permutations(r),
                    key=lambda p: (
                        round(sum(hid[p[a], p[b]] ** 1.5 for a in range(len(p)) for b in range(a + 1, len(p))), 4),
                        [plan[i][1] for i in p],
                    ),
                )
            )
        pos = {i: a for a, i in enumerate(order)}
        cov = [float(min(1, sum(hid[i, j] for j in range(n) if pos[j] > pos[i]))) for i in range(n)]
        if best is None or max(cov) < max(best[2]) - 1e-6:
            best = (list(order), [list(p) for p in plan], cov)
        if max(cov) <= most:
            break
        i = int(np.argmax(cov))
        j = max((j for j in range(n) if pos[j] > pos[i]), key=lambda j: hid[i, j])
        W, H = size
        mv = lambda t, dx, dy: plan.__setitem__(t, [plan[t][0] + dx, plan[t][1] + dy, plan[t][2] + dx, plan[t][3] + dy])
        room = lambda t, d: max(-0.03 * W - plan[t][0], min(1.03 * W - plan[t][2], d))
        sg = 1 if plan[j][0] + plan[j][2] >= plan[i][0] + plan[i][2] else -1
        mv(j, room(j, sg * 0.018 * W), 0)
        mv(i, room(i, -sg * 0.012 * W), 0)
        if z[j] > z[i]:
            mv(j, 0, min(0.018 * H, max(0, 0.90 * H - plan[j][3])))
            mv(i, 0, -min(0.008 * H, max(0, plan[i][1] - 0.035 * H)))
        elif it > 4:
            plan[j] = [
                (plan[j][0] + plan[j][2]) / 2 + 0.95 * (v - (plan[j][0] + plan[j][2]) / 2) if c in (0, 2) else plan[j][1] + 0.95 * (v - plan[j][1])
                for c, v in enumerate(plan[j])
            ]
    return best


def _down(m, q=6):
    return np.asarray(Image.fromarray(m.astype(np.float32)).resize((m.shape[1] // q, m.shape[0] // q), Image.BOX), np.float32)


def _up(m, size):
    return np.asarray(Image.fromarray(m.astype(np.float32)).resize(size, Image.BILINEAR), np.float32)


def _quilt(col, src, need, seed=0, ps=22):
    """Fills `need` with overlapping random patches of `col` taken where `src` is true, near the same column."""
    h, w = src.shape
    r = ps // 2
    rng = np.random.default_rng(seed + 7)
    ins = ndi.minimum_filter(src, size=ps + 1)
    ins = ins if ins.any() else ndi.binary_erosion(src, iterations=2)
    ins[:r] = ins[-r:] = False
    ins[:, :r] = ins[:, -r:] = False
    j = ndi.distance_transform_edt(~src, return_distances=False, return_indices=True)
    base = np.stack([ndi.gaussian_filter(col[j[0], j[1], c], 5) for c in range(3)], -1)
    sy, sx = np.nonzero(ins)
    if len(sy) < 5:
        return base
    g = np.hanning(ps + 2)[1:-1]
    win = np.outer(g, g).astype(np.float32)
    out = np.zeros((h + 2 * ps, w + 2 * ps, 3), np.float32)
    ws = np.zeros((h + 2 * ps, w + 2 * ps), np.float32)
    P = lambda y, x: (slice(y - r + ps, y + r + ps), slice(x - r + ps, x + r + ps))
    nd = np.pad(need, ps)
    for y in range(0, h + r, r - 2):
        for x in range(0, w + r, r - 2):
            if not nd[P(y, x)].any():
                continue
            d = np.abs(sx - x)
            c = np.nonzero(d <= max(d.min() + 6, 0.06 * w))[0]
            k = c[rng.integers(len(c))]
            out[P(y, x)] += win[..., None] * col[sy[k] - r : sy[k] + r, sx[k] - r : sx[k] + r]
            ws[P(y, x)] += win
    out, ws = out[ps:-ps, ps:-ps], ws[ps:-ps, ps:-ps]
    t = np.clip(ws / 0.3, 0, 1)[..., None]
    return base * (1 - t) + out / np.maximum(ws, 1e-3)[..., None] * t


def _mirror(L, al, E, end, bb, sides):
    """The body goes on below its last row (and beyond the sides of its painting) with its own mirrored strokes, spread to the width it has at the edge.
    L: colour x alpha, E: where (0..1), end: last painted row, bb: blending width, sides: the cut sides [(x, -1 or 1)] -> colour of every pixel (h, w, 3), how good it is (h, w)
    """
    h, w = al.shape
    Y, X = np.mgrid[:h, :w].astype(np.float32)
    yl = float(np.clip(end - bb, 8, h - 1)) if end < h - 2 else h
    on = al > 0.5
    hit = E > 0.004
    if yl < h - 3:
        l = np.where(on.any(1), on.argmax(1), 0).astype(np.float32)
        r = np.where(on.any(1), w - 1 - on[:, ::-1].argmax(1), w - 1).astype(np.float32)
        l, r = [ndi.gaussian_filter1d(ndi.median_filter(v, 9, mode="nearest"), 6, mode="nearest") for v in (l, r)]
        i = int(yl)
        deep = max(60.0, 0.24 * h)
        t = np.abs(np.arange(h) - yl) % (2 * deep)
        ym = np.where(np.arange(h) > yl, yl - np.minimum(t, 2 * deep - t), np.arange(h)).astype(np.float32)
        j = ym.round().astype(int).clip(0, h - 1)
        d = 0.10 * np.maximum(0, np.arange(h) - yl)
        lt, rt = l[i] - d, r[i] + d
        lo, hi = l[j] + 6, r[j] - 6
        u = np.clip((X - lt[:, None]) / np.maximum(rt - lt, 1)[:, None], 0, 1)
        low = Y > yl
        X = np.where(low, lo[:, None] + u * (hi - lo)[:, None], X)
        Y = np.where(low, ym[:, None], Y)
    for n, (x, sg) in enumerate(sides):
        xl = x - sg * 0.03 * w
        out = sg * (X - xl) > 0
        rng = np.random.default_rng(n + 11)
        wob = (
            lambda: 0.016
            * w
            * (lambda v: v / max(1e-6, np.abs(v).max()))(
                np.asarray(Image.fromarray(rng.normal(0, 1, (h // 60 + 2, w // 60 + 2)).astype(np.float32)).resize((w, h), Image.BICUBIC), np.float32)
            )
        )
        X2, Y2 = 2 * xl - X + wob(), Y - 0.055 * h + wob()
        Y = np.where(out & (Y2 > 0), Y2, Y)
        X = np.where(out, np.where(sg * (X2 - xl) > 0, xl, X2), X)
    c = [Y[hit], X[hit]]
    g = lambda v: ndi.map_coordinates(v, c, order=1, mode="nearest")
    a = g(al)
    out = np.zeros_like(L)
    ok = np.zeros((h, w), np.float32)
    out[hit] = np.stack([g(L[..., k]) for k in range(3)], -1) / np.maximum(a, 0.05)[:, None]
    ok[hit] = np.clip((a - 0.6) / 0.35, 0, 1)
    return out, ok


def _plain(fc, L, al, E, end, bb):
    """Mirrored fur below the last row of a body, without its marks: the strokes of the mirror image on the colours that the last rows have, which run together further down.
    fc: mirrored colours, L: colour x alpha, E: where, end: last painted row, bb: blending width"""
    h, w = al.shape
    q = 6
    y1 = int(np.clip(end - bb, 12, h - 1))
    rows = slice(max(0, y1 - int(0.03 * h)), y1)
    a = al[rows].sum(0)
    on = a > 0.5 * (rows.stop - rows.start)
    if on.sum() < 40:
        return fc
    line = L[rows].sum(0) / np.maximum(a, 1e-3)[:, None]
    j = ndi.distance_transform_edt(~on, return_distances=False, return_indices=True)[0]
    line, low = line[j], np.empty_like(fc[y1:])
    steps = [0.012 * w * 1.6**k for k in range(6)]  # ever softer copies of the last rows
    soft = np.stack([ndi.gaussian_filter1d(line, v, axis=0, mode="nearest") for v in steps])
    t = np.clip((np.arange(h - y1)) / (0.22 * h) * (len(steps) - 1), 0, len(steps) - 1.001)
    k, f = t.astype(int), (t - t.astype(int))[:, None, None]
    low = soft[k] * (1 - f) + soft[k + 1] * f
    m = _down((E > 0.004).astype(np.float32), q)
    g = lambda v: ndi.gaussian_filter(v, 0.014 * w / q)
    mean = np.stack([_up(g(_down(fc[..., c], q) * m) / np.maximum(g(m), 1e-3), (w, h)) for c in range(3)], -1)
    out = fc.copy()
    out[y1:] = low + (fc - mean)[y1:].clip(-45, 45)
    return out.clip(0, 255)


def _shoulder(al, x, sg, y1, y2, deep, wave):
    """Cuts the corner of a body that touches the side x of its painting from row y1 on: the outline comes in from the side towards y1. deep: how far at most"""
    h, w = al.shape
    deep = min(deep, 0.8 * (y2 - y1))
    if deep < 4:
        return al
    y0 = max(0, int(y1 - 0.3 * deep))
    yy = np.arange(y0, y2)[:, None].astype(np.float32)
    t = deep * np.sqrt(np.clip((y2 - yy) / max(1.0, y2 - y1), 0, 1)) * np.interp(yy[:, 0], np.linspace(0, h, len(wave)), wave[:, 0])[:, None]
    a, b = sorted((int(np.clip(x - sg * 2 * deep, 0, w)), int(np.clip(x + sg * 4, 0, w))))
    xx = np.arange(a, b)[None].astype(np.float32)
    out = al.copy()
    out[y0:y2, a:b] *= np.clip((sg * (x - xx) - t) / (0.006 * w) + 0.5, 0, 1)
    return out


def assemble(layers, heads, plan, order, bg, size=(1344, 1680), shadow=0.25, most=1.60, mirror=True):
    """layers [(L, k)] of the single portraits, heads: painted head boxes on them, plan: head boxes on the final picture (its pixels), order back to front.
    -> (picture, report, unfinished): unfinished = soft mask of the places where a body stops at the edge of its own painting and goes on as a rough colour fill.
    most: how far a short chest is lengthened. mirror: what is still missing below is its own mirror image, colours included (a white patch appears twice), otherwise only the brushstrokes are mirrored
    """
    w, h = size
    C = np.broadcast_to(np.asarray(bg, np.float32), (h, w, 3)).copy()
    under = np.zeros((h, w), np.float32)
    rep = []
    q = 6
    todo = np.zeros((h // q, w // q), np.float32)
    faces = np.zeros_like(todo)
    yy, xx = np.mgrid[: h // q, : w // q].astype(np.float32) * q + q / 2
    for i in order:
        L, k = layers[i][:2]
        H, W = k.shape
        a, p = heads[i], plan[i]
        s, ox, oy = _fit(a, p)
        hh = s * (a[3] - a[1])
        chin = min(H - 8.0, a[3] - 0.05 * (a[3] - a[1]))
        have, need = (H - chin) * s, h - (oy + chin * s)
        st = float(np.clip((1.03 * need / max(1.0, have) - 0.125) / 0.875, 1.0, most)) if need > have else 1.0
        al = 1 - k
        L2, al = _place(L, s, ox, oy, size, chin, st), _place(al, s, ox, oy, size, chin, st).clip(0, 1)
        end = oy + chin * s + have * (0.875 * st + 0.125)
        top = oy + s * a[1]
        side = (ox, ox + W * s)
        sa = _down(al, q)
        R = np.zeros_like(sa)
        Rb = np.zeros_like(sa)
        E = np.zeros_like(sa)
        bb = 0.045 * h
        wave = ndi.gaussian_filter1d(np.random.default_rng(i + 3).normal(0, 1, (h // q, 1)), 2.5, axis=0)
        wave = np.clip(1 + 0.16 * wave / max(1e-6, wave.std()), 0.5, 1.5).astype(np.float32)
        if end < h - 2:  # the chest stops above the bottom edge
            row = np.nonzero(al[max(0, int(end) - 8)] > 0.5)[0]
            if len(row) > 0.1 * hh:
                d = np.maximum(0, yy - end) * 0.10
                zone = (xx > row.min() - d) & (xx < row.max() + d)
                E = np.maximum(E, zone * np.clip((yy - end) / bb + 1, 0, 1))
                Rb[zone & (yy >= end - bb)] = 1
        cuts = []
        al0 = al
        for x, sg in ((side[0], -1), (side[1], 1)):  # the body is cut by the side of its painting
            if not 2 < x < w - 2:
                continue
            col = al[:, int(np.clip(x - sg * 6, 0, w - 1))] > 0.5
            lim = int(max(0, top + 0.35 * hh))
            high = np.nonzero(col[:lim])[0]
            col[:lim] = False
            ys = np.nonzero(col)[0]
            if len(high) > 0.02 * h:
                al = _shoulder(al, x, sg, high.min(), lim, min(0.16 * hh, max(0.0, sg * (x - (p[2] if sg > 0 else p[0])))), wave)
                L2 = L2 * np.minimum(1, al / np.maximum(al0, 1e-3))[..., None]
                al0 = al
            if len(ys) < 0.05 * hh:
                continue
            cuts.append((x, sg))
            y0 = ys.min()
            out = sg * (xx - x)
            d = np.minimum(0.10 * w, 0.55 * np.maximum(0, yy - y0)) * wave
            E = np.maximum(E, (out < d) * (yy > y0) * np.clip(out / (0.03 * w) + 1, 0, 1))
            R[(out > -0.03 * w) & (out < d + 0.02 * w) & (yy > y0 - 0.02 * h)] = 1
        face = (yy < top + 0.9 * hh) & (np.abs(xx - (p[0] + p[2]) / 2) < 0.42 * s * (a[2] - a[0]))
        E[face] = 0
        R[face] = 0
        Rb[face] = 0  # never its face
        if E.any():  # rough continuation: patches of its own painted fur, taken from above
            z = 3
            sb = _down(al, z)
            col = np.stack([_down(L2[..., c], z) for c in range(3)], -1) / np.maximum(sb, 1e-3)[..., None]
            ry = np.arange(sb.shape[0])[:, None] * z
            src = (sb > 0.95) & (ry > top + 0.85 * hh)
            src = src if ndi.binary_erosion(src, iterations=6).sum() > 40 else sb > 0.95
            so = _up(ndi.gaussian_filter(E, 0.8), size)
            j = ndi.distance_transform_edt(~src, return_distances=False, return_indices=True)
            base = np.stack([_up(ndi.gaussian_filter(col[j[0], j[1], c], 5), size) for c in range(3)], -1)
            fc, ok = _mirror(L2, al, so, end, bb, cuts)
            if not mirror and end < h - 2:
                fc = _plain(fc, L2, al, so, end, bb)
            fc = fc * ok[..., None] + base * (1 - ok[..., None])
            L2 = L2 * (1 - so[..., None]) + fc * so[..., None]
            al = al * (1 - so) + so
            R = np.maximum(
                R, Rb * (_down(np.where(so > 0.5, ok, 1.0), q) < 0.5)
            )  # below: the mirrored strokes are good enough, only where there was nothing to mirror is something left to paint
        if under.max() > 0.5 and shadow:
            sh = ndi.gaussian_filter(al, 0.013 * h)
            C *= (1 - shadow * (sh * under * (1 - al)).clip(0, 1) ** 0.7)[..., None]  # a soft contact shadow, only on the pet behind
        C = L2 + (1 - al)[..., None] * C
        under = np.maximum(under, al)
        todo = np.maximum(todo * (1 - sa * (1 - R)), R)
        rep.append({"i": i, "scale": round(s, 3), "stretch": round(st, 2), "end": round(end / h, 3), "todo": round(float(R.mean()), 4)})
    return C.clip(0, 255), rep, _up(ndi.gaussian_filter(todo, 1.0), size)


def mend(C, M, bg, paint, matte, colour, kinds, seed=1, size=(896, 1120), style="gouache painting", off=0.2):
    
    """Finish the unfinished places of an assembled group: the painter fills only the mask and sees everything else."""
    h, w = M.shape
    sm = np.asarray(Image.fromarray(C.round().astype(np.uint8)).resize(size, Image.LANCZOS), np.float32)
    m = np.asarray(Image.fromarray(M).resize(size, Image.BILINEAR), np.float32)
    I = paint(
        MEND.replace("{style}", style).replace("{pets}", ", ".join(kinds[:-1]) + " and " + kinds[-1]).replace("{colour}", colour),
        [sm],
        size[0],
        size[1],
        seed,
        init=sm,
        mask=ndi.grey_dilation(m, size=(17, 17)).clip(0, 1),
    )
    L, k, _ = layer(I, matte(I))
    J = L + k[..., None] * np.asarray(bg, np.float32)
    J = np.stack([np.asarray(Image.fromarray(J[..., c].astype(np.float32)).resize((w, h), Image.LANCZOS)) for c in range(3)], -1)
    t = np.clip(M * 1.6 - 0.2, 0, 1)[..., None]
    z = 8
    lj, lc = [_to_lab(np.stack([ndi.gaussian_filter(_down(v[..., c], z), 3) for c in range(3)], -1)) for v in (J, C)]
    in_ = _down(M, z) > 0.5
    places, n = ndi.label(in_)
    far = np.sqrt(((lj - lc) ** 2).sum(-1)) > 20
    bad = [q for q in range(1, n + 1) if far[places == q].mean() > off]
    if in_.any() and far[in_].mean() > 0.2 or len(bad) == n:
        return C, I  # background or another colour came where fur was wanted: the rough fur is better
    if bad:
        own = ndi.distance_transform_edt(~in_, return_distances=False, return_indices=True)
        t = t * (_up((~np.isin(places[own[0], own[1]], bad)).astype(np.float32), (w, h)) > 0.5)[..., None]
    return (J * t + C * (1 - t)).clip(0, 255), I


MEND = "Finish this {style} of {pets} in exactly the same technique. Continue the fur of the chests and shoulders naturally down to the bottom edge of the picture and out to the sides, no paws, no floor, no shadow. Keep the heads and everything else exactly as it is. Flat solid {colour} background, no text."


def restless(I, a, hb):
    """How strong are the bands and patches on the painted body? (contrast of L between two blurs, below the head; about 2 calm .. 9 strong stripes)"""
    h, w = a.shape
    z = (448, round(448 * h / w))
    s = 448 / w
    J = np.stack([np.asarray(Image.fromarray(I[..., c].astype(np.float32)).resize(z, Image.BOX), np.float32) for c in range(3)], -1)
    m = np.asarray(Image.fromarray(a.astype(np.float32)).resize(z, Image.BOX)) > 0.9
    m[: max(0, int((hb[3] + 0.06 * (hb[3] - hb[1])) * s))] = False
    m = ndi.binary_erosion(m, iterations=5)
    if m.sum() < 1500:
        return None
    l = _to_lab(J.clip(0, 255))[..., 0]
    f = m.astype(np.float32)
    g = lambda k: ndi.gaussian_filter(l * f, k) / (ndi.gaussian_filter(f, k) + 1e-3)
    return float(np.sqrt(((g(2.0) - g(14.0))[m] ** 2).mean()))


def foot(a, hb, group=False):
    """A bust runs out of the picture at the bottom edge. Where does the painted body really end? a: matte, hb: head box -> (row where it is still whole, (zoom, dx, dy) that
    brings this row to the edge, share of the height that is missing), None: it reaches the edge, or there is too little of it."""
    h, w = a.shape
    on = a > 0.5
    c = ndi.uniform_filter1d(on.sum(1).astype(float), 5)
    hw, hh = hb[2] - hb[0], hb[3] - hb[1]
    y0 = int(min(h - 2, hb[3]))
    u = np.maximum.accumulate(c[y0:])
    wide = np.where(on.any(1), w - on.argmax(1) - on[:, ::-1].argmax(1), 0)
    whole = (c >= 0.9 * wide)[y0:] & (c[y0:] >= 0.86 * u)
    full = np.nonzero(whole & (c[y0:] >= 0.6 * hw))[0]
    if not len(full) or whole[-3:].all():
        return None
    y = y0 + int(full.max()) - 2
    short = c[-1] < 0.6 * min(hw, u[-1])
    if y > 0.985 * h or y < hb[3] + 0.18 * hh:
        return None
    if group:
        return (y, None, 1 - y / h) if short or y > 0.88 * h else None  # assemble() stretches the body
    top = float(np.nonzero(on.sum(1) > 3)[0].min())
    need = (h - top) / (y - top)
    z = min(need, 1.28 if short else 1.12, max(1.0, 0.64 * h / hh), max(1.0, 0.95 * w / hw))
    dy = h - top - (y - top) * z
    if dy > (0.06 if short else 0.02) * h:
        return None
    cx = (hb[0] + hb[2]) / 2
    l, r = [cx + (v - cx) * z for v in (hb[0], hb[2])]
    dx = max(0.0, 0.02 * w - l) - max(0.0, r - 0.98 * w)
    dx = float(np.clip(dx, (w - cx) * (1 - z), -cx * (1 - z)))
    return y, (z, cx - cx * z + dx, top - top * z + dy), 1 - y / h


def single(L, k, bg, size=(1344, 1680), fit=None):
    bg = np.asarray(bg, np.float32)
    C = L + k[..., None] * bg
    flat = (np.abs(C - bg).max(-1) < 0.5) & (k > 0.999)
    if fit:  # (zoom, dx, dy): enlarged, so that the bottom edge cuts the body
        z, dx, dy = fit
        q = size[0] / k.shape[1]
        m = (1 / (z * q), 0, -dx / z, 0, 1 / (z * q), -dy / z)
        im = np.stack(
            [
                np.asarray(Image.fromarray(C[..., c].astype(np.float32)).transform(size, Image.AFFINE, m, Image.BICUBIC, fillcolor=float(bg[c])))
                for c in range(3)
            ],
            -1,
        )
        f = np.asarray(Image.fromarray(flat.astype(np.uint8)).transform(size, Image.AFFINE, m, Image.NEAREST, fillcolor=1)) > 0
        im[ndi.binary_erosion(f, iterations=4)] = bg
        return im.clip(0, 255)
    im = np.stack([np.asarray(Image.fromarray(C[..., c].astype(np.float32)).resize(size, Image.LANCZOS)) for c in range(3)], -1)
    f = np.asarray(Image.fromarray(flat).resize(size, Image.NEAREST))
    im[ndi.binary_erosion(f, iterations=4)] = bg
    return im.clip(0, 255)  # no resampling ripples on the flat background
