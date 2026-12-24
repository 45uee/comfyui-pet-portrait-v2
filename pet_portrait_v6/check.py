"""check : is a painting right? The same measurements on the head of the photo and on the painted head, laid over each other, plus a look at the whole
painting for things that must not be there. measure() -> numbers, faults() -> named faults (empty = good)."""

import math, re
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ANI = ["dog", "cat", "rabbit", "guinea pig", "hamster", "horse", "bird", "chinchilla", "ferret", "hedgehog", "animal"]
WHOLE = ANI + [
    "head",
    "animal head",
    "collar",
    "harness",
    "leash",
    "bandana",
    "bow tie",
    "clothes",
    "hat",
    "muzzle",
    "glasses",
    "tag",
    "toy",
    "person",
    "hand",
    "text",
    "paw",
    "blanket",
    "strap",
]
HEAD = ["ear", "eye", "tongue", "open mouth", "nose", "head", "tag", "collar"]
PX = 768


def _u8(x):
    return np.clip(x, 0, 255).round().astype(np.uint8)


PAD = 1.18  # side of the close-up / longer side of the head box


def crop(I, b, bg, px=PX, pad=PAD):
    """Square picture around a head box, like the composer's close-up of the photo."""
    s = pad * max(b[2] - b[0], b[3] - b[1])
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    x0, y0 = cx - s / 2, cy - s / 2
    h, w = I.shape[:2]
    m = int(math.ceil(max(0, -x0, -y0, x0 + s - w, y0 + s - h))) + 1
    im = np.empty((h + 2 * m, w + 2 * m, 3), np.uint8)
    im[:] = _u8(np.asarray(bg, np.float32))
    im[m:-m, m:-m] = _u8(I)
    return np.asarray(Image.fromarray(im).resize((px, px), Image.LANCZOS, box=(x0 + m, y0 + m, x0 + m + s, y0 + m + s)), np.float32), (x0, y0, s)


def _parts(r, noun, thr, big=0.5):
    """Separate masks of one noun (288x288, bool), best first."""
    out = []
    for n, a, p, m in sorted(zip(r["noun"], r["score"], r["pres"], r["masks"]), key=lambda t: -t[1] * t[2]):
        if n != noun or a * p < thr:
            continue
        m = m > 0
        if m.sum() < 25 or any((m & o).sum() > big * min(m.sum(), o.sum()) for o, _ in out):
            continue
        out.append((m, float(a * p)))
    return out


def _best(r, noun):
    return max([a * p for n, a, p in zip(r["noun"], r["score"], r["pres"]) if n == noun], default=0.0)


def _lab(rgb):
    c = np.clip(rgb / 255.0, 0, 1)
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    x = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / np.array([0.9505, 1.0, 1.089])
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _move(m, s, dx, dy, n):
    """m (n x n) drawn s times larger around the centre and shifted by dx, dy pixels."""
    k = 1 / s
    c = (n - 1) / 2
    return np.asarray(
        Image.fromarray(m.astype(np.float32)).transform((n, n), Image.AFFINE, (k, 0, c - k * (c + dx), 0, k, c - k * (c + dy)), Image.BILINEAR),
        np.float32,
    )


def align(a, b):
    """Scale and shift that lay the painted head b on the head a of the photo -> (iou, s, dx, dy), shifts as parts of the side."""
    n = 72
    sm = lambda m: np.asarray(Image.fromarray(m.astype(np.float32)).resize((n, n), Image.BOX), np.float32)
    A, B = sm(a), sm(b)
    best = (-1, 1, 0, 0)
    for S, D in (((0.8, 0.9, 1.0, 1.1, 1.22), (-6, -3, 0, 3, 6)), ((0.95, 1.0, 1.05), (-2, -1, 0, 1, 2))):
        b0 = best if best[0] >= 0 else (0, 1, 0, 0)
        for s in S:
            for dx in D:
                for dy in D:
                    q = (b0[1] * s, b0[2] + dx, b0[3] + dy)
                    M = _move(B, *q, n)
                    i = np.minimum(A, M).sum() / max(1.0, np.maximum(A, M).sum())
                    best = max(best, (float(i), *q))
    return best[0], best[1], best[2] / n, best[3] / n


def head_facts(sam, hd):
    """Parts of one head close-up."""
    r = sam(hd, HEAD, thr=0.25, top=6, feats=True)
    d = np.abs(hd - np.median(np.concatenate([hd[:6].reshape(-1, 3), hd[:, :6].reshape(-1, 3)]), 0)).max(-1) > 10
    fg = np.asarray(Image.fromarray(d.astype(np.float32)).resize((288, 288), Image.BOX)) > 0.5
    h = _parts(r, "head", 0.3)
    hm = h[0][0] if h and h[0][0].sum() > 4000 else ndi.binary_opening(fg, iterations=2)
    ha = max(1, hm.sum())
    area = {
        n: float(max([(a * p, (q > 0).sum()) for w, a, p, q in zip(r["noun"], r["score"], r["pres"], r["masks"]) if w == n], default=(0, 0))[1] / ha)
        for n in ("tongue", "open mouth")
    }
    return {
        "tip": area["tongue"] < 0.014 and area["open mouth"] < 0.020,
        "r": r,
        "hm": hm,
        "fg": fg,
        "ear": _parts(r, "ear", 0.5),
        "eye": _parts(r, "eye", 0.5),
        "nose": _parts(r, "nose", 0.5),
        "tongue": _best(r, "tongue"),
        "open": _best(r, "open mouth"),
        "tag": _best(r, "tag"),
        "collar": _best(r, "collar"),
        "f": r["f"],
    }


def blue_tongue(hp, hd):
    """Chow and shar-pei: the painter makes every tongue pink."""
    t = [(a * p, i) for i, (n, a, p) in enumerate(zip(hp["r"]["noun"], hp["r"]["score"], hp["r"]["pres"])) if n == "tongue" and a * p > 0.6]
    if not t:
        return False
    m = ndi.binary_erosion(hp["r"]["masks"][max(t)[1]] > 0, iterations=2)
    s = np.stack([np.asarray(Image.fromarray(np.asarray(hd, np.float32)[..., c]).resize((288, 288), Image.BOX)) for c in range(3)], -1)
    if m.sum() < 60:
        return False
    L, a, b = np.median(_lab(s)[m], 0)
    return bool(b < -3 and a < 16 and L < 75)


def features(hp, eyes=True):
    """Eyes, nose, tongue and mouth on the head close-up, a bit wider (288x288, bool). eyes=False: they are closed, that is fur"""
    m = np.zeros((288, 288), bool)
    for n, a, p, q in zip(hp["r"]["noun"], hp["r"]["score"], hp["r"]["pres"], hp["r"]["masks"]):
        if n in ("eye", "nose", "tongue", "open mouth")[not eyes :] and a * p > 0.4 and (q > 0).sum() < 0.35 * hp["hm"].sum():
            m |= q > 0
    return ndi.binary_dilation(m, iterations=3) if m.any() else m


def small(pic, n=288):
    return np.stack([np.asarray(Image.fromarray(pic[..., c].astype(np.float32)).resize((n, n), Image.BOX)) for c in range(3)], -1)


def darkness(pic, h):
    """Lab lightness of the fur of a head without its white and pale places, or None. pic: close-up of the photo, h: its head_facts()"""
    fur = h["hm"] & h["fg"] & ~features(h)
    if fur.sum() < 600:
        return None
    from .finish import _to_lab

    L = _to_lab(small(pic))[..., 0][fur]
    low = L[L < 60]
    return float(np.median(low)) if len(low) > 0.15 * len(L) else None


def ears(hp, ph):
    """(lightness of the head, lightness of its ears, colour word) or None."""
    e = np.any([m for m, _ in hp["ear"]], 0) if hp["ear"] else None
    if e is None or e.sum() < 150:
        return None
    h = hp["hm"] & hp["fg"] & ~ndi.binary_dilation(e, iterations=3) & ~features(hp)
    e = e & hp["fg"]
    if h.sum() < 400 or e.sum() < 150:
        return None
    q = small(ph)
    a, b = np.median(_lab(q[h]), 0), np.median(_lab(q[e]), 0)
    s = math.hypot(b[1], b[2]) / (max(b[0], 12) + 16)
    return float(a[0]), float(b[0]), "black" if b[0] < 17 else "dark brown" if s > 0.20 else "dark grey"


def short_ears(hp):
    """Do both hanging ears end above the nose? Then they are short and stick out, and do not hang down beside the head."""
    if len(hp["ear"]) < 2 or not hp["nose"]:
        return False
    e = np.any([m for m, _ in hp["ear"]], 0)
    return bool(np.nonzero(e.any(1))[0].max() < ndi.center_of_mass(hp["nose"][0][0])[0])


def one_up(hp):
    """Does one ear (of a rabbit) stand up while the other one hangs down?"""
    if len(hp["ear"]) != 2:
        return False
    a, b = sorted((float(np.nonzero(m)[0].mean()), float(np.nonzero(m)[0].min())) for m, _ in hp["ear"])
    r = hp["hm"] & ~ndi.binary_dilation(np.any([m for m, _ in hp["ear"]], 0), iterations=2)
    ys = np.nonzero(r)[0]
    if len(ys) < 500:
        return False
    top, h = np.percentile(ys, 3), np.percentile(ys, 97) - np.percentile(ys, 3)
    return bool(a[0] < top + 0.05 * h and b[1] > top + 0.10 * h and b[0] > top + 0.40 * h)


def eye_view(pic, hp, px=640):
    """The eyes of a head close-up, enlarged."""
    n = pic.shape[0] / 288
    E = [m for m, _ in hp["eye"][:2]]
    if E:
        ys, xs = np.nonzero(np.any(E, 0))
        p = 0.16 * math.sqrt(max(1, hp["hm"].sum()))
        b = (xs.min() - p, ys.min() - p, xs.max() + p, ys.max() + p)
    else:
        ys, xs = np.nonzero(hp["hm"])
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        b = (x0 + 0.1 * (x1 - x0), y0 + 0.2 * (y1 - y0), x1 - 0.1 * (x1 - x0), y0 + 0.65 * (y1 - y0))
    b = [int(np.clip(v * n, 0, pic.shape[0])) for v in b]
    c = Image.fromarray(_u8(pic[b[1] : max(b[1] + 8, b[3]), b[0] : max(b[0] + 8, b[2])]))
    k = px / max(c.size)
    return np.asarray(c.resize((max(16, int(c.width * k)), max(16, int(c.height * k))), Image.BICUBIC))


def dark_ears(t):
    return t is not None and t[1] < 38 and t[0] - t[1] > 22


def lightness(hp, ph):
    """Median L* of the head's fur."""
    m = hp["hm"] & hp["fg"] & ~features(hp)
    return float(np.median(_lab(small(ph)[m])[:, 0])) if m.sum() > 200 else None


def fur(hp, ph):
    """Median Lab colour of the head."""
    m = hp["hm"] & hp["fg"]
    return [float(v) for v in np.median(_lab(small(ph)[m]), 0)] if m.sum() > 200 else None


def back(m, box, shape):
    """A 288x288 mask of a head crop (crop()'s x0, y0, side) -> the same place on the whole picture, soft."""
    x0, y0, s = box
    h, w = shape[:2]
    n = m.shape[0]
    k = n / s
    return np.asarray(
        Image.fromarray(ndi.gaussian_filter(m.astype(np.float32), 1.0)).transform(
            (w, h), Image.AFFINE, (k, 0, -x0 * k, 0, k, -y0 * k), Image.BILINEAR
        ),
        np.float32,
    )


def yellow(hp, ph):
    """Lab b* of the brighter half of the fur on the photo's head: how yellow is it?"""
    n = 288
    q = np.stack([np.asarray(Image.fromarray(ph[..., c].astype(np.float32)).resize((n, n), Image.BOX)) for c in range(3)], -1)
    m = hp["hm"] & hp["fg"]
    if m.sum() < 200:
        return None
    l = _lab(q[m])
    return float(np.median(l[l[:, 0] >= np.median(l[:, 0]), 2]))


def tint(hp, ph):
    """Lab colour of the brightest fur on the photo's head when it is clearly not neutral, else None. Only for pets that have white fur there."""
    m = hp["hm"] & hp["fg"] & ~features(hp)
    if m.sum() < 400:
        return None
    l = _lab(small(ph)[m])
    t = np.median(l[l[:, 0] >= np.percentile(l[:, 0], 92)], 0)
    return t if t[0] > 45 and 7 < math.hypot(t[1], t[2]) < 45 else None


def compare(hp, hq, ph, pq):
    """photo head facts, painted head facts, the two pictures (PX) -> likeness numbers"""
    n = 288
    iou, s, dx, dy = align(hp["hm"], hq["hm"])
    mv = lambda m: _move(m, s, dx * n, dy * n, n) > 0.5
    o = {"head_iou": iou, "al": [round(v, 3) for v in (s, dx, dy)]}
    un = lambda l: np.any([m for m, _ in l], 0) if l else np.zeros((n, n), bool)
    ea, eb = un(hp["ear"]), mv(un(hq["ear"]))
    o["ear"] = [len(hp["ear"]), len(hq["ear"])]
    o["ear_iou"] = float((ea & eb).sum() / max(1, (ea | eb).sum())) if ea.any() and eb.any() else None
    o["ear_in"] = (
        float((ea & eb).sum() / max(1, min(ea.sum(), eb.sum()))) if ea.any() and eb.any() else None
    )  # one lies inside the other: only the outlines SAM took differ
    S = ndi.binary_dilation(hp["hm"] | ea, iterations=5)
    E = [mv(m) for m, _ in hq["ear"]]
    o["ear_out"] = float(
        max([1 - (e & S).sum() / e.sum() for e in E if e.sum() > 60], default=0.0)
    )  # does an ear stick out where the photo has none?
    ya, yb = un(hp["eye"]), mv(un(hq["eye"]))
    o["eye"] = [len(hp["eye"]), len(hq["eye"])]
    cen = lambda m: np.array(ndi.center_of_mass(m))
    hs = math.sqrt(max(1, hp["hm"].sum()))
    if ya.any() and yb.any():
        pa, pb = [cen(m) for m, _ in hp["eye"][:2]], [cen(mv(m)) for m, _ in hq["eye"][:2] if mv(m).any()]
        o["eye_d"] = float(max(min(np.linalg.norm(p - q) for q in pb) for p in pa) / hs) if pb else None
        o["eye_area"] = [float(ya.sum() / hs**2), float(yb.sum() / hs**2)]
    if hp["nose"] and hq["nose"]:
        mn = mv(hq["nose"][0][0])
        o["nose_d"] = float(np.linalg.norm(cen(hp["nose"][0][0]) - cen(mn)) / hs) if mn.any() else None
    o["tongue"], o["open"], o["tag"], o["collar"] = [[round(hp[k], 2), round(hq[k], 2)] for k in ("tongue", "open", "tag", "collar")]
    # colours at the same place
    g = 24
    b = hp["hm"] & hp["fg"] & mv(hq["hm"] & hq["fg"])
    w = np.asarray(Image.fromarray(b.astype(np.float32)).resize((g, g), Image.BOX))
    q = np.stack(
        [_move(np.asarray(Image.fromarray(pq[..., c].astype(np.float32)).resize((n, n), Image.BOX)), s, dx * n, dy * n, n) for c in range(3)], -1
    )
    p = np.stack([np.asarray(Image.fromarray(ph[..., c].astype(np.float32)).resize((n, n), Image.BOX)) for c in range(3)], -1)
    if b.sum() > 500:
        la, lb = _lab(p), _lab(q)
        d = [np.asarray(Image.fromarray(((lb - la)[..., c] * b).astype(np.float32)).resize((g, g), Image.BOX)) for c in range(3)]
        ok = w > 0.4
        D = np.stack([x[ok] / w[ok] for x in d], -1)
        m = np.median(D, 0)
        G = lambda l: np.stack(
            [np.asarray(Image.fromarray((l[..., c] * b).astype(np.float32)).resize((g, g), Image.BOX))[ok] / w[ok] for c in (1, 2)], -1
        )
        qa, qb = G(la), G(lb)
        o["chroma"] = [round(float(np.linalg.norm(x, axis=1).mean()), 1) for x in (qa, qb)]
        mb = np.median(qb, 0)
        o["hue"] = round(math.degrees(math.atan2(mb[1], mb[0])), 1)
        o["shift"] = [round(float(v), 1) for v in m]
        o["dE"] = float(np.linalg.norm(D, axis=1).mean())
        o["dRest"] = float(np.linalg.norm(D - m, axis=1).mean())
        o["dAB"] = float(np.linalg.norm(D[:, 1:], axis=1).mean())
        A = la[hp["hm"] & hp["fg"]]
        B = _lab(np.stack([np.asarray(Image.fromarray(pq[..., c].astype(np.float32)).resize((n, n), Image.BOX)) for c in range(3)], -1))[
            hq["hm"] & hq["fg"]
        ]
        if len(A) > 200 and len(B) > 200:
            o["labA"], o["labB"] = [[round(float(v), 1) for v in np.median(X, 0)] for X in (A, B)]
            o["L"] = [[round(float(v), 1) for v in np.percentile(X[:, 0], (5, 25, 50, 75, 95))] for X in (A, B)]
    # network features at the same place
    fa, fb = hp["f"], hq["f"]
    k = fa.shape[-1]
    yy, xx = np.mgrid[:k, :k]
    mk = np.asarray(Image.fromarray(b.astype(np.float32)).resize((k, k), Image.BOX)) > 0.6
    c = (k - 1) / 2
    X = np.clip(np.round((xx - c - dx * k) / s + c), 0, k - 1).astype(int)
    Y = np.clip(np.round((yy - c - dy * k) / s + c), 0, k - 1).astype(int)
    if mk.sum() > 30:
        va = fa[:, yy[mk], xx[mk]]
        best = np.full(va.shape[1], -1.0)
        for oy in (-2, -1, 0, 1, 2):
            for ox in (-2, -1, 0, 1, 2):
                best = np.maximum(best, (va * fb[:, np.clip(Y[mk] + oy, 0, k - 1), np.clip(X[mk] + ox, 0, k - 1)]).sum(0))
        o["sim"] = float(best.mean())
        o["sim10"] = float(np.percentile(best, 10))
        ga, gb = fa[:, mk].mean(1), fb[:, Y[mk], X[mk]].mean(1)
        o["simg"] = float((ga * gb).sum() / max(1e-6, np.linalg.norm(ga) * np.linalg.norm(gb)))
    return o


def _slices(A, B, n=24):
    """How far apart are two heaps of colours (Lab), no matter where they are on the head? Mean distance after sorting along many directions."""
    r = np.random.default_rng(0).normal(0, 1, (n, 3))
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    q = np.linspace(0.02, 0.98, 60)
    return float(np.mean([np.abs(np.quantile(A @ d, q) - np.quantile(B @ d, q)).mean() for d in r]) * math.sqrt(3))


def compare_front(hp, hq, ph, pq):
    """compare() for a head that was turned to the front: nothing lies at the same place any more. Colours are compared as amounts, the rest as counts."""
    n = 288
    un = lambda l: np.any([m for m, _ in l], 0) if l else np.zeros((n, n), bool)
    o = {"head_iou": 0.0, "al": [1.0, 0.0, 0.0], "ear_iou": None, "ear_in": None, "ear_out": 0.0, "turned": True}
    o["ear"], o["eye"] = [len(hp["ear"]), len(hq["ear"])], [len(hp["eye"]), len(hq["eye"])]
    o["tongue"], o["open"], o["tag"], o["collar"] = [[round(hp[k], 2), round(hq[k], 2)] for k in ("tongue", "open", "tag", "collar")]
    la, lb = [_lab(np.stack([np.asarray(Image.fromarray(x[..., c].astype(np.float32)).resize((n, n), Image.BOX)) for c in range(3)], -1)) for x in (ph, pq)]
    A, B = [l[(h["hm"] | un(h["ear"])) & h["fg"] & ~features(h)] for l, h in ((la, hp), (lb, hq))]
    if len(A) > 300 and len(B) > 300:
        a, b = np.median(A, 0), np.median(B, 0)
        o["shift"] = [round(float(v), 1) for v in b - a]
        o["labA"], o["labB"] = [[round(float(v), 1) for v in x] for x in (a, b)]
        o["L"] = [[round(float(v), 1) for v in np.percentile(X[:, 0], (5, 25, 50, 75, 95))] for X in (A, B)]
        o["dE"] = _slices(A, B)
        flat = np.array([0.0, 1.0, 1.0])
        o["dAB"] = _slices(A * flat, B * flat) * 1.2
        o["dRest"] = _slices(A - A.mean(0), B - B.mean(0))
        o["chroma"] = [round(float(np.hypot(X[:, 1], X[:, 2]).mean()), 1) for X in (A, B)]
        o["hue"] = round(math.degrees(math.atan2(b[2], b[1])), 1)
    k = hp["f"].shape[-1]
    v = []
    for h in (hp, hq):
        m = np.asarray(Image.fromarray(h["hm"].astype(np.float32)).resize((k, k), Image.BOX)) > 0.6
        x = h["f"][:, m].mean(1) if m.sum() > 20 else h["f"].reshape(h["f"].shape[0], -1).mean(1)
        v.append(x / max(1e-6, float(np.linalg.norm(x))))
    o["simg"] = float((v[0] * v[1]).sum())
    return o


def facing(h):
    """Does this head look at us? From the two eyes and the nose. -> {"side": 0 = straight at us, 1 = the nose is under one of the eyes, "roll": degrees, "eyes"}"""
    c = lambda m: np.array(ndi.center_of_mass(m))[::-1]
    e = sorted([c(m) for m, _ in h["eye"][:2]], key=lambda p: p[0])
    o = {"eyes": len(e), "side": None, "roll": None, "span": None}
    if len(e) == 2:
        d = e[1] - e[0]
        r = max(1.0, float(np.hypot(*d)))
        o["span"] = r / h["fg"].shape[0]  # as a share of the close-up
        o["roll"] = round(math.degrees(math.atan2(d[1], d[0])), 1)
        if h["nose"]:
            p = c(h["nose"][0][0]) - (e[0] + e[1]) / 2
            o["side"] = round(float(abs(p @ d) / r / (r / 2)), 2)
    return o


def whole(sam, I, a, want=None):
    """The whole painting: animals, heads, things, how it sits on the canvas. a = its matte, want: where the head was on the painter's picture"""
    r = sam(I, WHOLE, thr=0.3, top=8)
    h, w = a.shape
    body = np.asarray(Image.fromarray(a.astype(np.float32)).resize((288, 288), Image.BOX)) > 0.5
    o = {"sp": {n: round(_best(r, n), 2) for n in ANI}}
    al = []
    for n in ANI:
        for m, s in _parts(r, n, 0.5):
            if all((m & x).sum() < 0.5 * min(m.sum(), x.sum()) for x, _ in al):
                al.append((m, s))
    hd = []
    for n in ("head", "animal head"):
        for m, s in _parts(r, n, 0.5):
            if m.sum() > 300 and all((m & x).sum() < 0.5 * min(m.sum(), x.sum()) for x, _ in hd):
                hd.append((m, s))
    o["animals"], o["heads"] = len(al), len(hd)
    o["things"] = {n: round(_best(r, n), 2) for n in WHOLE[len(ANI) + 2 :] if _best(r, n) > 0.3}
    b = None
    if not hd:
        hd = [(m, s) for n in ("head", "animal head") for m, s in _parts(r, n, 0.3) if m.sum() > 300][:1]
        o["heads"] = len(hd)  # a small animal with a short neck: a weaker answer will do
    if not hd and al and want is not None:  # dark or shaggy fur, the head is one with the body: it is where it was on the photo
        yy, xx = np.mgrid[:288, :288]
        x0, y0, x1, y1 = [v / (w if i % 2 == 0 else h) * 288 for i, v in enumerate(want)]
        m = body & ((((xx - (x0 + x1) / 2) / max(1, (x1 - x0) / 2)) ** 4 + ((yy - (y0 + y1) / 2) / max(1, (y1 - y0) / 2)) ** 4) < 1)
        o["guess"] = True
        if m.sum() > 300:
            hd = [(m, 0.5)]
    if hd:
        m = o["mask"] = max(hd, key=lambda t: t[1] * math.sqrt(t[0].sum()))[0]
        ys, xs = np.nonzero(m)
        b = [xs.min() / 288 * w, ys.min() / 288 * h, (xs.max() + 1) / 288 * w, (ys.max() + 1) / 288 * h]
    bt = (a[int(0.985 * h) :] > 0.5).mean(0) > 0.5
    ys = np.nonzero((a > 0.5).sum(1) > 3)[0]
    o["bottom"] = float(bt.mean())
    o["top"] = float(ys.min() / h) if len(ys) else 1.0
    o["sides"] = [float((a[:, :3] > 0.5).any(1).mean()), float((a[:, -3:] > 0.5).any(1).mean())]
    o["low"] = float(body[-40:].mean())
    if b:
        o["hb"] = [round(v, 1) for v in b]
        o["bot_w"] = float(bt.sum() / max(1.0, b[2] - b[0]))
        o["hsize"] = (b[3] - b[1]) / h
        o["htop"] = b[1] / h
        o["hx"] = [b[0] / w, b[2] / w]
    return o, b


def partly(edge):
    """Is a part of the head with its ears missing on the photo?"""
    return any(e in ("top", "left", "right", "cover") for e in edge or [])


def lying(hp):
    """A cat's head by its two ears (else by nose and open mouth): degrees from upright, clockwise; None when it is not clear or less than 50."""
    cen = lambda m: np.array(ndi.center_of_mass(m))[::-1]
    hm = hp["hm"]
    hs = math.sqrt(max(1, hm.sum()))
    v = None
    E = [cen(m) for m, _ in sorted(hp["ear"], key=lambda t: -t[1] * math.sqrt(t[0].sum()))[:2]]
    if len(E) == 2 and np.linalg.norm(E[1] - E[0]) > 0.35 * hs:
        d = E[1] - E[0]
        v = np.array([d[1], -d[0]])
        v = v if v @ ((E[0] + E[1]) / 2 - cen(hm)) > 0 else -v
    elif hp["nose"]:
        mo = max(
            [
                (a * p, (q > 0).sum(), i)
                for i, (n, a, p, q) in enumerate(zip(hp["r"]["noun"], hp["r"]["score"], hp["r"]["pres"], hp["r"]["masks"]))
                if n in ("open mouth", "tongue") and a * p > 0.6 and (q > 0).sum() > 0.02 * hs * hs
            ],
            default=None,
        )
        if mo:
            d = cen(max(hp["nose"], key=lambda t: t[1])[0]) - cen(hp["r"]["masks"][mo[2]] > 0)
            v = d if np.linalg.norm(d) > 0.12 * hs else None
    if v is None:
        return None
    a = math.degrees(math.atan2(v[0], -v[1]))
    return a if abs(a) > (50 if len(E) == 2 else 65) else None


def still_cut(a, b, edge, turn, frac=0.36):
    """The photo's border cut the head off: is that straight line still in the painted outline? turn: (cos, sin) of the levelling."""
    e = [x for x in edge or [] if x in ("top", "left", "right")]
    if not b or not e:
        return None
    m = a > 0.5
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    hw = max(16, x1 - x0)
    g = hw // 12
    s = m[max(0, y0 - g) : y1, max(0, x0 - g) : x1 + g]
    c, n = turn
    for d in {(c, n) if q == "top" else (-n, c) for q in e}:
        for q, t in ((s, d[1] / (d[0] or 1e-6)), (s.T, d[0] / (d[1] or 1e-6)), (s[:, ::-1].T, -d[0] / (d[1] or 1e-6))):
            if abs(t) > 1.5:
                continue
            f = np.where(q.any(0), q.argmax(0), -1).astype(float)
            L = int(frac * (hw if q is s else min(hw, 1.1 * (y1 - y0))))
            x = np.arange(L)
            for i in range(0, len(f) - L, max(1, L // 14)):
                y = f[i : i + L]
                if (y < 0).any():
                    continue
                p = np.polyfit(x, y, 1)
                if abs(p[0] - t) < 0.07 and np.percentile(np.abs(y - np.polyval(p, x)), 95) < 0.006 * hw:
                    return "cut"
    return "tip" if "top" in e and flat_tip(m, (x0, y0, x1, y1), turn) else None


def front_ear(P, Q):
    """A head seen from the side has its ears behind the eye: was a second one painted above the muzzle?"""
    x = lambda E: ndi.center_of_mass(max(E, key=lambda t: t[1])[0])[1]
    span = lambda h: (lambda v: (v.min(), v.max()))(np.nonzero(h["hm"].any(0))[0])
    if (
        len(P["ear"]) != 1
        or len(Q["ear"]) < 2
        or not P["nose"]
        or not Q["nose"]
        or len(P["eye"]) > 1
        or len(Q["eye"]) > 1
        or not P["hm"].any()
        or not Q["hm"].any()
    ):
        return False
    a, b = span(P)
    n = x(P["nose"])
    if abs(n - (a + b) / 2) < 0.33 * (b - a):
        return False
    a, b = span(Q)
    n = x(Q["nose"])
    return min(abs(ndi.center_of_mass(m)[1] - n) for m, _ in Q["ear"][:3]) < 0.33 * (b - a)


def flat_tip(m, b, turn, frac=0.09):
    """An ear whose tip lies outside the photo: does it still end in a short straight line? (the outline must fall off on both sides of it)"""
    x0, y0, x1, y1 = b
    hw = max(16, x1 - x0)
    g = hw // 12
    t = turn[1] / (turn[0] or 1e-6)
    if abs(t) > 1.2:
        return False
    s = m[max(0, y0 - g) : int(y0 + 0.6 * (y1 - y0)), max(0, x0 - g) : x1 + g]
    none = 10.0 * hw
    f = np.where(s.any(0), s.argmax(0), none).astype(float)
    L = max(8, int(frac * hw))
    k = max(4, int(0.09 * hw))
    x = np.arange(L)
    for i in range(1, len(f) - L - 1):
        y = f[i : i + L]
        if y.max() >= none:
            continue
        p = np.polyfit(x, y, 1)
        if abs(p[0] - t) > 0.10 or np.abs(y - np.polyval(p, x)).max() > 0.004 * hw:
            continue
        l, r = [f[u:v] - np.polyval(p, np.arange(u, v) - i) for u, v in ((max(0, i - k), i), (i + L, min(len(f), i + L + k)))]
        if len(l) and len(r) and l.max() > 0.05 * hw and r.max() > 0.05 * hw:
            return True
    return False


WORN = ["collar", "harness", "leash", "bandana", "bow tie", "clothes", "hat", "muzzle", "glasses", "tag"]


def paler(A, B):
    """Is the painted fur only a less colourful version of the photo's? (a photo in warm light, painted as in daylight)"""
    if not A or not B:
        return False
    a, b = np.array(A[1:]), np.array(B[1:])
    return bool(8 <= np.hypot(*b) < np.hypot(*a) and min(np.hypot(*(b - t * a)) for t in np.linspace(0.25, 1, 16)) < 6)


SIDE, ROLL = 0.75, 22.0  # a slight turn or tilt is welcome, more is not a portrait from the front


def faults(fa, w, m, noise, qe=None, qr=None, group=False, was=None, ql=None, lighter=17, view=None, rough=14):
    """fa: facts of the pet (words), w: whole(), m: compare() or None, qe / qr: narrow answers about the painted eyes and ears.
    -> [(name, weight, words for the next try)], heaviest first"""
    o = []
    sp = fa["species"]
    add = lambda n, g, h="": o.append((n, g, h))
    four = sp in ("dog", "cat", "rabbit", "horse")
    if not (w["heads"] or w.get("guess")) or m is None:
        return [("no head", 10, "")]
    if w["animals"] > 1 or w["heads"] > 1:
        add("two animals", 8, "There is exactly one animal.")
    own = w["sp"].get(sp)
    oth = max([v for n, v in w["sp"].items() if n not in (sp, "animal")] or [0])
    wo = was.get(sp, 0.0) if was else 1.0
    wx = max([v for n, v in (was or {}).items() if n not in (sp, "animal")] or [0])  # the same scores on the photo: a bald cat puzzles SAM there, too
    if (
        own is not None
        and wo >= 0.6
        and (own < min(0.5, wo - 0.25) or oth > own + max(0.08, wx - wo + 0.15, 0.35 if wx > 0.6 else 0))
        and (m.get("sim") or 0) < 0.84
    ):
        add("species", 9, "It is a real %s." % sp)
    ne, i = m["ear"][1], m.get("ear_iou")
    out = m.get("ear_out") or 0.0
    new = m["ear"][0] >= 2 and out > 0.8
    if ne >= 4 or ne == 3 and (new or m["ear"][0] < 3 and (i or 0) < 0.6):
        add("extra ears", 8 if ne > 3 else 5, "It has exactly two ears.")
    elif ne == 3 and (i or 0) < 0.8:
        add("third ear", 2.5 if out > 0.5 else 1.5, "It has exactly two ears.")
    if m.get("front"):
        add("ear in front", 4, "The head is seen from the side: only one ear is visible, behind the eye.")
    if four and i is not None and i < 0.30 and m["head_iou"] < 0.85 and (m.get("ear_in") or 0) < 0.6:
        add("ears moved", 3)
    v = m.get("facing")
    if v and four and fa.get("eyes") not in ("closed", "covered"):
        look = "The head is turned straight to the viewer and held level: both eyes, both ears and the nose are visible, the nose is exactly between the eyes."
        if v["eyes"] < 2 and sp != "rabbit" or (v["side"] or 0) > SIDE or abs(v["roll"] or 0) > ROLL or view in ("left", "right", "side", "down"):
            add("not front", 5 if view in ("left", "right", "side", "down") or (v["side"] or 0) > 1 or v["eyes"] < 2 else 3, look)
    if v and sp == "cat" and ne < 2:
        add("one ear", 2.5, "The head has two complete ears, both are visible.")
    if w.get("cut"):
        add(
            "cut edge",
            4,
            (
                "The head is complete: the whole top of the head and both ears are inside the picture, nothing is cut off."
                if w["cut"] == "cut"
                else "Both ears are complete, with whole tips, nothing is cut off."
            ),
        )
    if sp in ("dog", "cat", "rabbit") and m["ear"][0] >= 2 and ne < 2 and i is not None:
        add("ear lost", 2.5, "Both ears are visible.")
    elif ne < 2 and m["eye"][0] >= 2 and m["eye"][1] >= 2 and i is not None and (sp == "cat" or fa.get("ears") == "upright"):
        add("one ear", 2.5, "The head has two complete ears, both are visible.")
    if (
        fa.get("ears")
        and qr
        and qr != "hidden"
        and {fa["ears"], qr} in ({"hanging", "upright"}, {"folded", "upright"})
        and sp != "cat"
        and not (fa["ears"] == "folded" and (i or 0) > 0.5)
    ):
        add("ear shape", 4, {"hanging": "The ears hang down.", "upright": "The ears stand up.", "folded": "The ears are folded over."}[fa["ears"]])
    (ta, tb), (oa, ob), told = m["tongue"], m["open"], fa.get("told") or {}
    if told.get("mouth"):  # the user's own words say how it has to look, not the photo
        ta = oa = float(told["mouth"] == "tongue")
    shut = "The mouth is closed, no tongue is visible."
    if sp not in ("bird",):
        if ta < 0.6 and tb > 0.8 and oa < 0.72:
            add("tongue added", 7, shut)
        elif oa < 0.35 and ob > 0.8 and tb > 0.3:
            add("mouth opened", 5, shut)
        elif "tongue" in (fa.get("mouth"), told.get("mouth")) and ta > 0.85 and tb < 0.35:
            add("tongue lost", 4, "The mouth is open and the pink tongue is visible.")
    if fa.get("eyes") == "open" and qe == "closed":
        add("eyes shut", 6, "Both eyes are open.")
    if "closed" in (fa.get("eyes"), told.get("eyes")) and qe == "open":
        add("eyes opened", 4, "Both eyes are closed, asleep.")
    if fa.get("eyes") == "covered" and qe == "open":
        add("eyes uncovered", 1.5, "The long fur covers the eyes.")
    if m.get("eye_d") is not None and m["eye_d"] > 0.24:
        add("eyes moved", 2)
    worn = [(v, n) for n, v in w["things"].items() if n in WORN and v >= 0.6]
    if "muzzle" in [n for _, n in worn] and w["things"].get("strap", 0) < 0.3:
        worn = [t for t in worn if t[1] != "muzzle"]  # SAM also calls a dog's snout "muzzle"
    if fa.get("held") and w["things"].get("toy", 0) >= 0.6:
        worn.append((w["things"]["toy"], "toy"))
    if worn:
        add("object: " + max(worn)[1], 5, "No %s." % max(worn)[1])
    if w["things"].get("text", 0) >= 0.5:
        add("text", 5, "No signature, no letters.")
    if w["things"].get("paw", 0) >= 0.7:
        add(
            "paw", 1.5 if w.get("foot") else 3 if group or w.get("bot_w", 1) < 1.7 else 5, "No paws, no legs."
        )  # "foot": the part with the paws is cut off
    if w["htop"] < 0.012 or w["top"] < 0.004 or w["hx"][0] < 0.004 or w["hx"][1] > 0.996:
        add("head cut", 4, "The whole head with both ears is inside the picture, with empty space above it.")
    if w.get("foot") and w["foot"][2] > 0.02:
        add(
            "short body",
            round(min(2.4, 8 * w["foot"][2]), 2),
            "The neck, the chest and the shoulders continue down to the bottom edge of the picture.",
        )  # it is enlarged, but a complete one is better
    if w["bot_w"] < 0.6 and not w.get("foot"):
        add(
            "no chest",
            5 if not group or w["bot_w"] < 0.4 else 2,
            "The neck, the chest and the shoulders continue down to the bottom edge of the picture.",
        )
    if not group and w["bot_w"] > 1.75:
        add("too wide", 3, "Only the head and the chest of one animal.")
    if noise > rough:
        add("background", 4)
    if m.get("shift"):
        L = m["shift"][0]
        lt, lb = m.get("light"), m.get("labB")
        lb = [m["L"][1][3] + 3] if lt and lt[3] and m.get("L") else lb
        if (L > lighter or L < -15) and not (lt and lb and lt[0] - 4 <= lb[0] <= lt[1] + 4):
            add(
                "lighter" if L > 0 else "darker",
                3 if L > lighter + 13 or L < -26 else 1,
                "The fur is exactly as %s as in the photo." % ("dark" if L > 0 else "light"),
            )  # smaller ones: finish.tone()
        A = m.get("labA")
        pale = A is not None and A[0] > 60 and math.hypot(A[1], A[2]) < 11  # on white fur a yellow cast shows most
        if pale and m["shift"][2] > 11:
            add("colour", 3, "The fur is white, not cream and not golden.")
        elif m["dAB"] > 13:
            add("colour", 3 if m["dAB"] > 16 and not paler(A, m.get("labB")) else 1, "The fur colours are exactly those of the photo.")
    if m.get("sim") is not None and m["sim"] < 0.655:
        add("unlike", 2)
    if (m.get("body") or 0) > 26:
        add("body colour", 2.5, "The neck, the chest and the shoulders have no other colour than that.")
    ea, eb = m.get("ears") or (None, None)
    if dark_ears(ea) and eb and eb[1] > max(40, ea[1] + 17) and eb[0] - eb[1] < 0.35 * (ea[0] - ea[1]):
        add("ear colour", 2.5, "Both ears are %s." % ea[2])
    if ql:
        add("differs: " + ql[0], 2.5, ql[1])  # what the reader said when it saw photo and painting side by side
    return sorted(o, key=lambda t: -t[1])


IDLE = r"mouth[- ]?lines?|whiskers?|mane|neck|chest|body|shoulders?|background|brush\w*|styles?|textures?|expression|lighting|shading|(?:mouth|nose|tongue|teeth) colou?rs?(?: (?:is|are)\b.*)?"  # painted differently on purpose, or no matter
SEEN = r"\bears?\b|eyes?\b|mouth|tongue|teeth|fur\b|coat|colou?r|marking|white|black|brown|\btan\b|gr[ea]y|orange|yellow|cream|golden|patch|stripe|spot|blaze|muzzle|snout|cheek|chin\b|forehead|face|facial|nose|head|breed|animal|species|\b(?:dog|cat|rabbit|pig|hamster|horse|bird)s?\b"


def likeness(t, fa=None, part=False):
    """The reader's answer to the likeness question -> None (a good likeness) or (what differs, words for the next try). fa: facts two readings of the photo agreed on;
    part: the photo shows only a part of the head."""
    t = " ".join((t or "").strip().split("\n")[0].split()).strip(" \"'*.")
    l = t.lower()
    fa = fa or {}
    e, m = fa.get("eyes"), fa.get("mouth")
    a = re.search(
        r"collar|harness|leash|\bhat\b|\bbow\b|ribbon|headband|bandana|cloth(?:es|ing)\b|costume|sweater|shirt|jacket|\btoy\b|\btag\b|scarf|glasses|\bball\b|\bstick\b|\bbone\b",
        l,
    )
    if a:
        return (
            (t, "No %s." % a.group(0))
            if re.search(r"painting (?:still )?(?:has|shows|adds|wears)\b", l) and not re.search(r"missing|lack|without|no longer|\bnot?\b", l)
            else None
        )  # taken off on purpose
    if (
        re.search(r"\beyes?\b", l)
        and not re.search(r"clos|shut|open|missing|one eye|extra", l)
        or re.search(r"\b(nose|mouth|nostrils?|lips?)\b", l)
        and not re.search(r"open|clos|tongue|teeth|white|black mask|missing", l)
        or re.search(r"expression|smil|proportion|shape of (the )?(head|face|muzzle)|angle|tilt|pose", l)
    ):
        return None  # eye and nose colours are measured elsewhere, the rest is the painter's hand
    if not t or l.startswith("same") or len(t.split()) < 3 or part and re.search(r"\bears?\b", l):
        return None
    if not re.search(SEEN, re.sub(IDLE, " ", re.sub(r"\b(the )?(painting|photo|picture|image)\b", " ", l))):
        return None
    if re.search(r"\beyes?\b", l) and re.search(r"clos|shut", l):
        return None if e == "closed" else (t, "Both eyes are open.")
    if re.search(r"\beyes?\b", l) and re.search(r"\bopen", l):
        return None if e == "open" else (t, "Both eyes are closed, asleep.")
    if re.search(r"mouth", l) and re.search(r"clos|shut", l):
        return (
            (t, "The mouth is open, as in the photo.") if m in ("open", "tongue") else None
        )  # only when SAM saw it, too: a tag under the chin looks like a tongue
    if re.search(r"mouth|tongue|teeth", l) and re.search(r"open|tongue|teeth", l) and m != "tongue":
        return None if m == "open" else (t, "The mouth is closed, as in the photo.")
    q = re.search(r"\b(?:missing|lacks?|lacking|without|no longer has|does not have|lost)\s+(?:the |an? |its |some )?(.{4,60})$", l)
    x = re.search(r"^(?:the )?painting (?:has|shows|adds)(?: an?| some)?(?: extra| added| additional)? (.{4,60})$", l)
    mk = r"white|black|brown|tan\b|gr[ea]y|orange|cream|ginger|patch|stripe|spot|blaze|bib|mask|marking"
    if q and re.search(mk, q.group(1)):
        return t, "It has %s, as in the photo." % q.group(1)
    if x and re.search(mk, x.group(1)) and not re.search(r"more|much|less|darker|lighter|different|no\b", x.group(1)):
        return t, "It has no %s." % x.group(1)
    if re.search(r"darker|lighter|brighter|paler", l) and re.search(r"fur|coat|colou?r|marking", l):
        return t, "The fur is %s, exactly as in the photo." % ("lighter" if "darker" in l else "darker")
    for k, h in (
        ("ear", "Both ears have exactly the shape and position of the photo."),
        ("eye", "The eyes are exactly those of the photo."),
        ("mouth|tongue|teeth", "The mouth is exactly as in the photo."),
        (
            "fur|coat|colou?r|marking|white|black|brown|tan|grey|patch|stripe|muzzle|cheek",
            "The fur colours and every marking are exactly those of the photo.",
        ),
    ):
        if re.search(k, l):
            return t, h
    return t, "The face is exactly that of the photo."


def score(fl, m):
    """Lower is better."""
    if not m:
        return 99.0
    g = lambda k, d: d if m.get(k) is None else m[k]
    if m.get("turned"):
        v = m.get("facing") or {}
        return (
            sum(1.2 if f[0].startswith("differs") else f[1] for f in fl)
            + 0.15 * g("rest", 10)
            + 8 * (0.95 - g("simg", 0.8))
            + g("dE", 15) / 10
            + 0.8 * min(1.5, v.get("side") or 0)
            + abs(v.get("roll") or 0) / 25
        )
    return (
        sum(1.2 if f[0].startswith("differs") else f[1] for f in fl)
        + 0.22 * g("rest", 10)
        + 6 * (0.85 - g("sim", 0.7))
        + 1.5 * (1 - g("ear_iou", 0.5))
        + 1.5 * (1 - g("head_iou", 0.7))
        + g("dE", 15) / 15
        + 0.07 * max(0.0, g("body", 0) - 10)
    )
