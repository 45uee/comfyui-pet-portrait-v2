"""match : the painter decides on the brushstrokes, the photo on the colours. Every patch of painted fur gets the mean colour that the same patch has on the photo,
and strokes may not be much more colourful than the fur there. The two heads are laid over each other by the features of SAM's image encoder; the body follows the
head and takes its colours from the reference picture (the pet's own body colours). The nose keeps its drawing and gets the colour of the photo, the eyes stay as painted.
"""

import math, re
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from . import check as K
from .finish import _to_lab, _to_rgb

N = 288
KL = 0.85
_rs = lambda x, n, how=Image.BOX: np.asarray(Image.fromarray(x.astype(np.float32)).resize((n, n) if np.isscalar(n) else n, how), np.float32)
_un = lambda l: np.any([m for m, _ in l], 0) if l else np.zeros((N, N), bool)


def flow(P, Q, al, hm):
    """For every place of the painted head close-up: where is it on the photo's? P, Q: head facts, al: (scale, dx, dy) of check.compare(), hm: painted head (288, bool)
    -> (y, x) maps (288x288, in pixels of the 288 grid), share of good matches"""
    fa, fb = P["f"], Q["f"]
    k = fa.shape[-1]
    c = (k - 1) / 2
    s, dx, dy = al
    yy, xx = np.mgrid[:k, :k].astype(np.float32)
    bx, by = c + s * (xx - c) + dx * k, c + s * (yy - c) + dy * k
    w0 = _rs(ndi.binary_dilation(hm, iterations=6), k)
    ux, uy = np.zeros((k, k), np.float32), np.zeros((k, k), np.float32)
    good = 0.0
    for R, sg in ((5, 3.0), (3, 1.8)):
        S = np.full((2 * R + 1, 2 * R + 1, k, k), -1.0, np.float32)
        cx, cy = np.round(bx + ux).astype(int), np.round(by + uy).astype(int)
        for j in range(-R, R + 1):
            for i in range(-R, R + 1):
                X, Y = cx + i, cy + j
                ok = (X >= 0) & (X < k) & (Y >= 0) & (Y < k)
                S[j + R, i + R] = np.where(ok, (fb * fa[:, Y.clip(0, k - 1), X.clip(0, k - 1)]).sum(0), -1)
        S = ndi.uniform_filter(S, (1, 1, 3, 3))
        m = S.reshape(-1, k, k).max(0)
        e = np.exp((S - m) / 0.03)
        e /= e.sum((0, 1))
        r = np.arange(-R, R + 1, dtype=np.float32)
        ix, iy = (e * r[None, :, None, None]).sum((0, 1)), (e * r[:, None, None, None]).sum((0, 1))
        sp = np.sqrt((e * ((r[None, :, None, None] - ix) ** 2 + (r[:, None, None, None] - iy) ** 2)).sum((0, 1)))
        cf = w0 * np.clip((m - 0.45) / 0.25, 0, 1) * np.clip(1.6 - sp / (0.5 * R), 0.02, 1)
        g = lambda v: ndi.gaussian_filter(v * cf, sg) / (ndi.gaussian_filter(cf, sg) + 1e-3)
        ux, uy = g(cx + ix - bx), g(cy + iy - by)
        good = float((cf > 0.3)[w0 > 0.5].mean()) if (w0 > 0.5).any() else 0.0
    up = lambda v: _rs(v, N, Image.BILINEAR)
    z = N / k
    o = np.mgrid[:N, :N].astype(np.float32)
    C = (N - 1) / 2
    return C + s * (o[0] - C) + dy * N + z * up(uy), C + s * (o[1] - C) + dx * N + z * up(ux), good


def natural(l, lo=25, hi=92):
    """Colours that fur can have: orange to yellow of any strength, everything else (green, blue, purple casts of the light) only faintly."""
    c = np.hypot(l[..., 1], l[..., 2])
    h = np.degrees(np.arctan2(l[..., 2], l[..., 1]))
    off = np.maximum(np.maximum(lo - h, h - hi), 0)
    t = np.clip(off / 25, 0, 1)
    lim = 60 * (1 - t) ** 2 + 5.0
    k = np.minimum(1.0, lim / np.maximum(c, 1e-3))
    o = l.copy()
    o[..., 1] *= k
    o[..., 2] *= k
    return o


def warm(l):
    """Eyes, nose, lips and tongue without the painter's blue: brown, green, pink and red stay."""
    c = np.hypot(l[..., 1], l[..., 2])
    h = np.degrees(np.arctan2(l[..., 2], l[..., 1]))
    t = np.where(h < 0, np.clip((-14 - h) / 16, 0, 1), np.clip((h - 145) / 20, 0, 1))
    k = np.minimum(1.0, (60 * (1 - t) ** 2 + 3.5) / np.maximum(c, 1e-3))
    o = l.copy()
    o[..., 1] *= k
    o[..., 2] *= k
    return o


def lamp(rgb):
    """Is the whole photo in warm light? Then a white pet looks cream on it."""
    s = _to_lab(np.asarray(Image.fromarray(np.asarray(rgb, np.uint8)).resize((200, 200), Image.BOX), np.float32).reshape(-1, 3))
    a, b = np.median(s[s[:, 0] >= np.percentile(s[:, 0], 90)], 0)[1:]
    a2, b2 = np.median(s, 0)[1:]
    return bool(a > 1 and b > 14 or a2 > 3 and b2 > 18)


def transport(A, B, pa, pb, n=900, eps=60.0, rho=500.0, xy=22.0):
    """The two heads cannot be laid over each other: which colour of the photo's fur (A, Lab) belongs to every painted colour (B)? Similar colours at similar places in
    about the same amounts (unbalanced optimal transport). pa, pb: places 0..1 in the head's box -> colours for B"""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    ia, ib = [rng.choice(len(v), min(n, len(v)), replace=False) for v in (A, B)]
    sh = 0.7 * (np.median(A, 0) - np.median(B, 0))
    F = lambda l, p: np.concatenate([l * np.array([1.0, 1.6, 1.6]), xy * p], 1).astype(np.float64)
    x, y = F(A[ia], pa[ia]), F(B[ib] + sh, pb[ib])
    M = np.exp(-((x[:, None] - y[None]) ** 2).sum(-1) / eps) + 1e-300
    u, v = np.full(len(x), 1.0 / len(x)), np.full(len(y), 1.0 / len(y))
    a, b, g = u.copy(), v.copy(), rho / (rho + eps)
    for _ in range(120):
        u = (a / (M @ v + 1e-300)) ** g
        v = (b / (M.T @ u + 1e-300)) ** g
    P = u[:, None] * M * v[None]
    t = (P.T @ A[ia]) / np.maximum(P.sum(0), 1e-300)[:, None] - B[ib]
    d, j = cKDTree(y).query(F(B + sh, pb), k=min(12, len(y)))
    w = np.exp(-((d / 6.0) ** 2)) + 1e-6
    return B + (t[j] * w[..., None]).sum(1) / w.sum(1)[:, None]


def gamut(A, m0=5.0, wl=0.22, share=0.985):
    """The colours that the fur of this pet has on the photo (A: n x 3, Lab) -> a function that brings strokes of any other colour back to the nearest one of them. A
    white rabbit gets no tan patches, a grey cat no orange ones; within m0 of a real colour the painter is free."""
    lo, st, n = np.array([0.0, -60.0, -60.0]), np.array([5.0, 3.0, 3.0]), np.array([21, 41, 47])
    ix = np.clip(np.round((A - lo) / st), 0, n - 1).astype(int)
    H = np.zeros(n)
    np.add.at(H, tuple(ix.T), 1)
    H = ndi.gaussian_filter(H, (1.0, 0.7, 0.7))
    v = np.sort(H.ravel())[::-1]
    c = np.cumsum(v)
    keep = H >= v[min(len(v) - 1, int(np.searchsorted(c, share * c[-1])))]
    d, i = ndi.distance_transform_edt(~keep, sampling=(st[0] * wl, st[1], st[2]), return_indices=True)
    G = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1) * st + lo
    near = np.moveaxis(i, 0, -1) * st + lo
    k = np.where(d > m0, (m0 + 0.15 * (d - m0)) / np.maximum(d, 1e-3), 1.0)
    V = (near - G) * (1 - k[..., None])

    def f(l):
        q = np.moveaxis((l - lo) / st, -1, 0)
        return (l + np.stack([ndi.map_coordinates(V[..., c_], q, order=1, mode="nearest") for c_ in range(3)], -1)).astype(np.float32)

    return f


def _iris(pic, m, pale=False):
    """Mean colour of the coloured part of one eye (768 px close-up, soft mask 0..1) -> (Lab, share of the eye that has it), None for dark, tiny or glowing eyes"""
    on = m > 0.6
    if on.sum() < 120:
        return None
    l = _to_lab(pic[on].astype(np.float32)[None])[0]
    c = np.hypot(l[:, 1], l[:, 2])
    h = np.degrees(np.arctan2(l[:, 2], l[:, 1])) % 360
    k = (c > 9) & (l[:, 0] > 22) & (l[:, 0] < 84)
    if (k.sum() < 60 or k.mean() < 0.16) and pale:
        k = (c > 3) & (l[:, 0] > 26) & (l[:, 0] < 76)
        k = (
            k & (np.abs((h - (np.degrees(np.arctan2(np.median(l[k, 2]), np.median(l[k, 1]))) if k.any() else 0) + 180) % 360 - 180) < 40)
            if k.mean() > 0.4
            else k & False
        )  # a pale grey-green or grey-blue iris
    if k.sum() < 60 or k.mean() < 0.16:
        return None
    v = np.median(l[k], 0)
    hue = math.degrees(math.atan2(v[2], v[1])) % 360
    return None if hue < 38 or hue > 300 or (l[:, 0] > 92).mean() > 0.35 else (v, float(k.mean()))


ODD = r"\bone\b.*\b(?:one|other)\b|odd|differ"


def odd_eyes(P, hd, word):
    """'one yellow and one blue' -> which one is on which side of the photo: ("yellow", "blue"), or None"""
    c = list(
        dict.fromkeys(
            re.findall(
                r"blue|yellow|amber|orange|golden|copper|green|hazel|brown|black|dark",
                re.sub(r"\b(dark|golden)[- ](?=(blue|yellow|amber|orange|copper|green|hazel|brown)\b)", "", (word or "").lower()),
            )
        )
    )
    E = sorted([(ndi.center_of_mass(m)[1], m) for m, _ in P["eye"][:2] if m.any()], key=lambda t: t[0])
    if not re.search(ODD, word or "") or len(c) != 2 or "blue" not in c or len(E) != 2:
        return None
    up = lambda m: np.asarray(
        Image.fromarray(ndi.gaussian_filter(m.astype(np.float32), 0.6)).resize((hd.shape[1], hd.shape[0]), Image.BILINEAR), np.float32
    )
    A = [_iris(hd, up(m), True) for _, m in E]
    b = [bool(v) and 170 < math.degrees(math.atan2(v[0][2], v[0][1])) % 360 < 300 for v in A]
    o = next(x for x in c if x != "blue")
    return None if b[0] == b[1] else ("blue", o) if b[0] else (o, "blue")


def blue_eyes(P, hd, word):
    """The reader says "blue", and what can be measured does not contradict it"""
    if not re.fullmatch(r"(?:(?:light|pale|bright|icy|ice|sky|clear|deep)[- ])*blue(?: eyes)?", (word or "").lower().strip(" .")):
        return False
    up = lambda m: np.asarray(
        Image.fromarray(ndi.gaussian_filter(m.astype(np.float32), 0.6)).resize((hd.shape[1], hd.shape[0]), Image.BILINEAR), np.float32
    )
    v = [x for x in (_iris(hd, up(m), True) for m, _ in P["eye"][:2] if m.any()) if x]
    return bool(v) and all(170 < math.degrees(math.atan2(x[0][2], x[0][1])) % 360 < 300 for x in v)


def irises(l, box, P, Q, hd, cr, word="", most=0.9, pale=True):
    """The painted eyes get the hue of the pet's own irises. l: the painting in Lab, box: its head close-up; -> (new l, report)"""
    up = lambda m: np.asarray(
        Image.fromarray(ndi.gaussian_filter(m.astype(np.float32), 0.6)).resize((hd.shape[1], hd.shape[0]), Image.BILINEAR), np.float32
    )
    side = lambda E: sorted([(ndi.center_of_mass(m)[1], m) for m, _ in E[:2] if m.any()], key=lambda t: t[0])
    a, b = side(P["eye"]), side(Q["eye"])
    if not a or not b:
        return l, None
    A = [_iris(hd, up(m), pale) for _, m in a]
    B = [_iris(cr, up(m)) for _, m in b]
    hu = lambda v: math.degrees(math.atan2(v[0][2], v[0][1])) % 360
    blue = lambda v: 170 < hu(v) < 300
    odd = bool(re.search(ODD, word)) and "blue" in word
    A = [
        (
            None
            if v
            and not odd
            and (blue(v) != bool(re.search(r"blue|gr[ea]y|silver|white|cloud", word)) or not blue(v) and re.search("brown|black|dark", word))
            else v
        )
        for v in A
    ]  # blue is only believed when the reader saw it, too: a dark eye mirrors the sky
    if len(A) != len(B):
        g = max([v for v in A if v] or [None], key=lambda v: v[1] * math.hypot(*v[0][1:]) if v else 0)
        A = [None if odd else g] * len(B)  # one eye is seen on the photo, two are painted
    if len(B) == 2 and all(B) and blue(B[0]) != blue(B[1]) and not re.search(r"blue|gr[ea]y|odd|differ|\bone\b|white|cloud", word):
        i = 0 if blue(B[0]) else 1
        A[i] = A[i] or A[1 - i] or B[1 - i]  # one painted eye is blue, the other is not, and nobody saw that on the photo
    ok = [v for v in A if v]
    if not ok or not any(B):
        return l, None
    if len(ok) == 2 and abs((hu(ok[0]) - hu(ok[1]) + 180) % 360 - 180) < 45 or len(ok) == 1 and not odd:
        g = max(ok, key=lambda v: v[1] * math.hypot(*v[0][1:]))
        A = [g if len(ok) == 1 else ((ok[0][0] + ok[1][0]) / 2, g[1])] * len(A)  # one colour for both, unless they are clearly odd
    x0, y0, s = box
    H, W = l.shape[:2]
    k = 288 / s
    rep = []
    for (_, m), u, v in zip(b, A, B):
        if u is None or v is None:
            continue
        d = (hu(u) - hu(v) + 180) % 360 - 180
        cu, cv = math.hypot(*u[0][1:]), math.hypot(*v[0][1:])
        q = float(np.clip(cu / max(cv, 1e-3), 0.40, 1.5))
        dl = float(np.clip(u[0][0] - v[0][0], -14, 14)) * 0.5
        if abs(d) < 5 and 0.85 < q < 1.18:
            continue
        w = np.asarray(
            Image.fromarray(ndi.gaussian_filter(m.astype(np.float32), 0.8)).transform(
                (W, H), Image.AFFINE, (k, 0, -x0 * k, 0, k, -y0 * k), Image.BILINEAR
            ),
            np.float32,
        )
        c = np.hypot(l[..., 1], l[..., 2])
        hh = np.degrees(np.arctan2(l[..., 2], l[..., 1]))
        near = np.clip(1.6 - np.abs((hh - hu(v) + 180) % 360 - 180) / 45, 0, 1)
        w = most * np.clip(w * 1.4 - 0.2, 0, 1) * np.clip((c - 4) / 8, 0, 1) * near * np.clip((l[..., 0] - 12) / 14, 0, 1)
        t = math.radians(d)
        r = 1 + (q - 1) * 0.8
        na, nb = r * (l[..., 1] * math.cos(t) - l[..., 2] * math.sin(t)), r * (l[..., 1] * math.sin(t) + l[..., 2] * math.cos(t))
        l = l + np.stack([dl * w * np.clip(4 * l[..., 0] / 100 * (1 - l[..., 0] / 100), 0, 1), (na - l[..., 1]) * w, (nb - l[..., 2]) * w], -1)
        rep.append([round(hu(v)), round(hu(u)), round(cv), round(cu)])
    return l, rep or None


def _mean(x, w, sg):
    """Local mean of a picture under a soft mask."""
    n = ndi.gaussian_filter(w, sg) + 1e-4
    return np.stack([ndi.gaussian_filter(x[..., c] * w, sg) for c in range(3)], -1) / n[..., None], n


def _spread(x, m, w, sg, n):
    return np.sqrt(np.maximum(np.stack([ndi.gaussian_filter((x[..., c] - m[..., c]) ** 2 * w, sg) for c in range(3)], -1) / n[..., None], 0))


def _body(l, a, q, T, w, s, g, Dh, qh, f, box, kab, keep, st, ab, nat, wh, feat, head, rep):
    """The body when the reference is the photo: every patch moves to the colour that its place has there; where the photo shows no fur (outside of its edge, behind a
    toy) the same painted colour is changed as it was changed elsewhere on this pet. q: coarse painting, T: the photo at the same places, w: where that is the pet's fur.
    """
    H, W = a.shape
    h2, w2 = w.shape
    dn = lambda v, z: np.asarray(Image.fromarray(v.astype(np.float32)).resize(z, Image.BOX), np.float32)
    up = lambda v: np.asarray(Image.fromarray(v.astype(np.float32)).resize((W, H), Image.BILINEAR), np.float32)
    an = (dn(a, (w2, h2)) > 0.5).astype(np.float32)
    x0, y0, sb = box
    q2, nq = _mean(q, an, s)
    m2, n2 = _mean(T, w, s)
    qe, _ = _mean(q, np.maximum(w, 1e-6), s)
    sq = _spread(q, q2, an, s, nq)
    s2 = _spread(T, m2, w, s, n2)
    D = m2 - qe
    D[..., 0] = np.clip(D[..., 0] - keep, -34, 34)
    D[..., 1:] -= kab.astype(np.float32)
    sure = np.clip((n2 - 0.08) / 0.35, 0, 1)
    dl = m2[..., 0] - qe[..., 0]
    far = np.sqrt((0.8 * (dl - dl.clip(min(rep["gL"], keep), max(rep["gL"], keep)))) ** 2 + (((m2 - qe)[..., 1:] - kab) ** 2).sum(-1))
    sure = sure * np.clip((38 - far) / 18, 0, 1)  # another kind of fur: nothing to learn from this place
    z = 4
    h3, w3 = h2 // z, w2 // z
    lo = lambda v: np.stack([dn(v[..., c], (w3, h3)) for c in range(v.shape[-1])], -1) if v.ndim == 3 else dn(v, (w3, h3))
    Q3, D3, S3, A3 = lo(q2), lo(D), lo(sure), lo(an)
    yy, xx = np.mgrid[:h3, :w3]
    pos = np.stack([(xx + 0.5) * W / w3, (yy + 0.5) * H / h3], -1) / sb
    ev = (S3 > 0.6) & (A3 > 0.6)
    ih = np.argwhere(f)[:: max(1, int(f.sum()) // 500)]
    X = [qh[ih[:, 0], ih[:, 1]]]
    Y = [Dh[ih[:, 0], ih[:, 1]] * np.array([1 / 0.85, 1, 1], np.float32)]
    Z = [np.stack([x0 / sb + (ih[:, 1] + 0.5) / N, y0 / sb + (ih[:, 0] + 0.5) / N], -1)]
    G = [np.full(len(ih), 0.5 if ev.sum() > 60 else 1.0)]
    if ev.sum():
        X.append(Q3[ev])
        Y.append(D3[ev])
        Z.append(pos[ev])
        G.append(np.full(int(ev.sum()), 1.0))
    X, Y, Z, G = [np.concatenate(v).astype(np.float32) for v in (X, Y, Z, G)]
    near = lambda c, p: np.exp(-((c[:, None] - X[None]) ** 2 @ np.array([0.6, 1.0, 1.0], np.float32)) / (2 * 7.0**2)) * (
        0.12 + np.exp(-((p[:, None] - Z[None]) ** 2).sum(-1) / (2 * 0.45**2))
    )
    K0, G0 = near(X, Z), G
    for _ in range(3):
        v = K0 * G[None]
        G = G0 / (
            1 + (np.linalg.norm((Y - (v @ Y) / (v.sum(1) + 1e-6)[:, None]) * np.array([0.8, 1.0, 1.0], np.float32), axis=1) / 9.0) ** 2
        )  # most of the places decide
    t = A3 > 0.05
    c = Q3[t]
    p = pos[t]
    K_ = near(c, p) * G[None]
    r = np.zeros_like(D3)
    r[t] = (K_ @ Y) / (K_.sum(1) + 0.4)[:, None]
    odd = 1 / (1 + (np.linalg.norm((D3 - r) * np.array([0.8, 1.0, 1.0], np.float32), axis=-1) / 13.0) ** 4)
    sure = sure * np.asarray(Image.fromarray(odd.astype(np.float32)).resize((w2, h2), Image.BILINEAR), np.float32)
    R = np.stack([np.asarray(Image.fromarray(r[..., c].astype(np.float32)).resize((w2, h2), Image.BILINEAR), np.float32) for c in range(3)], -1)
    D = D * sure[..., None] + R * (1 - sure[..., None])
    h_, mD = rep["gL"] - keep, float((D[..., 0] * an).sum() / max(1.0, an.sum()))
    D *= np.array([0.62, 0.90, 0.90], np.float32)
    D[..., 0] += 0.30 * math.copysign(min(abs(h_), abs(mD)), mD) if h_ * mD > 0 else 0.0
    hs = np.hypot(s2[..., 1], s2[..., 2]) * sure + float(np.median(ab[0][f])) * (1 - sure)
    r2 = np.clip(1.25 * (np.maximum(0.7 * float(np.median(ab[0][f])), hs) + 1.5) / (np.hypot(sq[..., 1], sq[..., 2]) + 0.3), 0.25, 1.0)
    r3 = np.clip(1.35 * (np.maximum(float(np.median(st[..., 0][f])), s2[..., 0] * sure) + 3.0) / (sq[..., 0] + 0.5), 0.55, 1.0)
    wb = up(ndi.gaussian_filter((dn(a, (w2, h2)) > 0.3).astype(np.float32), 1.0)) * (1 - wh) * np.clip(a, 0, 1) * (1 - feat.clip(0, 1))
    wb = wb * (1 - 0.0 * head)
    rep["body"] = round(float(np.linalg.norm((m2 - qe)[w > 0.5], axis=1).mean()), 1) if (w > 0.5).any() else None
    rep["seen"] = round(float((sure * an).sum() / max(1.0, an.sum())), 2)
    return (
        np.stack(
            [up(D[..., 0]) + (up(r3) - 1) * (l[..., 0] - up(q2[..., 0]))]
            + [up(D[..., c]) + (up(r2) - 1) * (l[..., c] - up(q2[..., c])) for c in (1, 2)],
            -1,
        )
        * wb[..., None],
        wb,
    )


def colours(
    I,
    a,
    box,
    P,
    Q,
    hd,
    cr,
    al,
    ref,
    rbox,
    bg,
    sg=0.030,
    body=(0.45, 0.75),
    least=0.30,
    light=None,
    clean=False,
    cap=None,
    fur_=True,
    loose=False,
    own=None,
    eyes=None,
    grey=False,
    shut=False,
    asleep=False,
    warm_light=True,
    blue=("eye", "tongue"),
    turned=False,
):
    """I: painting, a: its matte, box: (x0, y0, side) of the painted head close-up `cr`; hd: the photo's close-up, ref: the reference picture the painter saw, rbox: the
    head close-up's box on it, bg: its background; own: the pet's own fur on it when the reference is the photo itself. -> (picture, report) or (I, None) when the two heads cannot be compared
    """
    feat_ = lambda h: K.features(h, not shut)  # shut: closed eyes are fur
    natural_ = natural if fur_ else lambda l: l  # feathers may be blue and green
    fur = lambda h: (h["hm"] | _un(h["ear"])) & h["fg"] & ~feat_(h)
    A, B = ndi.binary_erosion(fur(P), iterations=2), fur(Q)
    if A.sum() < 600 or B.sum() < 600:
        return I, None
    fy, fx, good = flow(P, Q, al, Q["hm"] | _un(Q["ear"])) if not loose else (None, None, 0.0)
    ph, p = _to_lab(K.small(hd)), _to_lab(K.small(cr))
    loose = good < least
    if loose:  # another view of the head: colours by likeness and rough place
        at = lambda m: (lambda i, b: np.stack([(i[1] - b[1]) / max(1, b[3] - b[1]), (i[0] - b[0]) / max(1, b[2] - b[0])], -1))(
            np.nonzero(m), (lambda i: (i[0].min(), i[1].min(), i[0].max(), i[1].max()))(np.nonzero(m))
        ) * (np.array([[0.0, 0.6]]) if turned else 1.0)  # turned to the front: left and right say nothing, up and down a little
        mp = None
        T = p.astype(np.float32).copy()
        T[B] = transport(natural_(ph[A]), p[B], at(A), at(B))
        w = B.astype(np.float32)
        f = B
    else:
        mp = lambda v, o=1: ndi.map_coordinates(v.astype(np.float32), [fy, fx], order=o, mode="nearest")
        T = np.stack([mp(ph[..., c]) for c in range(3)], -1)
        w = np.clip(mp(A) * 1.5 - 0.5, 0, 1) * B
        f = w > 0.5
    if f.sum() < 600:
        return I, None
    T = natural_(T)
    s = sg * N
    mt, nt = _mean(T, w, s)
    mq, nb = _mean(p, w, s)
    st, sq = _spread(T, mt, w, s, nt), _spread(p, mq, w, s, nb)
    D = mt - mq
    light = None if light and light[3] and light[0] < 70 else light
    z = T[..., 0] >= np.percentile(T[f][:, 0], 60) if light and light[3] else f
    a_, b_ = [
        np.concatenate([[np.percentile(v[f][:, 0], 80 if light and light[3] else 50)], np.median(v[f & z][:, 1:], 0)]) for v in (T, p)
    ]  # white with patches: the white says how light it is
    gL = float(a_[0] - b_[0])
    free = 6 + float(np.clip(0.6 * (26 - a_[0]), 0, 6))
    if light and light[0] >= 70 and not warm_light and math.hypot(*a_[1:]) > 0.2 * a_[0]:
        light, free = None, 13.0  # called cream or white, but clearly tan on a photo without lamp light
    lo, hi = (
        (min(a_[0] - 3, light[0]), max(a_[0] + 3, light[1] if light[0] >= 70 else min(light[1], a_[0] + free)))
        if light
        else (a_[0] - 7, a_[0] + free)
    )
    lo = max(lo, light[0] - 4) if light and light[0] >= 70 else lo
    keep = float(a_[0] - np.clip(b_[0], lo, hi))
    part = np.clip(mt[..., 0] / max(a_[0], 15.0), 0.15, 1.2)
    D[..., 0] = KL * (D[..., 0] - keep * part) + 0.8 * (1 - KL) * (gL - keep) * part
    # white, grey or black fur in warm light: the painter has seen the lamp
    pal = [natural_(ph[A])]
    kab = (a_[1:] - b_[1:]) * (0.85 if light and light[2] else 0.0) if math.hypot(*b_[1:]) < math.hypot(*a_[1:]) and a_[2] > 0 else np.zeros(2)
    D[..., 1:] -= kab.astype(np.float32) * part[..., None]
    r = np.ones_like(D)
    ab = np.hypot(st[..., 1], st[..., 2]), np.hypot(sq[..., 1], sq[..., 2])
    r[..., 0] = np.clip(1.25 * (st[..., 0] + 2.0) / (sq[..., 0] + 0.5), 0.42 if light and not light[3] else 0.60, 1.0)
    r[..., 1] = r[..., 2] = np.clip(1.15 * (ab[0] + 1.2) / (ab[1] + 0.3), 0.22, 1.0)
    soft = ndi.gaussian_filter(
        (ndi.binary_dilation(B, iterations=3) & (Q["hm"] | _un(Q["ear"])) & ~ndi.binary_erosion(feat_(Q), iterations=2)).astype(np.float32), 2.0
    ) * np.clip((nt - 0.10) / 0.25, 0, 1)
    e_ = np.minimum(np.arange(N), np.arange(N)[::-1]) / (0.09 * N)
    e_ = np.clip(np.minimum(e_[:, None], e_[None]), 0, 1).astype(np.float32)
    soft *= e_
    x0, y0, sb = box
    H, W = I.shape[:2]
    k = N / sb
    bk = lambda v: np.asarray(
        Image.fromarray(v.astype(np.float32)).transform((W, H), Image.AFFINE, (k, 0, -x0 * k, 0, k, -y0 * k), Image.BILINEAR), np.float32
    )
    l = _to_lab(I.astype(np.float32))
    C = np.zeros_like(l)
    wh = bk(soft) * np.clip(a, 0, 1)
    rep = {
        "good": round(good, 2),
        "loose": loose,
        "gL": round(gL, 1),
        "keep": [round(keep, 1), round(float(np.hypot(*kab)), 1)],
        "dE": round(float(np.linalg.norm((mt - mq)[f], axis=1).mean()), 1),
    }
    C = np.stack([bk(D[..., c]) + (bk(r[..., c]) - 1) * (l[..., c] - bk(mq[..., c])) for c in range(3)], -1) * wh[..., None]
    wb = None
    if ref is not None:  # the body: a coarse grid of the whole painting against the same places of the reference
        g = 4
        h2, w2 = H // g, W // g
        dn = lambda v: np.asarray(Image.fromarray(v.astype(np.float32)).resize((w2, h2), Image.BOX), np.float32)
        q = np.stack([dn(l[..., c]) for c in range(3)], -1)
        X, Y = (np.arange(w2) + 0.5) * g, (np.arange(h2) + 0.5) * g
        s_, dx, dy = al
        ux = lambda v, o, d: 0.5 + s_ * ((v - o) / sb - 0.5) + d
        rx, ry = rbox[0] + ux(X, x0, dx) * rbox[2], rbox[1] + ux(Y, y0, dy) * rbox[2]
        R = _to_lab(ref.astype(np.float32))
        on = ndi.binary_erosion(np.abs(ref - np.asarray(bg, np.float32)).max(-1) > 12 if own is None else own > 0.85, iterations=6).astype(np.float32)
        G = np.meshgrid(ry.clip(0, ref.shape[0] - 1), rx.clip(0, ref.shape[1] - 1), indexing="ij")
        rd = lambda v: ndi.map_coordinates(v, G, order=1, mode="nearest")
        inside = ((rx > -20) & (rx < ref.shape[1] + 20))[None] * np.ones((h2, 1))
        T2 = natural_(np.stack([rd(R[..., c]) for c in range(3)], -1))
        hq = (
            np.asarray(
                Image.fromarray(ndi.binary_dilation(Q["hm"] | _un(Q["ear"]), iterations=2).astype(np.float32)).transform(
                    (w2, h2), Image.AFFINE, (k * g, 0, (0.5 * g - x0) * k, 0, k * g, (0.5 * g - y0) * k), Image.BILINEAR
                )
            )
            > 0.5
        )
        w = (dn(a) > 0.8) * ~hq * (rd(on) > 0.9) * inside
        w = w.astype(np.float32)
        s = 0.07 * sb / g
        if own is not None:
            Cb, wb = _body(
                l,
                a,
                q,
                T2,
                w,
                s,
                g,
                D - 0,
                mq,
                f,
                (x0, y0, sb),
                kab,
                keep,
                st,
                ab,
                natural_,
                wh,
                bk(ndi.gaussian_filter(feat_(Q).astype(np.float32), 1.0)),
                bk(ndi.gaussian_filter(Q["hm"].astype(np.float32), 4.0) * e_),
                rep,
            )
            C += Cb
            pal += [T2[w > 0.5]] if (w > 0.5).sum() > 200 else []
        elif w.sum() > 400:
            m2, n2 = _mean(T2, w, s)
            q2, nq = _mean(q, w, s)
            sq = _spread(q, q2, w, s, nq)
            D2 = m2 - q2
            D2[..., 0] = (0.88 if clean == 2 else 0.65 if clean else body[0]) * (D2[..., 0] - (0 if clean else keep)).clip(
                *((-46, 46) if clean == 2 else (-32, 32))
            )
            D2[..., 1:] = (0.9 if clean == 2 else body[1]) * (D2[..., 1:] - (0 if clean else 1) * kab.astype(np.float32))
            S = float(np.median(ab[0][f]))
            s2 = _spread(T2, m2, w, s, n2)
            r2 = np.clip(1.3 * (np.maximum(S, np.hypot(s2[..., 1], s2[..., 2])) + 1.5) / (np.hypot(sq[..., 1], sq[..., 2]) + 0.3), 0.3, 1.0)
            r3 = np.clip(
                1.35 * (np.maximum(float(np.median(st[..., 0][f])), s2[..., 0]) + 3.0) / (sq[..., 0] + 0.5),
                0.42 if clean == 2 else 0.5 if clean else 0.6,
                1.0,
            )
            up = lambda v: np.asarray(Image.fromarray(v.astype(np.float32)).resize((W, H), Image.BILINEAR), np.float32)
            wb = up(np.clip((n2 - 0.05) / 0.3, 0, 1) * ndi.gaussian_filter((dn(a) > 0.3).astype(np.float32), 1.0)) * (1 - wh) * np.clip(a, 0, 1)
            keepout = bk(ndi.gaussian_filter(feat_(Q).astype(np.float32), 1.0))
            wb = wb * (1 - keepout.clip(0, 1))
            hb = bk(ndi.gaussian_filter((Q["hm"]).astype(np.float32), 4.0) * e_)
            wb *= 1 - np.clip(hb * 1.2, 0, 1)
            C += (
                np.stack(
                    [up(D2[..., 0]) + (up(r3) - 1) * (l[..., 0] - up(q2[..., 0]))]
                    + [up(D2[..., c]) + (up(r2) - 1) * (l[..., c] - up(q2[..., c])) for c in (1, 2)],
                    -1,
                )
                * wb[..., None]
            )
            rep["body"] = round(float(np.linalg.norm((m2 - q2)[w > 0.5], axis=1).mean()), 1)
    # the nose: only its mean colour (eyes are left alone: glare, lids and lashes make the photo's mean colour useless)
    for n, most in (("nose", 22.0),):
        M = [m for m, _ in P[n][:2]] if mp else []
        for m, _ in Q[n][:2]:
            t = np.stack([mp(x) > 0.5 for x in M], 0) if M else None
            if t is None:
                continue
            ov = [(t_ & m).sum() / max(1, min(t_.sum(), m.sum())) for t_ in t]
            j = int(np.argmax(ov))
            if ov[j] < 0.35 or m.sum() < 25 or M[j].sum() < 25:
                continue
            e = lambda z: ndi.binary_erosion(z) if ndi.binary_erosion(z).sum() > 20 else z
            u, v = ph[e(M[j])], p[e(m)]
            iris = lambda z: z[(z[:, 0] >= np.percentile(z[:, 0], 25)) & (z[:, 0] <= np.percentile(z[:, 0], 92))]
            tu = np.median(iris(u), 0)
            tu = natural_(np.array([tu[0], tu[1], max(tu[2], -1.0)])) if n == "nose" else tu
            tv = np.median(iris(v), 0)
            d = tu - tv
            nab = math.hypot(d[1], d[2])
            if nab < 5:
                continue
            d[1:] *= min(1.0, most / nab)
            d[0] = float(np.clip(d[0], -10, 10)) * 0.6
            mk = bk(ndi.gaussian_filter(ndi.binary_dilation(m).astype(np.float32), 0.8))
            t = l[..., 0] / 100
            z = np.clip(4.5 * t * (1 - t), 0, 1) * mk
            vr = 0.0 if n == "eye" else -0.5
            C = C * (1 - mk[..., None]) + np.stack([d[0] * z] + [d[c] * z + vr * mk * (l[..., c] - tv[c]) for c in (1, 2)], -1)
            rep.setdefault(n, []).append([round(float(x), 1) for x in d])
    l += C
    if cap and wb is not None:
        c = np.hypot(l[..., 1], l[..., 2])
        l[..., 1:] *= (1 - wb * (1 - np.where(c > cap, (cap + 0.2 * (c - cap)) / np.maximum(c, 1e-3), 1.0)))[
            ..., None
        ]  # strokes of a colour that the coat does not have
    pal = np.concatenate(pal)
    pal = pal - (np.clip(pal[:, :1] / max(a_[0], 15.0), 0.15, 1.2) * np.array([[keep, *kab]]))
    z = np.maximum(wh, wb if wb is not None and own is not None else 0)
    box_ = np.nonzero(z > 0.02)
    if len(box_[0]):
        ya, yb, xa, xb = box_[0].min(), box_[0].max() + 1, box_[1].min(), box_[1].max() + 1
        s_ = l[ya:yb, xa:xb]
        z_ = z[ya:yb, xa:xb, None]
        l[ya:yb, xa:xb] = s_ * (1 - z_) + gamut(pal)(s_) * z_
    if fur_:
        z = np.maximum(wh, wb if wb is not None else 0)[..., None]
        l = l * (1 - z) + natural(l, 0, 108) * z  # the painter likes light blue shadows on white fur
    if grey:
        c = np.hypot(ph[A][:, 1], ph[A][:, 2])
        more = (
            0.0
            if loose
            else bk(np.clip(np.hypot(mt[..., 1], mt[..., 2]) - float(np.median(c[ph[A][:, 0] >= np.percentile(ph[A][:, 0], 60)])) - 5, 0, 45)) * wh
        )  # clearly more colourful than its white fur: that is no lamp
        z = np.maximum(wh, wb if wb is not None else 0)
        c = np.hypot(l[..., 1], l[..., 2])
        hu = np.degrees(np.arctan2(l[..., 2], l[..., 1]))
        lim = np.where((hu > 42) & (hu < 130), 6.0, 13.0) + more
        l[..., 1:] *= (1 - z * (1 - np.where(c > lim, (lim + 0.12 * (c - lim)) / np.maximum(c, 1e-3), 1.0)))[
            ..., None
        ]  # pink skin in the ears may stay
    if fur_:  # the painter's blue in dark eyes, on lips and tongues
        b_ = np.zeros((N, N), bool)
        no = np.zeros((N, N), bool)
        for n in ("eye", "nose", "tongue", "open mouth"):
            for m, _ in (
                Q[n][:2]
                if n in Q and isinstance(Q[n], list)
                else [
                    (q > 0, 0) for n_, s_, p_, q in zip(Q["r"]["noun"], Q["r"]["score"], Q["r"]["pres"], Q["r"]["masks"]) if n_ == n and s_ * p_ > 0.4
                ]
            ):
                if n in blue or n == "open mouth" and "tongue" in blue:
                    no |= m > 0
                else:
                    b_ |= m > 0
        if b_.any():
            z = (
                bk(ndi.gaussian_filter((ndi.binary_dilation(b_, iterations=4) & ~ndi.binary_dilation(no, iterations=2)).astype(np.float32), 1.2))
                * np.clip(a, 0, 1)
            ).clip(0, 1)[..., None]
            l = l * (1 - z) + warm(l) * z
    # dark eyes with a big pale shine: as dark as on the photo. asleep: open on the photo, but the user's own words want them closed
    if fur_ and not shut and not asleep:
        side = lambda E: sorted([m for m, _ in E[:2] if m.sum() > 20], key=lambda m: ndi.center_of_mass(m)[1])
        core = lambda m: ndi.binary_erosion(m) if ndi.binary_erosion(m).sum() > 20 else m
        u, v = side(P["eye"]), side(Q["eye"])
        for m, q in zip(u, v) if len(u) == len(v) else ():
            t, now = float(np.median(ph[core(m)][:, 0])), float(np.median(p[core(q)][:, 0]))
            most = t * (1 + max(0.0, -keep) / max(a_[0], 15.0)) + 6
            if t < 35 and now > most + 4:
                z = bk(ndi.gaussian_filter(ndi.binary_dilation(q).astype(np.float32), 0.8)) * np.clip(a, 0, 1)
                l[..., 0] *= 1 - z * (1 - max(0.4, most / now)) * np.clip((90 - l[..., 0]) / 18, 0, 1)
                rep.setdefault("dark eyes", []).append([round(t), round(now), round(most)])
    if eyes is not None:
        l, rep["iris"] = irises(l, box, P, Q, hd, cr, eyes)
    l[..., 0] = l[..., 0].clip(0, 100)
    return _to_rgb(l).astype(np.float32), rep


def body_front(I, a, box, Q, rgb, own, hm, cap=30.0, grey=False, fur_=True):
    """The body below a head that was turned to the front. I: painting (its head is done), a: matte, box: of the painted close-up, Q: head facts of it; rgb, own, hm: the pet
    on the photo, its own fur and its head. Every patch moves to the most similar colour that the body has on the photo; what the photo does not show stays as it was painted.
    -> (picture, report or None)"""
    H, W = a.shape
    g = 4
    z = (W // g, H // g)
    dn = lambda v, how=Image.BOX: np.asarray(Image.fromarray(v.astype(np.float32)).resize(z, how), np.float32)
    up = lambda v: np.asarray(Image.fromarray(v.astype(np.float32)).resize((W, H), Image.BILINEAR), np.float32)
    x0, y0, sb = box
    k = N / sb
    head = np.asarray(
        Image.fromarray(ndi.binary_dilation(Q["hm"] | _un(Q["ear"]), iterations=2).astype(np.float32)).transform(
            z, Image.AFFINE, (k * g, 0, (0.5 * g - x0) * k, 0, k * g, (0.5 * g - y0) * k), Image.BILINEAR
        ),
        np.float32,
    )
    q0 = max(1, int(math.sqrt(rgb.shape[0] * rgb.shape[1] / 60000)))
    m = (own > 0.85) & ((hm if hm is not None else 0 * own) < 0.2)
    m = ndi.binary_erosion(m, iterations=3)[::q0, ::q0]
    l = _to_lab(I.astype(np.float32))
    q = np.stack([dn(l[..., c]) for c in range(3)], -1)
    B = (dn(a) > 0.8) & (head < 0.3)
    B[: int(max(0, (y0 + 0.35 * sb) / g))] = False
    if m.sum() < 1500 or B.sum() < 800:
        return I, None
    natural_ = natural if fur_ else lambda v: v
    A = natural_(_to_lab(rgb[::q0, ::q0].astype(np.float32))[m])
    T = q.copy()
    T[B] = transport(A, q[B], np.zeros((len(A), 2)), np.zeros((int(B.sum()), 2)))
    D = T - q
    D *= np.clip((cap + 12 - np.linalg.norm(D, axis=-1, keepdims=True)) / 16, 0, 1)  # another kind of fur than the photo shows: left alone
    D, n = _mean(D, B.astype(np.float32), 0.035 * sb / g)
    D = D * np.array([0.55, 0.85, 0.85], np.float32)
    w = up(np.clip((n - 0.1) / 0.4, 0, 1) * (1 - ndi.gaussian_filter(np.clip(head * 1.3, 0, 1), 3.0))) * np.clip(a, 0, 1)
    w[: int(max(0, y0 + 0.30 * sb))] = 0
    l = l + np.stack([up(D[..., c]) for c in range(3)], -1) * w[..., None]
    return _to_rgb(np.concatenate([l[..., :1].clip(0, 100), l[..., 1:]], -1)).astype(np.float32), {
        "body": round(float(np.linalg.norm(D[B], axis=1).mean()), 1),
        "seen": int(m.sum()),
    }
