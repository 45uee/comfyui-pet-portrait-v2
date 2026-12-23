"""bust : which colours does the body of the reference picture get? A photo shows it in shadow, on a lawn, with legs and a blanket: blurred, that is a muddle, and the
painter turns it into patches the pet does not have. So the reader names the colours of chest and back, the pet's own fur says how exactly they look, and the
composer draws them as calm shapes. Only a patterned coat (tabby, brindle, merle ...) keeps what the photo shows there."""

import math, re
import numpy as np
from scipy import ndimage as ndi
from scipy.cluster.vq import kmeans2
from .finish import _to_lab, _to_rgb

# words, lightness, colour strength and hue (degrees) that fur of this name has
CLASS = [
    (r"golden[- ]brown|light brown|tan[- ]brown|sandy[- ]brown|caramel|honey|butterscotch", (44, 76), (16, 48), 66),
    (r"gr[ea]y(ish)?[- ]brown|brown(ish)?[- ]gr[ea]y|taupe|sable", (26, 64), (5, 22), 70),
    (r"(dark )?(red(dish)?[- ]brown|rust|copper|chestnut|mahogany)", (22, 56), (16, 48), 52),
    (r"dark chocolate|chocolate|liver|(dark|deep)[- ]brown", (10, 42), (5, 28), 58),
    (r"charcoal|dark gr[ea]y|slate", (14, 50), (0, 9), 0),
    (r"light gr[ea]y|pale gr[ea]y|silver", (54, 86), (0, 9), 0),
    (r"blue[- ]gr[ea]y|gr[ea]y[- ]blue|gr[ea]y|blue|lilac", (30, 74), (0, 10), 0),
    (r"off-white|cream|blond|champagne|pale yellow", (70, 94), (6, 26), 80),
    (r"white|ivory|snow", (76, 97), (0, 11), 85),
    (r"black", (3, 24), (0, 4), 60),
    (r"gold|yellow", (52, 84), (22, 58), 72),
    (r"tan\b|fawn|sand|buff|wheat|beige|apricot|biscuit", (50, 84), (12, 44), 70),
    (r"ginger|orange|red\b|fox", (36, 74), (24, 66), 58),
    (r"brown", (16, 60), (8, 38), 62),
]
PATTERN = r"tabby|tortoise|tortie|calico|brindle|merle|harlequin|spot|patch|strip|speck|fleck|mottl|roan|tick|marbl|agouti|salt|grizzl|mix|dappl|streak|point"
BIB = r"\bwith (?:a |an |some )?(small|tiny|little|narrow|thin|large|big|wide|faint)? ?(white|cream|tan|black|gr[ea]y|brown|ginger|orange) (?:bib|chest|patch|blaze|front|spot|markings?|streak|throat)\b"


def name(t):
    """A few colour words -> (index into CLASS of the first colour, do they tell of more colours or of a pattern?)"""
    t = (t or "").lower()
    hit = sorted((m.start(), i, m.end()) for i, c in enumerate(CLASS) for m in re.finditer(c[0], t))
    if not hit:
        return None, bool(re.search(PATTERN, t))
    return hit[0][1], bool(re.search(PATTERN, t)) or any(h[0] >= hit[0][2] and h[1] != hit[0][1] for h in hit)


def names(*ts):
    """All colours that these words name -> indices into CLASS"""
    out = []
    for t in ts:
        t = (t or "").lower()
        for i, c in enumerate(CLASS):
            for m in re.finditer(c[0], t):
                t = t[: m.start()] + " " * (m.end() - m.start()) + t[m.end() :]
                out.append(i)  # "dark brown" is not "brown", too
    return sorted(set(out))


def sample(p):
    """Lab colours of the pet's fur on the photo: head and the body around it."""
    hm = p["hm"] if p["hm"] is not None else 0 * p["al"]
    al = ndi.binary_erosion(p["al"] > 0.85, iterations=3)
    out = []
    h = p.get("head")
    near = np.ones(al.shape, bool)
    if h:
        x0, y0, x1, y1 = h["box"]
        s = max(x1 - x0, y1 - y0)
        yy, xx = np.ogrid[: al.shape[0], : al.shape[1]]
        near = (xx > x0 - 0.9 * s) & (xx < x1 + 0.9 * s) & (yy > y0 - 0.4 * s) & (yy < y1 + 1.2 * s)
    for m in (al & (hm > 0.7), al & (hm < 0.3) & near):
        v = p["rgb"][m]
        out.append(_to_lab(v[:: max(1, len(v) // 2500)].astype(np.float32)) if len(v) > 300 else None)
    return out if any(x is not None for x in out) else None


def fits(i, lab):
    """Which pixels can have the colour CLASS[i] in the light of a photo?"""
    _, (l0, l1), (c0, c1), hue = CLASS[i]
    L, c, h = lab[:, 0], np.hypot(lab[:, 1], lab[:, 2]), np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    return (L > l0 - 20) & (L < l1 + 14) & (c > 0.6 * c0) & (c < 1.2 * c1 + 5) & ((np.abs((h - hue + 180) % 360 - 180) < 40) | (c0 < 5))


def there(i, lab):
    return float(fits(i, lab).mean())


def own(i, head):
    """The colour of the head for a body of the same name CLASS[i] -> RGB, or None when hardly anything on the head fits the name."""
    m = fits(i, head)
    if m.mean() < 0.35:
        return None
    _, (l0, l1), (c0, c1), hue = CLASS[i]
    L, a, b = np.median(head[m], 0)
    pale = l0 >= 70
    L = float(np.clip(L, l0 if pale else l0 - 6, l1 if pale else l1 + 14))
    c = math.hypot(a, b)
    k = min(1.0, (4.0 if hue == 0 else c1 if pale else 1.2 * c1) / max(c, 1e-3))
    return _to_rgb(np.array([[L, a * k, b * k]], np.float32))[0]


def pick(i, lab):
    """The fur of this pet that fits the name CLASS[i] best, never outside of what the name allows -> RGB 0..255"""
    _, (l0, l1), (c0, c1), hue = CLASS[i]
    cen, lb = kmeans2(lab.astype(np.float64), 7, iter=12, minit="++", seed=1, missing="warn")
    n = np.bincount(lb, minlength=7) / len(lb)
    best = None
    for (L, a, b), s in zip(cen, n):
        if s < 0.03 or not np.isfinite(L):
            continue
        c, h = math.hypot(a, b), math.degrees(math.atan2(b, a))
        dh = abs((h - hue + 180) % 360 - 180) if c0 >= 5 and c > 4 else 0
        q = max(l0 - L, L - l1, 0) + 1.2 * max(c0 - c, c - c1, 0) + 0.5 * max(dh - 25, 0) - 12 * min(s, 0.5)
        if best is None or q < best[0]:
            best = (q, L, c, h)
    if best is None:
        L, c, h = (l0 + l1) / 2, (c0 + c1) / 2, hue
    else:
        _, L, c, h = best
    L, c = float(np.clip(L, l0 + 0.05 * (l1 - l0), l1)), float(np.clip(c, c0, c1))
    d = (h - hue + 180) % 360 - 180
    h = hue + float(np.clip(d, -20, 20)) if c0 >= 5 else hue + float(np.clip(d, -40, 40)) if hue else h
    if hue == 0:
        c = min(c, 4.0)  # grey fur: the tint is the light of the photo
    return _to_rgb(np.array([[L, c * math.cos(math.radians(h)), c * math.sin(math.radians(h))]], np.float32))[0]


def odd_light(coat, lab):
    """A ginger, tan or golden coat that looks pink or violet on the photo: coloured light. coat: its one plain colour, lab: median of the head's fur -> the colour it has in daylight, or None"""
    i = name(coat)[0]
    if i is None or lab is None:
        return None
    _, _, (c0, c1), hue = CLASS[i]
    c, h = math.hypot(lab[1], lab[2]), math.degrees(math.atan2(lab[2], lab[1]))
    d = (h - hue + 180) % 360 - 180
    if c0 < 12 or c < 7 or not -75 <= d <= -20:
        return None  # d > 0: a cream or sandy coat that was called orange
    h = math.radians(hue + math.copysign(16, d))
    c = min(max(c, 1.15 * c0), c1)
    return lab[0], c * math.cos(h), c * math.sin(h)


def exact(t, v):
    """'brown' -> 'dark brown' when the brown of this pet (v, RGB) is a dark one, and so on; words that already say so stay."""
    m = re.search(r"\b(?:([a-z]+)[- ])?(brown|gr[ea]y)\b", t or "")
    if (
        v is None
        or not m
        or m.group(1)
        in (
            "dark",
            "darker",
            "light",
            "lighter",
            "pale",
            "deep",
            "golden",
            "reddish",
            "red",
            "chocolate",
            "chestnut",
            "silver",
            "blue",
            "sandy",
            "tan",
            "greyish",
            "grayish",
            "brownish",
            "grey",
            "gray",
            "smoky",
            "charcoal",
            "ginger",
            "orange",
            "warm",
            "medium",
        )
    ):
        return t
    L = float(_to_lab(np.asarray(v, np.float32)[None])[0][0])
    lo, hi = (33, 62) if m.group(2) == "brown" else (38, 72)
    return t if lo <= L <= hi else t[: m.start(2)] + ("dark " if L < lo else "light ") + t[m.start(2) :]


def split(i, j, body, lab):
    """How much of the body belongs to CLASS[j] rather than to CLASS[i]? Every pixel goes to the nearer of the two colours as this pet has them. -> share of j, share of pixels near one of both"""
    a, b = [_to_lab(np.asarray(pick(k, lab), np.float32)[None])[0] for k in (i, j)]
    w = np.array([1.0, 1.4, 1.4])
    da, db = [np.linalg.norm((body - v) * w, axis=1) for v in (a, b)]
    near = np.minimum(da, db) < 40
    return float((db < da)[near].mean()) if near.sum() > 50 else 0.5, float(near.mean())


def spec(chest, back, coat, lab):
    """The words about chest, back and head and the fur colours -> {"chest": RGB or None, "size": width of the chest colour, "back": RGB or None, "words": ...}; None = as on the photo"""
    if lab is None:
        return None
    head, body = lab
    i, j = name(chest)[0], name(back)[0]
    if (
        body is not None and i is not None and j is not None and i != j and not name(chest)[1] and not name(back)[1]
    ):  # one of the two is a guess from the colour of the head
        p, q = there(i, body), there(j, body)
        chest, back = (
            (chest, chest)
            if q < 0.12
            and p > 0.45
            or (lambda v: v[0] < 0.12 and v[1] > 0.6)(split(i, j, body, np.concatenate([x for x in (head, body) if x is not None])))
            else (back, back) if p < 0.06 and q > 0.45 else (chest, back)
        )
    if (
        body is not None
        and i is not None
        and CLASS[i][0].startswith("white")
        and not name(chest)[1]
        and j is not None
        and name(back)[1]
        and "white" in back
        and not re.search(PATTERN, back)
        and there(i, body) > 0.70
    ):
        back = chest  # "grey and white", but it is white wherever one looks
    c, b = chest or back or coat, back or chest or coat
    lab = np.concatenate([x for x in (head, body) if x is not None])
    if not c or len(lab) < 400:
        return None
    m = re.search(BIB, c)
    size = 0.50
    if m:
        size = 0.24 if m.group(1) in ("small", "tiny", "little", "narrow", "thin", "faint") else 0.42
        b = back or c[: m.start()]
        c = m.group(2)
    m = re.search(BIB, b)
    b = b[: m.start()] if m and name(b[: m.start()])[0] is not None else b
    (i, p), (j, q) = name(c), name(b)
    k, kp = name(coat)
    same = {k: own(k, head)} if k is not None and not kp and head is not None else {}
    get = lambda n: same[n] if same.get(n) is not None else pick(n, lab)
    o = {"words": (chest, back), "size": size, "chest": None if p or i is None else get(i), "back": None if q or j is None else get(j)}
    if i is not None and i == j and o["chest"] is not None and o["back"] is not None:
        o["back"] = o["chest"]
    if o["chest"] is not None and o["back"] is None and j is not None and j != i:
        o["back"], o["base"] = get(j), True  # a plain chest under a patterned back: the ground colour of the back, blurred together they would be mud
    if o["chest"] is None and o["back"] is None and not names(chest, back):
        return None
    o["names"] = names(chest, back)
    o["words"] = (exact(chest, o["chest"]), exact(back, o["back"]))
    return o


def fur_only(l, ns):
    """Blurred colours of the photo with the light, a red blanket or the lawn in them -> no hue and no strength that the named colours do not have"""
    if not ns:
        return l
    c1, hs = max(CLASS[i][2][1] for i in ns), [CLASS[i][3] for i in ns if CLASS[i][2][0] >= 5]
    a, b = l[..., 1], l[..., 2]
    c, h = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    k = np.minimum(c, c1)
    if hs:
        h = np.clip(h, min(hs) - 24, max(hs) + 24)
        return np.stack([l[..., 0], k * np.cos(np.radians(h)), k * np.sin(np.radians(h))], -1)
    k = k / np.maximum(c, 1e-3)
    return np.stack([l[..., 0], a * k, b * k], -1)


def cap(o):
    """How colourful may a stroke on the body be? A bit more than the most colourful of its colours; None for a patterned coat."""
    return (
        None
        if not o or o["chest"] is None or o["back"] is None or o.get("base")
        else max(float(np.hypot(*_to_lab(np.asarray(o[k], np.float32)[None])[0][1:])) for k in ("chest", "back")) + 6.0
    )


def clean(o):
    """2: one colour all over the body, 1: two calm colours, 0.5: a plain chest and the ground colour of a patterned back, 0: patterned (then the photo says where is what)"""
    return (
        0
        if not o or o["chest"] is None or o["back"] is None
        else 0.5 if o.get("base") else 2 if np.abs(np.asarray(o["chest"], np.float32) - np.asarray(o["back"], np.float32)).max() < 14 else 1
    )


def paint(c, o, yy, xx, cen, half, hh, y1, nose):
    """c: the blurred body colours of the photo (h, w, 3), o: spec(); cen, half: middle and half width of the bust in every row -> the calm version"""
    low = (yy > y1) & (np.abs(xx - cen) < half)
    l = fur_only(_to_lab(c.astype(np.float32)), o.get("names"))
    if low.sum() < 30:
        return c
    m = np.median(l[low], 0)
    own = l.copy()
    own[..., 0] = m[0] + 0.6 * (l[..., 0] - m[0])
    s = np.clip(0.18 * (l[..., 0] - m[0]), -4, 4)
    u = np.clip(np.abs(xx - cen) / np.maximum(half, 1), 0, 1.2)
    shade = s - 3 * np.exp(-(((yy - y1) / (0.14 * hh)) ** 2)) - 4 * u**4

    def zone(v):
        if v is None:
            return own
        t = np.broadcast_to(_to_lab(np.asarray(v, np.float32)[None])[0], l.shape).copy()
        t[..., 0] += shade
        return t

    side = 0.0 if nose is None else float(np.clip(1.4 * nose, -0.45, 0.45))
    wob = 0.045 * hh * (np.sin(yy / (0.17 * hh) + 1.0) + 0.6 * np.sin(yy / (0.071 * hh)))
    w = 1 / (1 + np.exp(np.clip((np.abs(xx - cen - side * half + wob) - o["size"] * half) / (0.045 * hh), -30, 30)))
    return _to_rgb(zone(o["back"]) * (1 - w[..., None]) + zone(o["chest"]) * w[..., None]).astype(np.float32)
