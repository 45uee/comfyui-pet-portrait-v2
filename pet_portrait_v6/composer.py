"""Composer v5: photo -> scene (one clean instance per pet) -> levelled bust reference(s) on the flat pastel.

parse(size, sam, heads)            -> list of instances {"mask", "species", "score", "head", "wear"}
layout(instances)                  -> placement of every head on the canvas (1..6 pets)
render(rgb, inst, place, bg, ...)  -> picture layers of one pet on a canvas
compose(...)                       -> {"canvas", "heads": [...], "info"}
Everything is numpy / PIL / scipy on the CPU; nothing here needs a model."""

import math
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from . import bust as BT

ANIMALS = ["dog", "cat", "rabbit", "guinea pig", "hamster", "horse", "bird", "chinchilla", "ferret", "hedgehog", "animal"]
WEAR = [
    "collar",
    "harness",
    "leash",
    "bandana",
    "bow tie",
    "clothes",
    "hat",
    "muzzle",
    "glasses",
    "cone",
    "tag",
    "blanket",
    "toy",
    "ball",
    "person",
    "hand",
    "hair tie",
    "hair bow",
    "hair clip",
    "ribbon",
]
FACE_WEAR = {"muzzle", "glasses", "hat", "hand", "person", "cone", "toy", "ball"}
T_ANIMAL, T_WEAR, T_WEAK = 0.50, 0.50, 0.35
ROLL_KEEP = 8.0
SIDE_EYED = {"rabbit", "guinea pig", "hamster", "chinchilla", "bird", "horse"}
CROUCH = {"rabbit", "guinea pig", "hamster", "chinchilla", "ferret", "hedgehog"}
EMIN = {"rabbit": 0.68, "horse": 0.62, "bird": 0.70}  # least body width per head height (ears make a rabbit head tall)
W, H = 896, 1120


# ---------------------------------------------------------------- scene
def _up(m, size):
    """288x288 logits -> soft mask at size (w, h)."""
    p = 1 / (1 + np.exp(-np.clip(m.astype(np.float32), -20, 20)))
    return np.asarray(Image.fromarray(p).resize(size, Image.BILINEAR), np.float32)


def _iom(a, b):
    return float((a & b).sum()) / max(1.0, float(min(a.sum(), b.sum())))


HEADS = ["head", "animal head"]
PICTURES = ["poster", "picture", "drawing", "screen", "photograph"]
T_SECOND, T_FAR = 0.72, 0.27


def parse(size, sam, heads, work=1024, toy=None):
    """size (w, h) of the photo; sam {"noun","score","pres","masks"} (animals, heads, wear, pictures, "stuffed animal");
    heads: the detector's [{"box","score","kps"}] in photo pixels (kps for the head tilt, box when SAM finds no head);
    toy: optional function(instance) -> probability that it is a plush toy.  -> instances left to right, wear, info"""
    f = min(1.0, work / max(size))
    ws = (max(8, round(size[0] * f)), max(8, round(size[1] * f)))
    cand, wear, shead, pics, stuffed, tails, part, paws, earm, brush = [], [], [], [], [], [], [], [], [], []
    for n, s, p, m in zip(sam["noun"], sam["score"], sam["pres"], sam["masks"]):
        c = s * p
        if n in ANIMALS and c >= T_WEAK:
            cand.append({"noun": n, "s": c, "soft": _up(m, ws)})
        elif n in WEAR and c >= T_WEAR:
            wear.append({"noun": n, "s": c, "soft": _up(m, ws)})
        elif n in HEADS and c >= 0.42:
            shead.append({"noun": n, "s": c, "soft": _up(m, ws)})
        elif n in PICTURES and c >= 0.55:
            pics.append({"noun": n, "s": c, "soft": _up(m, ws)})
        elif n in ("stuffed animal", "stuffed toy") and c >= 0.55:
            stuffed.append({"noun": n, "s": c, "soft": _up(m, ws)})
        elif n == "tail" and (c >= 0.50 or s >= 0.60):
            (tails if c >= 0.50 else brush).append({"noun": n, "s": c, "soft": _up(m, ws)})
        elif n == "ear" and c >= 0.55:
            earm.append(_up(m, ws) > 0.5)
        elif n == "paw" and c >= 0.60:
            paws.append(_up(m, ws))
        elif n in ("strap", "snout") and c >= 0.30:
            part.append({"noun": n, "s": c, "soft": _up(m, ws)})
    # "muzzle" is also the name of a snout: a worn one has straps
    near = lambda a, n: max(
        [p["s"] for p in part if p["noun"] == n and ((p["soft"] > 0.5) & a).sum() > 0.05 * min(a.sum(), (p["soft"] > 0.5).sum())] or [0.0]
    )
    wear = [
        a
        for a in wear
        if a["noun"] != "muzzle"
        or near(ndi.binary_dilation(a["soft"] > 0.5, iterations=4), "strap") >= 0.30
        or near(a["soft"] > 0.5, "snout") < a["s"] + 0.1
    ]
    for l in (cand, shead, pics, stuffed):
        for c in l:
            c["m"] = c["soft"] > 0.5
    cand = [c for c in cand if c["m"].sum() > 60]
    shead = [h for h in shead if h["m"].sum() > 30]
    hs = []
    for h in sorted(shead, key=lambda h: -h["s"]):
        if all(_iom(h["m"], g["m"]) < 0.5 for g in hs):
            ys, xs = np.nonzero(h["m"])
            h["b"] = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            hs.append(h)
    dh = []
    for h in sorted(heads, key=lambda h: -h["score"]):
        b = [v * f for v in h["box"]]
        if all(_box_iou(b, g["b"]) < 0.4 for g in dh):
            dh.append({**h, "b": b})
    # a mask that covers two finer, disjoint, sure masks with their own heads is a union: drop it
    hin = lambda c: [i for i, h in enumerate(hs) if (h["m"] & c["m"]).sum() > 0.6 * h["m"].sum()]
    for c in cand:
        c["hi"] = hin(c)
    keep = []
    for c in sorted(cand, key=lambda c: -c["s"]):
        parts = [d for d in cand if d is not c and d["s"] > 0.55 and d["m"].sum() < 0.8 * c["m"].sum() and _iom(d["m"], c["m"]) > 0.8 and d["hi"]]
        if not any(
            _iom(parts[i]["m"], parts[j]["m"]) < 0.25 and set(parts[i]["hi"]) != set(parts[j]["hi"]) for i in range(len(parts)) for j in range(i)
        ):
            keep.append(c)
    inst = []
    for c in keep:
        if c["s"] >= T_ANIMAL and all(_iom(c["m"], k["m"]) < 0.5 for k in inst):
            inst.append(c)
    # a clear face without a body of its own (two pets under one mask): the head alone is enough for a bust
    sure = lambda h: h["s"] >= 0.75 and any(d["score"] >= 0.9 and d.get("kps") and _box_iou(d["b"], h["b"]) > 0.45 for d in dh)
    mh = max([math.sqrt(_area(hs[i]["b"])) for c in inst for i in c["hi"]] or [0])
    for i, h in enumerate(hs):
        if (
            not sure(h)
            or math.sqrt(_area(h["b"])) < 0.6 * mh
            or any(_iom(h["m"], c["m"]) > 0.5 and len(c["hi"]) == 1 for c in cand if i in c["hi"] and c["s"] >= 0.4)
        ):
            continue
        own = [c for c in inst if i in c["hi"]]
        if not own or all(max(c["hi"], key=lambda j: hs[j]["s"] * math.sqrt(float(hs[j]["m"].sum()))) == i for c in own):
            continue
        o = own[0]
        inst.append({"noun": o["noun"], "s": 0.8, "soft": h["soft"], "m": h["m"], "hi": [i], "like": o})
        o["soft"] = o["soft"] * (1 - h["soft"])
        o["m"] = o["soft"] > 0.5
    why = []
    for c in inst:
        sc = {}
        for d in cand:
            if _iou(c["m"], d["m"]) > 0.5:
                sc[d["noun"]] = max(sc.get(d["noun"], 0), d["s"])
        if c.get("like"):
            sc = {d["noun"]: d["s"] for d in sorted(cand, key=lambda d: d["s"]) if _iou(c["like"]["m"] | c["m"], d["m"]) > 0.5}
        c["species_scores"] = sc
        sp = {k: v for k, v in sc.items() if k != "animal"}
        c["species"] = max(sp, key=sp.get) if sp and max(sp.values()) >= 0.45 else "animal"
        c["sp_s"] = max(sp.values()) if sp else 0.0
        # its head: SAM's head mask (exact, with the ears), keypoints from the detector
        best = None
        for i in c["hi"]:
            h = hs[i]
            q = h["s"] * math.sqrt(float(h["m"].sum()))
            if best is None or q > best[0]:
                best = (q, i)
        head = None
        if best:
            h = hs[best[1]]
            head = {
                "b": h["b"],
                "score": h["s"],
                "m": h["m"] & (c["m"] | ndi.binary_dilation(c["m"], iterations=3)),
                "soft": h["soft"],
                "kps": None,
                "src": "sam",
            }
            k = [d for d in dh if _box_iou(d["b"], h["b"]) > 0.35 or (_box_in(d["b"], h["b"]) > 0.7 and _area(d["b"]) > 0.2 * _area(h["b"]))]
            if k:
                k = max(k, key=lambda d: d["score"] * _box_iou(d["b"], h["b"]))
                head["kps"] = k["kps"]
                head["det"] = k["score"]
        else:
            k = [d for d in dh if d["score"] > 0.6 and _share(c["m"], d["b"]) > 0.35]
            if k:
                k = max(k, key=lambda d: d["score"] * math.sqrt(_area(d["b"])))
                head = {"b": k["b"], "score": 0.8 * k["score"], "m": None, "kps": k["kps"], "src": "det", "det": k["score"]}
        if head:
            head["box"] = [v / f for v in head["b"]]
        c["head"] = head
        c["f"] = f
    side = lambda c: math.sqrt(_area(c["head"]["b"])) if c["head"] else 0.0
    # false pets and background pets; the surest big one always stays
    if len(inst) > 1:
        lead = max(inst, key=lambda c: (c["head"] is not None) * c["s"] * math.sqrt(float(c["m"].sum())) * (0.2 if _inpic(c, pics, ws) else 1.0))
        mx = max(side(c) for c in inst if not _inpic(c, pics, ws)) if any(not _inpic(c, pics, ws) for c in inst) else 0
        for c in inst:
            r = None
            if c is lead:
                pass
            elif not c["head"]:
                r = "no head"
            elif _inpic(c, pics, ws):
                r = "picture"
            elif any(_iou(c["m"], t["m"]) > 0.5 and t["s"] > max(0.6, c["sp_s"]) for t in stuffed):
                r = "stuffed animal"
            elif toy and toy(c) >= 0.4:
                r = "toy probe"
            elif c["s"] < T_SECOND and not (
                c["s"] >= 0.4 and c["head"]["score"] >= 0.75 and (c["head"].get("det") or 0) >= 0.9 and c["head"]["kps"] and side(c) >= 0.6 * mx
            ):
                r = "unsure %.2f" % c["s"]  # a clear face outweighs a half-hidden body
            elif side(c) < T_FAR * mx:
                r = "far"
            elif c["head"]["score"] < 0.55 and not c["head"]["kps"]:
                r = "no face"
            c["why"] = r
            if r:
                why.append((c["noun"], round(c["s"], 2), r))
        inst = [c for c in inst if not c.get("why")]
    if len(inst) > 6:
        inst = sorted(inst, key=lambda c: -side(c))
        why += [(c["noun"], round(c["s"], 2), "more than 6") for c in inst[6:]]
        inst = inst[:6]
    inst.sort(key=lambda c: (c["head"]["b"][0] + c["head"]["b"][2]) if c["head"] else 0)
    for c in inst:  # its tail: never part of a bust
        c["tail"] = None
        for t in tails:
            m = t["soft"] > 0.5
            n = m.sum()
            hm = c["head"]["m"] if c["head"] is not None and c["head"].get("m") is not None else None
            if n and (m & c["m"]).sum() > 0.6 * n and n < 0.35 * c["m"].sum() and (hm is None or (m & hm).sum() < 0.08 * n):
                c["tail"] = t["soft"] if c["tail"] is None else np.maximum(c["tail"], t["soft"])
        c["paw"] = None
        hd = c["head"]
        if hd is not None and hd.get("m") is not None and (brush or tails):  # three ears: one of them is the tail of a dog that runs towards us
            E = []
            for m in earm:
                if (m & hd["m"]).sum() > 0.6 * max(1, m.sum()) and all(_iom(m, e) < 0.5 for e in E):
                    E.append(m)
            for t in brush + tails if len(E) >= 3 else ():
                m = t["soft"] > 0.5
                if any(_iou(m, e) > 0.6 for e in E) and m.sum() < 0.35 * hd["m"].sum() and (hd["m"] & ~m).sum() > 60:
                    big = ndi.binary_dilation(m, iterations=2)
                    hd["m"] = hd["m"] & ~big
                    hd["soft"] = hd["soft"] * (1 - np.clip(t["soft"] * 1.5, 0, 1))
                    c["tail"] = t["soft"] if c["tail"] is None else np.maximum(c["tail"], t["soft"])
                    earm = [e for e in earm if _iou(m, e) <= 0.6 and _iom(m, e) < 0.8]
                    ys, xs = np.nonzero(hd["m"])
                    hd["b"] = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                    hd["box"] = [v / f for v in hd["b"]]
                    break
        for m in (
            earm if hd is not None and hd.get("m") is not None and c["species"] in ("rabbit", "dog", "cat") else ()
        ):  # the head mask of a lop-eared rabbit ends at its cheeks
            n = m.sum()
            own = m & c["m"]
            b = hd["b"]
            add = own & ~hd["m"]
            if (
                n < 12
                or own.sum() < 0.85 * n
                or add.sum() < 0.15 * n
                or n > 0.40 * hd["m"].sum()
                or not (own & ndi.binary_dilation(hd["m"], iterations=2)).any()
            ):
                continue
            ys, xs = np.nonzero(own)
            w_, h_ = b[2] - b[0], b[3] - b[1]
            if xs.min() < b[0] - 0.45 * w_ or xs.max() > b[2] + 0.45 * w_ or ys.min() < b[1] - 0.5 * h_ or ys.max() > b[3] + 0.45 * h_:
                continue
            hd["m"] = hd["m"] | own
            b = [
                min(b[0], float(xs.min())),
                min(b[1], float(ys.min())),
                max(b[2], float(xs.max() + 1)),
                max(b[3], min(float(ys.max() + 1), b[3] + 0.10 * h_)),
            ]
            hd["b"] = b
            hd["box"] = [v / f for v in b]
        for t in paws:  # a paw beside or under the chin looks like a tuft of the cheek
            if hd is None or hd.get("m") is None:
                break
            m = (t > 0.5) & hd["m"]
            n = m.sum()
            k = hd["kps"]["nose"] if hd.get("kps") else None
            b = hd["b"]
            if (
                n < 0.004 * hd["m"].sum()
                or n > 0.22 * hd["m"].sum()
                or np.nonzero(m)[0].mean() < b[1] + 0.45 * (b[3] - b[1])
                or k
                and k[2] > 2
                and _at(t, k[0] * f, k[1] * f) > 0.4
            ):
                continue
            c["paw"] = t if c["paw"] is None else np.maximum(c["paw"], t)
    return inst, wear, {"f": f, "heads": len(hs), "dropped": why}


def _at(m, x, y):
    h, w = m.shape
    return float(m[int(np.clip(y, 0, h - 1)), int(np.clip(x, 0, w - 1))])


def _inpic(c, pics, ws):
    """Inside a poster, picture or screen that is not (nearly) the whole photo."""
    return any((c["m"] & p["m"]).sum() > 0.8 * c["m"].sum() and p["m"].sum() < 0.45 * ws[0] * ws[1] for p in pics)


def _area(b):
    return max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))


def _box_in(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) / _area(a)


def _share(m, b):
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    w = m[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
    return float(w.mean()) if w.size else 0.0


def _iou(a, b):
    return float((a & b).sum()) / max(1.0, float((a | b).sum()))


def _box_iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    ar = lambda c: max(1e-6, (c[2] - c[0]) * (c[3] - c[1]))
    return i / (ar(a) + ar(b) - i)


def cut(rgb, inst, wear, k, matte_fn=None, max_side=1400):
    """One pet as a crop of the photo: {"rgb","al" (its own fur),"acc" (things in front of it),"hm" (head mask or None),"head"} in crop pixels."""
    c = inst[k]
    h, w = rgb.shape[:2]
    f = c["f"]
    ys, xs = np.nonzero(c["m"])
    q = 0.08 * max(xs.max() - xs.min(), ys.max() - ys.min()) / f
    x0, y0, x1, y1 = [
        int(round(v)) for v in (max(0, xs.min() / f - q), max(0, ys.min() / f - q), min(w, (xs.max() + 1) / f + q), min(h, (ys.max() + 1) / f + q))
    ]
    s = min(1.0, max_side / max(x1 - x0, y1 - y0))
    if c["head"]:
        b = c["head"]["box"]
        s = min(1.0, max(s, 520 / max(8.0, b[2] - b[0], b[3] - b[1])))  # a small head in a big body keeps its detail
    size = (max(8, round((x1 - x0) * s)), max(8, round((y1 - y0) * s)))
    sx, sy = size[0] / (x1 - x0), size[1] / (y1 - y0)
    pic = np.asarray(Image.fromarray(rgb[y0:y1, x0:x1].astype(np.uint8)).resize(size, Image.LANCZOS), np.float32)
    big = lambda m: np.asarray(
        Image.fromarray(m.astype(np.float32)).resize(size, Image.BILINEAR, box=(x0 * f, y0 * f, min(m.shape[1], x1 * f), min(m.shape[0], y1 * f))),
        np.float32,
    )
    soft, other, acc, things = c["soft"], np.zeros_like(c["soft"]), np.zeros_like(c["soft"]), np.zeros_like(c["soft"])
    for j, o in enumerate(inst):
        if j != k:
            other = np.maximum(other, o["soft"])
    hull, near_h = _hull(c)
    lid = _lid(c, wear)
    for a in wear:
        m = a["soft"] > 0.5
        n = m.sum()
        if n == 0 or (m & c["m"]).sum() > 0.5 * c["m"].sum():
            continue  # the pet under another name (a poodle called "toy")
        if a["noun"] not in ("person", "hand") or (m & c["m"]).sum() < 0.1 * c["m"].sum():
            things = np.maximum(things, a["soft"])
        if (m & near_h).sum() < 0.35 * n and (m & c["m"]).sum() < 0.4 * n and a["noun"] not in ("harness", "muzzle", "leash"):
            continue  # mostly beside or behind it
        if lid is None or a["noun"] not in ("hat", "hand", "person"):
            acc = np.maximum(acc, a["soft"])
    S = _pupils(
        big(np.where(soft >= other, soft, 0.0)),
        (
            [((v[0] - x0) * sx, (v[1] - y0) * sy) for n, v in c["head"]["kps"].items() if n.startswith("eye") and v[2] > 2.0]
            if c["head"] and c["head"].get("kps")
            else []
        ),
        (c["head"]["box"][3] - c["head"]["box"][1]) * sy if c["head"] else 0,
    )
    A = np.clip((big(acc) - 0.45) / 0.1, 0, 1)
    O = big(np.where(other > soft, other, 0.0))
    rad = max(2.0, 0.008 * math.sqrt(size[0] * size[1]))
    core = np.clip((S - 0.5) / 0.3 + 0.5, 0, 1)
    al = core
    if matte_fn is not None:
        mt = matte_fn(pic)
        out_d, in_d = ndi.distance_transform_edt(S < 0.5), ndi.distance_transform_edt(S >= 0.5)
        if (mt * core).sum() >= 0.4 * core.sum():  # else the matting net missed this pet
            al = np.maximum(
                mt * np.clip(1.25 - out_d / (3 * rad), 0, 1) * (1 - np.clip((O - 0.4) / 0.2, 0, 1)), np.clip(in_d / (3 * rad), 0, 1) * core
            )
    if things.max() > 0.4:
        al = al * (1 - np.clip((ndi.grey_dilation(big(things), size=(2 * int(0.35 * rad) + 1,) * 2) - 0.45) / 0.1, 0, 1))
    if c.get("tail") is not None:
        al = al * (1 - np.clip((ndi.grey_dilation(big(c["tail"]), size=(2 * int(0.6 * rad) + 1,) * 2) - 0.4) / 0.2, 0, 1))
    pw = np.clip((ndi.grey_dilation(big(c["paw"]), size=(2 * int(0.4 * rad) + 1,) * 2) - 0.4) / 0.2, 0, 1) if c.get("paw") is not None else None
    if pw is not None:
        al = al * (1 - pw)
    edge = []
    if c["head"]:
        b = c["head"]["box"]
        hh = max(8.0, b[3] - b[1], b[2] - b[0])
        hx = big(c["head"]["m"].astype(np.float32)) > 0.5 if c["head"].get("m") is not None else al > 0.5
        r = max(3.0, 0.045 * hh * s)
        H2, W2 = al.shape
        for nm, on, line, d in (
            ("left", x0 <= 0.004 * w, hx[:, : max(2, int(0.3 * r))].any(1), np.arange(W2)[None]),
            ("right", x1 >= 0.996 * w, hx[:, -max(2, int(0.3 * r)) :].any(1), np.arange(W2)[None, ::-1]),
            ("top", y0 <= 0.004 * h, hx[: max(2, int(0.3 * r))].any(0), np.arange(H2)[:, None]),
            ("bottom", y1 >= 0.996 * h, hx[-max(2, int(0.3 * r)) :].any(0), np.arange(H2)[::-1, None]),
        ):
            if on and line.sum() > 0.10 * hh * s:
                edge.append(nm)
                al = al * np.clip((d + 0.5) / r, 0, 1).astype(np.float32)
        if lid is not None:
            edge.append("cover")
            al = al * np.clip(ndi.distance_transform_edt(big(lid) < 0.5) / r, 0, 1).astype(np.float32)
    al = al * (1 - A)
    fill = np.clip(A * big(hull.astype(np.float32)), 0, 1)
    fill = np.maximum(fill, np.clip(big(_gaps(c).astype(np.float32)) - al, 0, 1) * (O < 0.4))  # cage bars, blades of grass
    hd = None
    if c["head"]:
        t = lambda p: ((p[0] - x0) * sx, (p[1] - y0) * sy) + tuple(p[2:])
        b = c["head"]["box"]
        hd = {
            "box": [(b[0] - x0) * sx, (b[1] - y0) * sy, (b[2] - x0) * sx, (b[3] - y0) * sy],
            "kps": {n: t(v) for n, v in c["head"]["kps"].items()} if c["head"].get("kps") else None,
        }
    return _extend(
        {
            "rgb": pic,
            "al": al,
            "acc": fill,
            "cov": fill,
            "oth": O if lid is None else np.maximum(O, big(lid)),
            "val": np.ones_like(al),
            "hm": (
                big(c["head"]["m"].astype(np.float32)) * (1 if pw is None else 1 - pw)
                if c["head"] is not None and c["head"].get("m") is not None
                else None
            ),
            "head": hd,
            "crop": (x0, y0, x1, y1),
            "sx": sx,
            "sy": sy,
            "species": c["species"],
            "edge": edge,
        }
    )


def _extend(p):
    """The side of the photo cuts off an ear or a cheek: beyond it the head goes on as a soft round shape in the colours beside it. A straight edge would be painted as one."""
    for nm in [e for e in p["edge"] if e in ("left", "right")]:
        if p["hm"] is None or not p["head"]:
            continue
        lf = nm == "left"
        hm = p["hm"]
        H, W = hm.shape
        b = p["head"]["box"]
        hh = max(8.0, b[3] - b[1])
        on = (hm[:, :4] if lf else hm[:, -4:]).max(1) > 0.5
        lab, n = ndi.label(ndi.binary_closing(on, iterations=max(1, int(0.03 * hh))))
        if not n:
            continue
        run = lab == np.bincount(lab)[1:].argmax() + 1
        ys = np.nonzero(run)[0]
        ya, yb = ys.min(), ys.max() + 1
        k = p["head"]["kps"]["nose"] if p["head"].get("kps") else None
        if yb - ya < 0.12 * hh or k and k[2] > 2.5 and (k[0] if lf else W - k[0]) < 0.14 * hh:
            continue  # half a face is missing: no ear to go on with
        w0 = int(min(0.26 * hh, 0.42 * (yb - ya)))
        pad = w0 + 4
        side = ((0, 0), (pad, 0)) if lf else ((0, 0), (0, pad))
        y = np.arange(H)
        ext = w0 * np.sqrt(np.clip(1 - ((y - (ya + yb) / 2) / (0.52 * (yb - ya))) ** 2, 0, 1))
        soft = max(3.0, 0.05 * hh)
        x = np.arange(W + pad)[None]
        out = (pad - x) if lf else (x - W + 1)
        m = ((out < ext[:, None]) & (out > -soft)).astype(np.float32) * (ext > 0)[:, None]  # over the faded strip at the border, too
        p["rgb"] = np.pad(p["rgb"], (*side, (0, 0)), mode="edge")
        p["al"], p["hm"], p["acc"], p["cov"], p["oth"], p["val"] = [np.pad(v, side) for v in (p["al"], hm, p["acc"], p["cov"], p["oth"], p["val"])]
        p["acc"] = np.maximum(p["acc"], m * (1 - p["al"]))
        p["hm"] = np.maximum(p["hm"], m)
        d = pad if lf else 0
        b = [b[0] + d - (0.8 * w0 if lf else 0), b[1], b[2] + d + (0 if lf else 0.8 * w0), b[3]]
        p["head"] = {"box": b, "kps": {n_: (v[0] + d, *v[1:]) for n_, v in p["head"]["kps"].items()} if p["head"].get("kps") else None}
        c = p["crop"]
        p["crop"] = (c[0] - d / p["sx"], *c[1:]) if lf else (c[0], c[1], c[2] + pad / p["sx"], c[3])
        p["longer"] = p.get("longer", []) + [nm]
    return p


def _pupils(S, eyes, hh):
    """Small holes of the pet's mask at its eyes (SAM leaves out the pupils of big eyes) are filled: the background must not shine through them."""
    h = ndi.binary_fill_holes(S >= 0.5) & (S < 0.5)
    if not eyes or not h.any():
        return S
    lab, n = ndi.label(h)
    sz = np.bincount(lab.ravel())[1:]
    cen = ndi.center_of_mass(h, lab, range(1, n + 1))
    ok = np.array([False] + [s < 0.02 * hh * hh and min(math.hypot(y - v, x - u) for u, v in eyes) < 0.09 * hh for s, (y, x) in zip(sz, cen)])
    return np.where(ndi.binary_dilation(ok[lab], iterations=3), 1.0, S).astype(np.float32) if ok.any() else S


def _lid(c, wear):
    """What hides the top of the head (a hat, a hand on it): its mask, or None."""
    h = c.get("head")
    if not h or h.get("m") is None:
        return None
    x0, y0, x1, y1 = h["b"]
    s = max(x1 - x0, y1 - y0)
    rim = ndi.binary_dilation(h["m"], iterations=max(2, int(0.03 * s))) & ~h["m"]
    rim[int(max(0, (y0 + 0.5 * (y1 - y0)))) :] = False
    out = None
    for a in wear:
        if a["noun"] not in ("hat", "hand"):
            continue
        m = a["soft"] > 0.5
        t = np.nonzero(rim & m)
        if (
            len(t[0])
            and max(np.ptp(t[1]), np.ptp(t[0])) > (0.28 if a["noun"] == "hat" else 0.16) * s
            and np.nonzero(m)[0].mean() < y0 + 0.5 * (y1 - y0)
        ):
            out = a["soft"] if out is None else np.maximum(out, a["soft"])
    return out


def body_light(p):
    """The body around the head on the photo: (share of white fur, share of black fur, share of whitish fur for the light of this photo), None when hardly any is visible."""
    h = p.get("head")
    hm = p["hm"] if p["hm"] is not None else 0 * p["al"]
    b = (p["al"] > 0.8) & (hm < 0.3)
    if not h:
        return None
    x0, y0, x1, y1 = h["box"]
    s = max(x1 - x0, y1 - y0)
    yy, xx = np.ogrid[: b.shape[0], : b.shape[1]]
    b &= (xx > x0 - 0.7 * s) & (xx < x1 + 0.7 * s) & (yy > y0 - 0.3 * s) & (yy < y1 + s)
    if b.sum() < 0.10 * s * s:
        return None
    v = p["rgb"][b][:: max(1, int(b.sum()) // 20000)]
    hi, lo = v.max(1), v.min(1)
    top = np.percentile(p["rgb"][p["al"] > 0.8].max(1)[::7], 96)
    return float(((hi > 158) & (hi - lo < 46)).mean()), float((hi < 62).mean()), float(((hi > max(70.0, 0.62 * top)) & (hi - lo < 0.27 * hi)).mean())


def same_fur(p):
    """Has the body around the head the colour of the head? None when too little of it is visible."""
    h = p.get("head")
    hm = p["hm"]
    if not h or hm is None:
        return None
    x0, y0, x1, y1 = h["box"]
    s = max(x1 - x0, y1 - y0)
    b = (p["al"] > 0.8) & (hm < 0.3)
    hd = (p["al"] > 0.8) & (hm > 0.7)
    yy, xx = np.ogrid[: b.shape[0], : b.shape[1]]
    b &= (xx > x0 - 0.7 * s) & (xx < x1 + 0.7 * s) & (yy > y0 - 0.3 * s) & (yy < y1 + s)
    if b.sum() < 0.10 * s * s or hd.sum() < 200:
        return None
    lab = lambda m: np.median(_lab(p["rgb"][m][:: max(1, int(m.sum()) // 20000)]), 0)
    d = lab(b) - lab(hd)
    a, c = lab(b), lab(hd)
    ca, cc = math.hypot(a[1], a[2]), math.hypot(c[1], c[2])
    same_dye = (
        min(ca, cc) > 10
        and 0.65 < ca / cc < 1.55
        and abs(d[0]) < 26
        and abs((math.degrees(math.atan2(a[2], a[1]) - math.atan2(c[2], c[1])) + 180) % 360 - 180) < 9
    )
    return bool(abs(d[0]) < 9 and math.hypot(d[1], d[2]) < 5 or same_dye)  # the same brown, only in more or less light


def _lab(rgb):
    v = np.clip(np.asarray(rgb, np.float64) / 255, 0, 1)
    v = (
        np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
        @ np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]).T
        / np.array([0.95047, 1.0, 1.08883])
    )
    f = np.where(v > 0.008856, np.cbrt(v), 7.787 * v + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def daylight(rgb, t, strength=0.9):
    """The picture with the light changed so that the Lab colour t becomes a neutral white of the same lightness."""
    fy = (t[0] + 16) / 116
    f = np.array([fy + t[1] / 500, fy, fy - t[2] / 200])
    x = np.where(f > 0.206893, f**3, (f - 16 / 116) / 7.787) * np.array([0.9505, 1.0, 1.089])
    w = np.maximum(x @ np.array([[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.2040], [-0.4986, 0.0415, 1.0570]]), 0.02)
    g = np.clip(x[1] / w, 0.5, 2.0) ** strength
    v = np.clip(rgb / 255.0, 0, 1)
    v = np.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92) * g
    v = v.clip(0, 1)
    return (255 * np.where(v > 0.0031308, 1.055 * v ** (1 / 2.4) - 0.055, 12.92 * v)).astype(np.float32)


def relight(rgb, t, u, strength=1.0):
    """The picture with the light changed so that the Lab colour t turns into the Lab colour u."""

    def lin(v):
        fy = (v[0] + 16) / 116
        f = np.array([fy + v[1] / 500, fy, fy - v[2] / 200])
        x = np.where(f > 0.206893, f**3, (f - 16 / 116) / 7.787) * np.array([0.9505, 1.0, 1.089])
        return np.maximum(x @ np.array([[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.2040], [-0.4986, 0.0415, 1.0570]]), 0.01)

    g = np.clip(lin(u) / lin(t), 0.5, 1.8) ** strength
    v = np.clip(rgb / 255.0, 0, 1)
    v = (np.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92) * g).clip(0, 1)
    return (255 * np.where(v > 0.0031308, 1.055 * v ** (1 / 2.4) - 0.055, 12.92 * v)).astype(np.float32)


def _close(m, r):
    r = int(max(1, r))
    pad = np.pad(m, r + 2)
    d = ndi.distance_transform_edt(~pad) <= r
    return (ndi.distance_transform_edt(d) > r)[r + 2 : -(r + 2), r + 2 : -(r + 2)] | m


def _gaps(c):
    """Thin things across the pet (bars, straw): a narrow closing, but not the notch between the ears."""
    b = c["head"]["b"] if c.get("head") else None
    r = 0.035 * max(b[2] - b[0], b[3] - b[1]) if b else 3
    return _close(c["m"], min(16, max(2, r))) & ~c["m"]


def _hull(c):
    """(where a thing in front hides the pet: narrow gaps such as a collar, holes, the convex face; the same a bit wider)"""
    m = c["m"]
    b = c["head"]["b"] if c.get("head") else None
    r = min(60, max(3, 0.14 * max(b[2] - b[0], b[3] - b[1]) if b else 0.05 * math.sqrt(m.sum())))
    out = ndi.binary_fill_holes(_close(m, r))
    if b:
        ph = 0.05 * (b[3] - b[1])
        x0, y0, x1, y1 = [int(round(v)) for v in (max(0, b[0]), max(0, b[1] - ph), min(m.shape[1], b[2]), min(m.shape[0], b[3] + ph))]
        src = c["head"]["m"] if c["head"].get("m") is not None else m
        sub = src[y0:y1, x0:x1]
        if sub.sum() > 30:
            from scipy.spatial import ConvexHull

            try:
                yy, xx = np.nonzero(sub)
                H_ = ConvexHull(np.stack([xx, yy], 1)[:: max(1, len(xx) // 4000)])
                gy, gx = np.mgrid[: sub.shape[0], : sub.shape[1]]
                ins = np.ones(sub.shape, bool)
                for a, bb, cc in H_.equations:
                    ins &= (a * gx + bb * gy + cc) <= 0.5
                out = out.copy()
                out[y0:y1, x0:x1] |= ins
            except Exception:
                pass
    return out, ndi.binary_dilation(out, iterations=max(2, int(0.35 * r)))


# ---------------------------------------------------------------- geometry of one head
def eye_roll(kps, box):
    if not kps:
        return None
    ea, eb = kps["eye_a"], kps["eye_b"]
    if min(ea[2], eb[2]) < 2.5:
        return None
    d = math.hypot(eb[0] - ea[0], eb[1] - ea[1])
    hs = max(box[2] - box[0], box[3] - box[1])
    if d < 0.16 * hs:
        return None
    no = kps["nose"]
    if no[2] >= 2.5:  # the nose lies between the eyes, about as far from both
        ux, uy = (eb[0] - ea[0]) / d, (eb[1] - ea[1]) / d
        t = ((no[0] - ea[0]) * ux + (no[1] - ea[1]) * uy) / d
        da, db = math.hypot(no[0] - ea[0], no[1] - ea[1]), math.hypot(no[0] - eb[0], no[1] - eb[1])
        if not -0.25 < t < 1.25 or max(da, db) > 2.2 * max(1.0, min(da, db)):
            return None
    return math.degrees(math.atan2(eb[1] - ea[1], eb[0] - ea[0]))


def face_up(kps):
    ea, eb, no = kps["eye_a"], kps["eye_b"], kps["nose"]
    return math.degrees(math.atan2((ea[0] + eb[0]) / 2 - no[0], -((ea[1] + eb[1]) / 2 - no[1])))


def frame(p, level=True, more=0.0):
    """Levelling turn and the head's box after it."""
    al, head = p["al"], p["head"]
    ys, xs = np.nonzero(np.maximum(al, p["acc"]) > 0.5)
    if len(xs) < 50:
        return None
    if head:
        hb, kps = list(head["box"]), head.get("kps")
    else:
        hb, kps = [xs.min(), ys.min(), xs.max() + 1, ys.min() + 0.6 * (ys.max() + 1 - ys.min())], None
    roll = eye_roll(kps, hb) if kps else None
    turn = 0.0
    if level and roll is not None:
        r = roll
        up = face_up(kps)
        if abs(up) > 100:
            r = roll + 180 if roll < 0 else roll - 180
        lim = 60.0 if p.get("species") in SIDE_EYED else ROLL_KEEP  # eyes on the sides: their line says little
        if abs(r) > lim:
            turn = -(r - math.copysign(ROLL_KEEP, r))
    turn += more
    cx, cy = (hb[0] + hb[2]) / 2, (hb[1] + hb[3]) / 2
    t = math.radians(turn)
    c, s = math.cos(t), math.sin(t)
    b2 = list(hb)
    if turn:
        src = p["hm"] > 0.5 if p["hm"] is not None else None
        if src is None or src.sum() < 50:
            src = np.zeros(al.shape, bool)
            src[int(max(0, hb[1])) : int(hb[3]), int(max(0, hb[0])) : int(hb[2])] = True
            src &= al > 0.5
        Y, X = np.nonzero(src)
        rx, ry = cx + c * (X - cx) - s * (Y - cy), cy + s * (X - cx) + c * (Y - cy)
        if len(X) > 50:
            q = np.percentile(rx, [0.5, 99.5]).tolist() + np.percentile(ry, [0.5, 99.5]).tolist()
            b2 = [q[0], q[2], q[1], q[3]]
    nose = None
    if kps and kps["nose"][2] >= 2.5:
        X, Y = kps["nose"][:2]
        nose = float(
            (cx + c * (X - cx) - s * (Y - cy) - (b2[0] + b2[2]) / 2) / max(1.0, b2[2] - b2[0])
        )  # how far to the side it looks: 0 = straight at us
    x0, y0, x1, y1 = p["crop"]
    ph = [hb[0] / p["sx"] + x0, hb[1] / p["sy"] + y0, hb[2] / p["sx"] + x0, hb[3] / p["sy"] + y0]
    return {"turn": turn, "roll": roll, "c": c, "s": s, "cx": cx, "cy": cy, "box": b2, "photo": ph, "nose": nose}


# ---------------------------------------------------------------- placement
def layout(frames, w=W, h=H, single_h=0.46, top=0.07):
    """frames: head frames left to right. -> [{"hh": head height px, "x": centre px, "y": head top px, "z": order}]"""
    n = len(frames)
    asp = [(fr["box"][2] - fr["box"][0]) / max(1.0, fr["box"][3] - fr["box"][1]) for fr in frames]
    if n == 1:
        hh = min(single_h * h, 0.80 * w / asp[0])
        return [{"hh": hh, "x": 0.5 * w, "y": top * h, "z": 0}]
    size = [math.sqrt(_area(fr["photo"])) for fr in frames]
    mx = max(size)
    rel = [min(1.0, max(0.82, (s / mx) ** 0.5)) for s in size]
    cyp = [(fr["photo"][1] + fr["photo"][3]) / 2 for fr in frames]
    order = sorted(range(n), key=lambda i: cyp[i] - 0.35 * size[i])  # higher and bigger = back row
    out = [None] * n
    if n == 2:  # a diagonal: the front head may cover the other one's shoulder, never its face
        hi = order[0]
        a = [min(0.41 * h * rel[i], 0.60 * w / asp[i]) for i in range(2)]
        ww = [a[i] * asp[i] for i in range(2)]
        k = min(1.0, 1.06 * w / sum(ww))
        a = [v * k for v in a]
        ww = [v * k for v in ww]
        gap = w - ww[0] - ww[1]
        m = min(0.05 * w, max(0.02 * w, 0.3 * gap))
        xs = [m + ww[0] / 2, w - m - ww[1] / 2]
        lap = max(0.0, xs[0] + ww[0] / 2 - (xs[1] - ww[1] / 2)) / w
        y0 = 0.062 * h
        y1 = min(max(y0 + (0.13 + 0.8 * lap) * h, h - 2.02 * a[1 - hi] * 1.12), y0 + 0.26 * h)
        for i in range(2):
            out[i] = {"hh": a[i], "x": xs[i], "y": y0 if i == hi else y1, "z": 0 if i == hi else 1}
        return out
    rows, base, step = {
        3: ([order[:1], order[1:]], 0.345, 0.350),
        4: ([order[:2], order[2:]], 0.315, 0.350),
        5: ([order[:2], order[2:]], 0.285, 0.345),
    }.get(n, ([order[:3], order[3:]], 0.270, 0.330))
    for z, row in enumerate(rows):
        row = sorted(row)
        a = [min(base * h * rel[i], 1.12 * w / (len(row) + 0.35) / asp[i]) for i in row]
        ww = [a[q] * asp[row[q]] for q in range(len(row))]
        k = min(1.0, 1.04 * w / sum(ww))
        a = [v * k for v in a]
        ww = [v * k for v in ww]
        free = w - sum(ww)
        xs = []
        g = free / (len(row) + 1)
        x = g
        for v in ww:
            xs.append(x + v / 2)
            x += v + g
        for q, i in enumerate(row):
            out[i] = {"hh": a[q], "x": xs[q], "y": (0.05 + z * step) * h + (max(a) - a[q]) * 0.5, "z": z}
    return out


def even(boxes, spans, kinds):
    """Wide hanging ears make a head box large and the face in it small. Pets of one kind meet halfway: between equal boxes and equal distances of the eyes.
    boxes: painted heads, spans: distance of their eyes (or None), kinds: species -> how large each box may be compared with the others"""
    if len(set(kinds)) > 1 or not all(spans):
        return [1.0] * len(boxes)
    r = np.array([s / math.sqrt(_area(b)) for s, b in zip(spans, boxes)])
    f = (np.exp(np.log(r).mean()) / r) ** 0.5
    return (f.clip(0.9, 1.12)).tolist()


def together(asp, frames, w=W, h=H, big=None):
    """Places for two or three painted heads that all look at us: every pet equally large. asp: width / height of the painted heads, left to right -> [head box], rows"""
    n = len(asp)
    area = [math.sqrt(_area(fr["photo"])) for fr in frames]
    cy = [(fr["photo"][1] + fr["photo"][3]) / 2 for fr in frames]
    big = big or [1.0] * n
    box = lambda cx, top, e, i: [cx - e * math.sqrt(asp[i]) / 2, top, cx + e * math.sqrt(asp[i]) / 2, top + e / math.sqrt(asp[i])]
    if n == 2:  # side by side, the one that is higher on the photo a little higher
        wide = sum(b * math.sqrt(a) for a, b in zip(asp, big))
        e = min(0.45 * w, 0.93 * w / wide, 0.44 * h * min(math.sqrt(a) / b for a, b in zip(asp, big)))
        gap = (w - e * wide) / 3
        c0, c1 = gap + e * big[0] * math.sqrt(asp[0]) / 2, w - gap - e * big[1] * math.sqrt(asp[1]) / 2
        d = float(np.clip((cy[0] - cy[1]) / max(area), -1, 1)) * 0.05 * h  # > 0: the left one sits lower
        mid = 0.335 * h
        hh = [e * b / math.sqrt(a) for a, b in zip(asp, big)]
        top = [mid + d / 2 - hh[0] / 2, mid - d / 2 - hh[1] / 2]
        up = 0.055 * h - min(top)
        top = [t + max(0.0, up) for t in top]
        return [box(c0, top[0], e * big[0], 0), box(c1, top[1], e * big[1], 1)], [0, 0]
    order = sorted(range(n), key=lambda i: cy[i] - 0.35 * area[i])  # three: the highest one behind, in the middle
    back, front = order[0], sorted(order[1:])
    e = min(0.38 * w, 0.93 * w / sum(math.sqrt(asp[i]) for i in front), 0.31 * h * math.sqrt(min(asp)))
    ww = [e * math.sqrt(asp[i]) for i in front]
    gap = (w - sum(ww)) / 3
    out = [None] * n
    out[back] = box(w / 2, 0.05 * h, e, back)
    low = 0.05 * h + 0.88 * e / math.sqrt(asp[back])
    out[front[0]], out[front[1]] = box(gap + ww[0] / 2, low, e, front[0]), box(w - gap - ww[1] / 2, low, e, front[1])
    return out, [0 if i == back else 1 for i in range(n)]


def whole_pet(p, fr, bg, side=1024):
    """The pet as far as the photo shows it, upright, collars covered with fur, everything else in the background colour. The painter's first picture when the head is to
    be turned to the front: it is not laid out like the portrait, so that the pose is not copied."""
    a = p["al"] > 0.5
    ys, xs = np.nonzero(a)
    c, s, cx, cy = fr["c"], fr["s"], fr["cx"], fr["cy"]
    X, Y = cx + c * (xs - cx) - s * (ys - cy), cy + s * (xs - cx) + c * (ys - cy)
    x0, x1, y0, y1 = X.min(), X.max(), Y.min(), Y.max()
    b = fr["box"]
    x0, y0, x1, y1 = min(x0, b[0]), min(y0, b[1]), max(x1, b[2]), max(y1, b[3])
    head = max(b[2] - b[0], b[3] - b[1])
    if max(x1 - x0, y1 - y0) > 3.2 * head:  # a small head on a long body: the part around the head
        m = 1.6 * head
        hx, hy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        cx_ = float(np.clip(hx, x0 + m, x1 - m)) if x1 - x0 > 2 * m else (x0 + x1) / 2
        cy_ = float(np.clip(hy, y0 + m, y1 - m)) if y1 - y0 > 2 * m else (y0 + y1) / 2
        x0, x1, y0, y1 = max(x0, cx_ - m), min(x1, cx_ + m), max(y0, cy_ - m), min(y1, cy_ + m)
    S = 0.94 * side / max(x1 - x0, y1 - y0)
    return levelled(
        p, fr, {"hh": S * (b[3] - b[1]), "x": side / 2 + S * ((b[0] + b[2]) / 2 - (x0 + x1) / 2), "y": side / 2 + S * (b[1] - (y0 + y1) / 2)}, bg, side, side
    )[0]


# ---------------------------------------------------------------- drawing
def _affine(arr, M, size, order=Image.BICUBIC):
    return np.asarray(
        Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8)).transform(size, Image.AFFINE, tuple(M.reshape(-1)), order), np.float32
    )


def warp(p, fr, S, tx, ty, w, h):
    """Pet pixels, alpha, cover mask and head mask on a w x h canvas: canvas = S * R(crop) + t."""
    Ri = np.array([[fr["c"], fr["s"]], [-fr["s"], fr["c"]]], np.float64)
    ctr = np.array([fr["cx"], fr["cy"]])
    A = Ri / S
    b = -A @ np.array([tx, ty]) + ctr - Ri @ ctr
    rgb, ch = p["rgb"], [p["al"], p["acc"], p["hm"] if p["hm"] is not None else np.zeros_like(p["al"])]
    f = 1.0
    if S < 0.75:  # antialias before shrinking
        size = (max(1, round(rgb.shape[1] * S / 0.95)), max(1, round(rgb.shape[0] * S / 0.95)))
        f = size[0] / rgb.shape[1]
        rgb = np.asarray(Image.fromarray(rgb.round().clip(0, 255).astype(np.uint8)).resize(size, Image.LANCZOS), np.float32)
        ch = [np.asarray(Image.fromarray(c.astype(np.float32)).resize(size, Image.BILINEAR), np.float32) for c in ch]
    M = np.concatenate([A * f, (b * f)[:, None]], 1)
    m3 = _affine(np.stack(ch, -1) * 255, M, (w, h), Image.BILINEAR) / 255
    return _affine(rgb, M, (w, h)), m3[..., 0], m3[..., 1], m3[..., 2]


def draw(src, al, acc, hm, hb, w, h, wide=0.80, chest=True, tight=None, species=None, bare=False, nose=None, coat=None):
    """One pet as (colour, alpha) of a bust: head + what lies below falling shoulders; covered or missing parts get the nearest fur, blurred."""
    q = 4 if max(w, h) > 600 else 2
    W2, H2 = (w + q - 1) // q, (h + q - 1) // q  # masks and fills are smooth: work small
    dn = lambda m: np.asarray(Image.fromarray(m.astype(np.float32)).resize((W2, H2), Image.BOX), np.float32)
    up = lambda m: np.asarray(Image.fromarray(m.astype(np.float32)).resize((w, h), Image.BILINEAR), np.float32)
    a, k, hd = dn(al), dn(acc), dn(hm)
    x0, y0, x1, y1 = [v / q for v in hb]
    hh, hw = y1 - y0, x1 - x0
    e = float(np.clip(hw, EMIN.get(species, 0.80) * hh, 1.25 * hh))
    cx = (x0 + x1) / 2
    yy, xx = np.arange(H2, dtype=np.float32)[:, None], np.arange(W2, dtype=np.float32)[None]
    ring = ndi.binary_fill_holes(k > 0.35) & (k <= 0.35)
    if ring.any():  # dark lenses inside the frame of glasses go with the frame
        lab, n = ndi.label(ring)
        inn = np.isin(lab, [i for i in range(1, n + 1) if a[lab == i].mean() < 0.6 and (lab == i).sum() < 0.15 * hh * hw])
        if inn.any():
            inn = ndi.binary_dilation(inn, iterations=2)
            k = np.maximum(k, inn)
            a = np.where(inn, 0, a)
            al = al * (1 - up(inn.astype(np.float32)))
    lab, n = ndi.label(hd >= 0.4)  # specks of the head mask would grow into blobs beside the head
    if n > 1:
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        hd = np.where((hd >= 0.4) & (sz < 0.03 * sz.max())[lab], 0, hd)
    if hd.max() > 0.5:
        hk = np.clip(1.6 - ndi.distance_transform_edt(hd < 0.4) / (0.035 * hh), 0, 1)
    else:
        hk = ((np.abs(xx - cx) < 0.55 * hw) & (yy > y0 - 0.03 * hh) & (yy < y1)).astype(np.float32)
    body = (a > 0.6) & (hk < 0.5)
    body0 = ndi.binary_erosion(body, iterations=max(1, int(0.012 * hh)))
    # the neck: where the body meets the head (beside the jaw in a profile), else under the head
    nb = body & (yy > y0 + 0.50 * hh) & (yy < y1 + 0.20 * hh) & (np.abs(xx - cx) < 0.5 * hw + 0.45 * hh)
    xn = float(np.median(np.nonzero(nb)[1])) if nb.sum() > 0.04 * hh * hw else cx
    far_n = 0.55 if nose is None else min(0.55, 0.15 + 1.1 * abs(nose))
    xn = float(np.clip(xn, cx - far_n * hw, cx + far_n * hw))  # a face seen from the front has its neck below
    lim = np.clip((yy - (y0 + 0.50 * hh + 0.80 * np.maximum(0, np.abs(xx - xn) - 0.62 * e))) / (0.06 * hh) + 0.5, 0, 1)  # falling shoulders
    if tight:
        lim = lim * np.clip((tight * e - np.abs(xx - xn)) / (0.12 * e) + 1, 0, 1)
    low_b = body & (np.abs(xx - xn) < 1.2 * e)
    crouch = species in CROUCH and (not low_b.any() or np.nonzero(low_b)[0].max() < y1 + 0.55 * hh)
    if crouch:
        lim = (
            lim * np.clip((0.90 * e - np.abs(xx - xn)) / (0.12 * e) + 1, 0, 1) * np.clip((y1 - 0.08 * hh - yy) / (0.06 * hh) + 1, 0, 1)
        )  # its feet and belly line give way to the chest
    raw, rk = al, np.maximum(dn(al), 1e-3)
    keep = np.maximum(lim, hk)
    a = a * keep
    al = al * up(keep)
    solid = a > 0.6
    er = ndi.binary_erosion(solid, iterations=max(1, int(0.012 * hh)))
    if er.sum() < 30:
        er = solid
    if er.sum() < 10:
        return src, al
    low = body & (keep > 0.5) & (yy > y1) & (yy < y1 + hh)
    cl = float(np.clip(np.median(np.nonzero(low)[1]), cx - (far_n + 0.15) * hw, cx + (far_n + 0.15) * hw)) if low.sum() > 0.05 * hh * hw else xn
    yj = y1 - 0.22 * hh
    t = np.clip((yy - yj) / max(1.0, 1.05 * hh), 0, 1)
    t = t * t * (3 - 2 * t)
    cen = xn + (cl - xn) * t
    nk = 0.58 if crouch else 0.36
    half = nk * e + (max(wide, 0.86 if crouch else 0) * e - nk * e) * t
    half = half * np.sqrt(np.clip(1 - ((yj + 0.30 * hh - yy) / (0.30 * hh)).clip(0, 1) ** 2, 0, 1))  # the nape is round, no corner beside the cheek
    S = (np.abs(xx - cen) <= half) & (yy >= yj) if chest else np.zeros((H2, W2), bool)
    fillm = (k > 0.35) & (keep > 0.4)
    if not ((S | fillm) & (a < 0.9)).any():
        return src, al
    small = np.stack([dn(src[..., i] * raw) for i in range(3)], -1) / rk[..., None]
    base = er & (yy > y1 - 0.02 * hh) & (np.abs(xx - cen) < 1.2 * half)
    base = base if base.sum() > 0.04 * hh * hw else er & (yy > y0 + 0.62 * hh)
    if bare and body0.sum() > 0.05 * hh * hw and (crouch or (base & body).sum() < 0.04 * hh * hw):
        base = body0  # the chest gets the colours of the body, not of the face
    base = base if base.sum() > 10 else er

    def near(m):
        i = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True)
        return small[i[0], i[1]]

    d = ndi.distance_transform_edt(~base)
    far = np.clip((d - 0.10 * hh) / (0.9 * hh), 0, 1)[..., None] * 0.65
    far = np.maximum(far, 0.75) if bare and crouch else far
    mean = np.median(small[base], 0)
    low_c = _snap(near(base) * (1 - far) + mean * far, small[er | base])
    low_c = (
        BT.paint(np.stack([ndi.gaussian_filter(low_c[..., i], 0.05 * hh) for i in range(3)], -1), coat, yy, xx, cen, half, hh, y1, nose)
        if coat
        else low_c
    )
    face = (yy < y1 - 0.02 * hh)[..., None]
    fc = np.where(face, near(er), low_c)
    sg = 0.07 * hh
    fc = np.stack([ndi.gaussian_filter(fc[..., i], (sg * 0.7, sg)) for i in range(3)], -1)
    soft = np.maximum(ndi.gaussian_filter(S.astype(np.float32), 0.02 * hh), ndi.gaussian_filter(fillm.astype(np.float32), 0.008 * hh))
    so = up(soft) * (1 - al)
    if bare:  # only the head keeps its pixels: no legs, no humps beside it
        cov = (k > 0.35) & (np.abs(xx - cx) < 0.56 * hw) & (yy > y0 - 0.03 * hh) & (yy < y1 + 0.03 * hh)
        m = ndi.binary_fill_holes(_smooth((hk > 0.5) | cov, max(1, int(0.030 * hh))))
        m = np.where(yy > y0 + 0.42 * hh, _stubs(m, max(1, int(0.055 * hh))), m)
        m = _blunt(m, (yy > y0 + 0.50 * hh) & (np.abs(xx - cx) > 0.28 * hw), max(2, int(0.080 * hh)), xx < cx)
        dist = ndi.distance_transform_edt(~m).astype(np.float32)
        hs = np.clip(1.6 - dist / (0.035 * hh), 0, 1)
        al = al * _tufts(src, up(dist) * q, 0.035 * hh * q)
        bust = up(
            np.maximum(
                ndi.gaussian_filter((S & (yy > y0 + 0.55 * hh)).astype(np.float32), 0.02 * hh),
                ndi.gaussian_filter((fillm & (hs > 0.4)).astype(np.float32), 0.008 * hh),
            )
        )
        so = bust * (1 - al)
        if fillm.any():
            zone = up(ndi.binary_dilation(fillm, iterations=max(2, int(0.02 * hh))).astype(np.float32)) > 0.5
            r_ = 2 * int(0.012 * hh * q) + 3
            so = np.where(
                zone, np.maximum(so, ndi.grey_closing(al + so, size=(r_, r_)).clip(0, 1) - al), so
            )  # no light line around what was taken away
        lab, n = ndi.label(dn(np.maximum(al, so)) > 0.2)  # loose bits of background beside the head
        if n > 1:
            sz = np.bincount(lab.ravel())
            sz[0] = 0
            ok = sz >= min(sz.max(), 0.05 * hh * hw)
            ok[0] = False
            on = up(ndi.binary_dilation(ok[lab], iterations=2))
            al, so = al * on, so * on
    fc = np.stack([up(fc[..., i]) for i in range(3)], -1)
    oa = al + so
    return (src * al[..., None] + fc * so[..., None]) / np.maximum(oa, 1e-4)[..., None], oa


def _smooth(m, r):
    """Drops thin or dangling bits of a mask."""
    k = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r + 0.3
    o = ndi.binary_opening(np.pad(m, r + 1), structure=k)[r + 1 : -r - 1, r + 1 : -r - 1]
    lab, n = ndi.label(o)
    if n > 1:
        o = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    return ndi.binary_dilation(o, iterations=max(1, r // 2)) & m if o.any() else m


def _stubs(m, r):
    """Drops what is thinner than 2r (a bit of the back seen beside the cheek, a claw), keeps every bigger part: hanging ears."""
    k = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r + 0.3
    o = ndi.binary_opening(np.pad(m, r + 1), structure=k)[r + 1 : -r - 1, r + 1 : -r - 1]
    return ndi.binary_dilation(o, iterations=max(1, r // 2)) & m


def _blunt(m, zone, r, left):
    """An ear or a cheek cut off by a table edge ends in sharp corners: they become round. Nothing changes where too much would go (thin ears)."""
    k = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r + 0.3
    o = ndi.binary_opening(np.pad(m, r + 1, mode="edge"), structure=k)[r + 1 : -r - 1, r + 1 : -r - 1]
    out = m.copy()
    for side in (left, ~left):
        z = zone & side
        if (o & z).sum() > 0.80 * (m & z).sum():
            out = np.where(z, o & m, out)
    return out


def _tufts(src, dist, w):
    """Where the head ends in its own fur (the back or the chest behind it) the cut follows the hairs instead of a smooth line. dist: pixels outside the head, w: width of the soft edge"""
    g = src @ np.array([0.3, 0.59, 0.11], np.float32)
    d = ndi.gaussian_filter(g, 0.05 * w) - ndi.gaussian_filter(g, 0.45 * w)
    z = d / (np.sqrt(ndi.gaussian_filter(d * d, 1.5 * w)) + 1.0)
    return np.clip(1.6 - (dist - 0.45 * w * np.clip(z, -1.8, 1.8) * np.clip(dist / (0.5 * w), 0, 1)) / w, 0, 1)


def _snap(c, fur, k=6, far=34.0):
    """Fill colours that are no real fur colour of this pet (pink feet, a hand, a dress tint) move to the nearest one that is."""
    f = fur[:: max(1, len(fur) // 3000)].astype(np.float64)
    if len(f) < 60:
        return c
    from scipy.cluster.vq import kmeans2

    o = np.argsort(f.sum(1))
    cen, lab = kmeans2(f, f[o[np.linspace(0.04 * len(f), 0.96 * len(f), k).astype(int)]], iter=8, minit="matrix", missing="warn")
    n = np.bincount(lab, minlength=k) / len(f)
    cen = cen[(n >= 0.06) & np.isfinite(cen).all(1)]
    if not len(cen):
        return c
    p = c.reshape(-1, 3)
    lo, hi = cen.min(0), cen.max(0)
    d = np.linalg.norm(p[:, None] - cen[None], axis=2)
    j = d.argmin(1)
    m = d[np.arange(len(p)), j]
    t = np.clip((m - far) / far, 0, 1)[:, None]
    return (p * (1 - t) + cen[j] * t).reshape(c.shape).astype(np.float32)


def place(fr, pl):
    b = fr["box"]
    S = pl["hh"] / max(8.0, b[3] - b[1])
    tx, ty = pl["x"] - S * (b[0] + b[2]) / 2, pl["y"] - S * b[1]
    return S, tx, ty, [S * b[0] + tx, S * b[1] + ty, S * b[2] + tx, S * b[3] + ty]


def _head_map(fr, head_px=768):
    b = fr["box"]
    S = head_px / (max(b[2] - b[0], b[3] - b[1]) * 1.18)
    return S, head_px / 2 - S * (b[0] + b[2]) / 2, head_px / 2 - S * (b[1] + b[3]) / 2


def closeup(p, fr, bg, head_px=768):
    """levelled() around the head alone, exactly over the cut-out close-up of compose()."""
    b = fr["box"]
    S = head_px / (max(b[2] - b[0], b[3] - b[1]) * 1.18)
    hh = S * (b[3] - b[1])
    return levelled(p, fr, {"hh": hh, "x": head_px / 2, "y": head_px / 2 - hh / 2}, bg, head_px, head_px)[0]


def calm_eyes(p, fr, hd, eyes, head_px=768):
    """Flash light in the eyes of a dog or a cat (a white or pink glow): the pupils of p["rgb"] become dark again. eyes: masks on the head close-up hd. -> True if whole eyes were changed, "pupils" if only the pupils were, else False"""
    if p.get("species") not in ("dog", "cat") or not eyes:
        return False
    n = eyes[0].shape[0]
    sm = np.stack([np.asarray(Image.fromarray(hd[..., c].astype(np.float32)).resize((n, n), Image.BOX)) for c in range(3)], -1)
    hit = []
    for m in eyes[:2]:
        me = ndi.binary_erosion(m) if m.sum() > 60 else m
        if not me.any():
            continue
        px = sm[me]
        r, g, b = np.median(px, 0)
        white = (px.min(1) > 200).mean()
        if r - g >= 15 and b >= g and r > 90 or white > 0.30 and (p["species"] == "dog" or b >= g - 8):
            hit.append((m, False))
            continue
        cy, cx = ndi.center_of_mass(m)
        e = math.sqrt(m.sum() / math.pi)
        yy, xx = np.mgrid[:n, :n]
        far = np.hypot(yy - cy, xx - cx) / max(e, 1.0)
        core, rim = m & (far < 0.5), m & (far > 0.65)
        if core.sum() < 6 or rim.sum() < 6:
            continue
        c, o = np.median(sm[core], 0), np.median(
            sm[rim], 0
        )  # a pupil is dark; one that shines blue or green inside an iris of another colour is the flash
        if (
            c.max() > 70
            and c[2] - c[0] > 15
            and o[2] - o[0] < 10
            or p["species"] == "dog"
            and c.max() > 90
            and c[1] - c[0] > 20
            and o.max() < c.max() - 25
        ):
            hit.append((m, True))
    if not hit:
        return False
    if p["species"] == "dog":
        hit += [(m, True) for m in eyes[:2] if not any(m is x for x, _ in hit)]  # the flash is in both eyes
    good = [m for m in eyes[:2] if not any(m is x for x, _ in hit)]
    own = None
    if p["species"] == "cat" and len(good) == 1:
        cy, cx = ndi.center_of_mass(good[0])
        yy, xx = np.mgrid[:n, :n]
        far = np.hypot(yy - cy, xx - cx) / max(math.sqrt(good[0].sum() / math.pi), 1.0)
        z = good[0] & (far > 0.45) & (far < 0.95)
        own = np.median(sm[z], 0) if z.sum() >= 8 else None
    S, tx, ty = _head_map(fr, head_px)
    q = n / head_px
    Rm = np.array([[fr["c"], -fr["s"]], [fr["s"], fr["c"]]])
    ctr = np.array([fr["cx"], fr["cy"]])
    F = S * Rm * q
    off = (S * (ctr - Rm @ ctr) + np.array([tx, ty])) * q
    h, w = p["al"].shape
    rgb = p["rgb"].copy()
    for m, pupil in hit:
        ys, xs = np.nonzero(m)
        e = max(2.0, 0.5 * math.sqrt(m.sum()))
        yy, xx = np.mgrid[:n, :n].astype(np.float32)
        light = np.exp(-((xx - xs.mean() + 0.30 * e) ** 2 + (yy - ys.mean() + 0.35 * e) ** 2) / (2 * (0.16 * e) ** 2))
        mv = lambda a: np.asarray(
            Image.fromarray(a.astype(np.float32)).transform(
                (w, h), Image.AFFINE, (F[0, 0], F[0, 1], off[0], F[1, 0], F[1, 1], off[1]), Image.BILINEAR
            ),
            np.float32,
        )
        disc = np.hypot(yy - ys.mean(), xx - xs.mean()) < 0.62 * math.sqrt(m.sum() / math.pi)
        if own is not None and not pupil:
            a = mv(ndi.gaussian_filter(ndi.binary_dilation(m).astype(np.float32), 0.6))[..., None]
            rgb = rgb * (1 - a) + own * a
            pupil = True  # the iris of the other eye
        a, l = mv(ndi.gaussian_filter((disc if pupil else ndi.binary_dilation(m)).astype(np.float32), 0.6))[..., None], mv(light)[..., None]
        rgb = rgb * (1 - a) + (np.array([40.0, 27.0, 21.0], np.float32) * (1 - l) + 235 * l) * a
    p["rgb"] = rgb
    return True if p["species"] == "dog" or own is None and not all(q for _, q in hit) else "pupils"


def hide(p, fr, m, head_px=768):
    """A thing in the mouth, m: its mask on the head close-up -> from now on it is something in front of the pet."""
    n = m.shape[0]
    S, tx, ty = _head_map(fr, head_px)
    q = n / head_px
    Rm = np.array([[fr["c"], -fr["s"]], [fr["s"], fr["c"]]])
    ctr = np.array([fr["cx"], fr["cy"]])
    F = S * Rm * q
    off = (S * (ctr - Rm @ ctr) + np.array([tx, ty])) * q
    h, w = p["al"].shape
    a = np.asarray(
        Image.fromarray(m.astype(np.float32)).transform((w, h), Image.AFFINE, (F[0, 0], F[0, 1], off[0], F[1, 0], F[1, 1], off[1]), Image.BILINEAR),
        np.float32,
    )
    p["cov"], p["acc"], p["al"] = np.maximum(p["cov"], a), np.maximum(p["acc"], a), p["al"] * (1 - a)


def compose(pets, frames, places, bg, w=W, h=H, head_px=768, heads=True, bare=False):
    """All pets on one canvas (back to front) + one levelled close-up per head."""
    bg = np.asarray(bg, np.float32)
    cv = np.broadcast_to(bg, (h, w, 3)).copy()
    n = len(frames)
    info, hds, lay = [None] * n, [], [None] * n
    for i in sorted(range(n), key=lambda i: places[i]["z"]):
        S, tx, ty, hb = place(frames[i], places[i])
        col, oa = draw(
            *warp(pets[i], frames[i], S, tx, ty, w, h),
            hb,
            w,
            h,
            wide=0.80 if n == 1 else 0.72,
            tight=None if n == 1 else 0.95,
            species=pets[i].get("species"),
            bare=bare,
            nose=frames[i].get("nose"),
            coat=pets[i].get("bust")
        )
        cv = col * oa[..., None] + cv * (1 - oa[..., None])
        lay[i] = oa
        info[i] = {"i": i, "hb": hb, "scale": S, "turn": frames[i]["turn"], "roll": frames[i]["roll"], "z": places[i]["z"]}
    for i in range(n if heads else 0):
        b = frames[i]["box"]
        hs = head_px / (max(b[2] - b[0], b[3] - b[1]) * 1.18)
        tx, ty = head_px / 2 - hs * (b[0] + b[2]) / 2, head_px / 2 - hs * (b[1] + b[3]) / 2
        hb = [hs * b[0] + tx, hs * b[1] + ty, hs * b[2] + tx, hs * b[3] + ty]
        col, oa = draw(
            *warp(pets[i], frames[i], hs, tx, ty, head_px, head_px),
            hb,
            head_px,
            head_px,
            species=pets[i].get("species"),
            bare=bare,
            nose=frames[i].get("nose"),
            coat=pets[i].get("bust")
        )
        hds.append(col * oa[..., None] + bg * (1 - oa[..., None]))
    return {"canvas": cv, "heads": hds, "layers": lay, "info": info}


def levelled(p, fr, pl, bg, w=W, h=H, bust=False):
    """The photo itself as the painter's reference: turned upright, the head where the plan wants it. Things in front of the pet get the colours of the fur beside
    them, other pets and what lies outside of the photo get the background colour. bust: also the body beside and above the head (a group has no room for it). -> picture, the pet's own fur on it (0..1), box of the head, how much of the chest is to be seen
    """
    S, tx, ty, hb = place(fr, pl)
    rgb, al, cov, show = warp({**p, "acc": p["cov"], "hm": p["val"] * (1 - np.clip((p["oth"] - 0.35) / 0.3, 0, 1))}, fr, S, tx, ty, w, h)
    hh, hw = hb[3] - hb[1], hb[2] - hb[0]
    if (cov > 0.3).sum() > 40:
        q = 4
        dn = lambda m: np.asarray(Image.fromarray(m.astype(np.float32)).resize((w // q, h // q), Image.BOX), np.float32)
        up = lambda m: np.asarray(Image.fromarray(m.astype(np.float32)).resize((w, h), Image.BILINEAR), np.float32)
        r = max(1, int(0.012 * hh / q))
        c = ndi.grey_dilation(dn(cov), size=(2 * r + 1,) * 2)
        a = dn(al) * (c < 0.1)
        fur = ndi.binary_erosion(a > 0.6, iterations=r)
        if fur.sum() > 60:
            sm = np.stack([dn(rgb[..., i]) for i in range(3)], -1)
            i = ndi.distance_transform_edt(~fur, return_distances=False, return_indices=True)
            f = sm[i[0], i[1]]
            sg = 0.03 * hh / q
            f = np.stack([ndi.gaussian_filter(f[..., j], sg) for j in range(3)], -1)
            m = up(np.clip(ndi.gaussian_filter(np.clip((c - 0.25) / 0.3, 0, 1), 0.7), 0, 1))[..., None]
            rgb = rgb * (1 - m) + np.stack([up(f[..., j]) for j in range(3)], -1) * m
            al = np.maximum(al * (1 - m[..., 0]), 0)
    if bust:
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        e = max(hw, 0.85 * hh)
        chin = hb[1] + 0.80 * hh
        half = 0.62 * e + np.clip(0.60 * (yy - chin), 0, 0.42 * e) if bust is True else 0.72 * e + np.clip(1.3 * (yy - chin), 0, 9 * e)
        show = show * np.clip((half - np.abs(xx - (hb[0] + hb[2]) / 2)) / (0.05 * e) + 0.5, 0, 1)
    z = al[
        int(np.clip(hb[3], 0, h - 9)) : int(np.clip(hb[3] + 0.7 * hh, 8, h)),
        int(max(0, (hb[0] + hb[2]) / 2 - 0.5 * hw)) : int((hb[0] + hb[2]) / 2 + 0.5 * hw),
    ]
    return rgb * show[..., None] + np.asarray(bg, np.float32) * (1 - show[..., None]), al * show, hb, float((z > 0.5).mean()) if z.size else 0.0


TALL = 1536  # height of that canvas when the pet is turned to the front: with 1280 the chest was too short, and its lower end became a mirror image
GW, GH = 800, 1280  # a group's pet is painted alone on a tall canvas: head, neck and a long chest


def solo(frame, plan, h=H):
    """Where the head of a group's pet stands on its own canvas."""
    b = frame["box"]
    asp = (b[2] - b[0]) / max(1.0, b[3] - b[1])
    r = (h - plan[1]) / max(1.0, plan[3] - plan[1])
    fh = float(np.clip(0.93 / (1.2 * (1 + (r - 1) / 1.15)), 0.27, 0.40))
    return {"hh": min(fh * GH, 0.66 * GW / asp), "x": 0.5 * GW, "y": 0.07 * GH}  # r: head heights from the top of the head to the bottom edge


def alone(pet, frame, plan, bg, w=W, h=H, bare=False):
    """One pet of a group as its own portrait -> (reference, planned head box on it). plan: its head box on the group canvas (w x h)."""
    pl = solo(frame, plan, h)
    hh = pl["hh"]
    S, tx, ty, hb = place(frame, pl)
    e = float(np.clip(hb[2] - hb[0], EMIN.get(pet.get("species"), 0.80) * hh, 1.25 * hh))
    half = min(0.80, 0.45 * GW / e)
    col, oa = draw(
        *warp(pet, frame, S, tx, ty, GW, GH),
        hb,
        GW,
        GH,
        wide=half,
        tight=half - 0.10,
        species=pet.get("species"),
        bare=bare,
        nose=frame.get("nose"),
        coat=pet.get("bust")
    )
    bg = np.asarray(bg, np.float32)
    return col * oa[..., None] + bg * (1 - oa[..., None]), hb
