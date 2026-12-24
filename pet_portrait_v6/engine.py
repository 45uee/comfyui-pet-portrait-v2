"""The portrait workflow, step by step. Every step is a method, so the ComfyUI nodes, the batch script and the tests run the same code.

    find()      photo -> the pets, each cut out                                      SAM 3.1, BiRefNet, pet detector (keypoints)
    lay_out()   -> background colour, every head levelled and in its place
    describe()  -> what the painter is told about each pet, and the pictures it sees  Gemma 4, SAM 3.1
    portrait()  -> one pet painted at least twice; every painting gets the colours of the photo and is checked against it,
                   the closest one is taken                                          FLUX.2 klein, SAM 3.1, Gemma 4, BiRefNet
    finish()    -> the final picture on the exact pastel                             (groups: FLUX.2 klein once more, for the chests)
                   and the same brushstrokes over every portrait                     strokes.py, pet detector (where the faces are)

The painter sees the levelled photo itself (what is not this pet is covered with the background colour or with its own fur) and a close-up of the head.
"""

import math
import os
import re
import time

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from . import bust, check, composer, finish, match, pastel, strokes, styles, words
from .models import SCENE

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = (896, 1120)  # painting size of a single pet; the final picture is 1.5 times larger
FINAL = (1344, 1680)
STYLE = "{style}"  # styles.py
MOST = 3  # more pets than that are not painted together
# The head is turned to the front. The painter has to draw most of it anew, so the words name everything that the pet looks like (in v5's prompts below, which keep the
# pose of the photo, they would only mislead).
FRONT = (
    f"Turn this photo into {STYLE}. The animal is {{word}}.{{strokes}} New pose: the animal faces the viewer, its head is held up and level, turned to the front, looking straight at the viewer; "
    "both eyes, both ears and the nose are fully visible. It is a close bust portrait, centered: only the head, the neck and the upper chest, the large head fills the upper half of the picture, "
    "{chest} the bottom of the picture and are cropped by the bottom edge, no legs, no paws. It is the same animal: the same face shape, ears, eye color, mouth, coat length, coat colors and markings "
    "as in the photo, no other colors, patches or stripes added.{hint} Remove the collar, harness, leash, clothes, hat and every other object, and paint {skin} in their place. Flat solid {colour} background, no text."
)
FRONT_GROUP = (  # on a tall canvas: the pet stands beside another one later, with its chest down to the edge of the final picture
    FRONT.replace("a close bust portrait, centered: only the head, the neck and the upper chest, the large head fills the upper half of the picture", "a bust portrait on a tall canvas, centered: the head is in the upper third of the picture, below it")
    .replace("{chest} the bottom of the picture and are cropped by the bottom edge", "{chest} everything down to the bottom edge and are cropped by it")
)
POSES = ("front", "as on the photo")
BUST = "It is a bust portrait: the body fills the lower half of the picture down to its bottom edge."  # without it the chest ends in the middle of the picture when the photo shows only a head
KEEP = "the same face, ears, eyes, mouth, coat colors and markings.{hint} Remove the collar, harness, leash, clothes, hat and every other object, and paint {skin} in their place."
SINGLE = f"Turn this photo of {{word}} into {STYLE}.{{strokes}} {BUST} Keep the same head turn and tilt, {KEEP} {{chest}} the bottom of the picture and are cropped by the bottom edge, no paws. Flat solid {{colour}} background, no text."
GROUP = (
    f"Turn this photo into {STYLE}.{{strokes}} It shows {{word}}. {BUST} Keep the animal exactly where it is and as large as it is in the picture, with the same head turn and tilt, {KEEP} "
    "The head stays in the upper third of the picture; the neck{chest} fill everything below it down to the bottom edge, no paws, no floor, no shadow. Flat solid {colour} background, no text."
)
ASK = {
    n: open(os.path.join(HERE, "prompts", f"{n}.txt"), encoding="utf-8").read().strip()
    for n in ("form", "chest", "back", "facing", "eyes", "eyes_close", "ears", "kind", "coat", "naked", "held", "likeness", "breed", "breed_cat")
}
REPAINT_AT = 2  # sum of the fault weights from which a painting is done again (and from which a pet is reported, see doubts)
CALM = 0.85  # bands and patches on the body that another try does not have cost this much (finish.restless), but never as much as a fault
LATE = 0.2  # a later try must be better by this much to be taken
PAINTINGS = 2  # so many are painted in any case, the one closer to the photo is taken
# The seed decides on FLUX's hand: 1 paints calmly and crisply, 304 nearly so, 102 roughly. Order of the tries of a single pet, x 101 is added to the seed:
ORDER = (0, 3, 2, 1)
CUT_OFF = " The photo cuts off a part of the head: paint the whole head{}."
EMPTY = " Its mouth is closed and empty, nothing is in it."
BLUE_TONGUE = " Its tongue is dark blue, not pink."
TWO_COLOURS = " The eye on the left side of the picture is {}, the eye on the right side is {}."
BLUE_EYES = " Its eyes are light blue."
HIDDEN = " The photo hides the face: paint the complete head of this breed with both open eyes, both ears, nose and mouth."


def u8(x):
    return np.clip(x, 0, 255).round().astype(np.uint8)


def one_word(text):
    return text.strip().lower().strip(".")


class Engine:
    """sam, matte, reader, painter: see models.py; detector: pet_detector's PetDetector or None (no levelling of tilted heads then)."""

    def __init__(self, sam=None, matte=None, reader=None, painter=None, detector=None):
        self.sam, self.matte, self.read, self.paint, self.det = sam, matte, reader, painter, detector
        self.start()

    def start(self):
        self.t, self.t0 = {}, time.time()

    def tick(self, name):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.time()
        self.t[name] = self.t.get(name, 0) + now - self.t0
        self.t0 = now

    # ------------------------------------------------------------ the photo
    def find(self, im):
        """PIL image -> scene, or None when there is no pet."""
        if max(im.size) > 2048:
            im = im.copy()
            im.thumbnail((2048, 2048), Image.LANCZOS)
        rgb = np.asarray(im)
        heads = [{"box": h["box"], "score": h["score"], "kps": h["kps"]} for h in self.det(im)["heads"] if h["score"] > 0.4] if self.det else []
        self.tick("detector")
        found = self.sam(rgb, SCENE)
        self.tick("sam")
        inst, wear, info = composer.parse(im.size, found, heads)
        self.tick("parse")
        pets = [composer.cut(rgb, inst, wear, k, self.matte) for k in range(len(inst))]
        frames = [composer.frame(p) for p in pets]
        ok = [i for i, f in enumerate(frames) if f]
        self.tick("cut")
        if not ok:
            return None
        more = []
        if len(ok) > MOST:  # the largest heads
            size = lambda i: (frames[i]["photo"][2] - frames[i]["photo"][0]) * (frames[i]["photo"][3] - frames[i]["photo"][1])
            keep = sorted(sorted(ok, key=size, reverse=True)[:MOST])
            more = [(inst[i]["noun"], round(inst[i]["s"], 2), f"more than {MOST} pets") for i in ok if i not in keep]
            ok = keep
        return {
            "inst": [inst[i] for i in ok],
            "pets": [pets[i] for i in ok],
            "frames": [frames[i] for i in ok],
            "detector": self.det is not None,
            "lamp": match.lamp(rgb),
            "dropped": info["dropped"] + more + [(inst[i]["noun"], round(inst[i]["s"], 2), "no head") for i in range(len(inst)) if i not in ok],
            "wear": [(w["noun"], round(w["s"], 2)) for w in wear],
        }

    def lay_out(self, sc, background="auto"):
        """Adds the background, the plan of the picture and the reference pictures."""
        pets = sc["pets"]
        if background != "auto" and background not in pastel.PAL:
            raise ValueError(f"There is no background called {background!r}. Take auto or one of: " + ", ".join(pastel.PAL))
        if background in pastel.PAL:
            name = background
        else:
            fur = np.concatenate([p["rgb"][p["al"] > 0.6][::7] for p in pets])
            name = pastel.pick((np.median(fur, 0) / 255).tolist())
        sc["colour"], sc["bg"] = name, [255 * v for v in pastel.rgb01(pastel.PAL[name])]
        whole = self._arrange(sc, sc["frames"])
        self.tick("compose")
        sc["facts"] = [check.head_facts(self.sam, h) for h in whole["heads"]]
        whole = self._stand_up(sc, whole)
        self._colours(sc, whole["heads"])
        self.tick("sam_head")
        sc["flash"] = [composer.calm_eyes(p, f, h, [m for m, _ in a["eye"]]) for p, f, h, a in zip(pets, sc["frames"], whole["heads"], sc["facts"])]
        self._references(sc, whole if not any(sc["flash"]) else None)
        sc["flash"] = [f is True for f in sc["flash"]]  # "pupils": the colour of the iris is known
        k = FINAL[0] / SIZE[0]
        sc["rows"] = [z["z"] for z in sc["places"]]
        sc["plan"] = [[k * v for v in composer.place(f, z)[3]] for f, z in zip(sc["frames"], sc["places"])]
        self.tick("compose")
        return sc

    @staticmethod
    def _arrange(sc, frames):
        """Places the pets -> the composed picture: only the heads keep their pixels, a chest is a soft shape in the colours of the body."""
        sc["frames"], sc["places"] = frames, composer.layout(frames)
        return composer.compose(sc["pets"], frames, sc["places"], sc["bg"], bare=True)

    def _stand_up(self, sc, whole):
        """A cat's head that lies on its side: its two ears say which way is up."""
        old = sc["frames"], sc["places"], sc["facts"]
        side = [check.lying(f) if c["species"] == "cat" else None for f, c in zip(sc["facts"], sc["inst"])]
        if not any(side):
            return whole
        new = self._arrange(
            sc, [composer.frame(p, more=-(a - math.copysign(composer.ROLL_KEEP, a))) if a else f for p, f, a in zip(sc["pets"], old[0], side)]
        )
        sc["facts"] = [check.head_facts(self.sam, h) if a else f for h, f, a in zip(new["heads"], old[2], side)]
        if any(check.lying(f) for f, a in zip(sc["facts"], side) if a):  # that did not help: back to the old picture
            sc["frames"], sc["places"], sc["facts"] = old
            return whole
        return new

    @staticmethod
    def _colours(sc, heads):
        for h, f in zip(heads, sc["facts"]):
            f["hues"] = finish.colours(
                check.small(h), f["hm"] & f["fg"] & ~check.features(f)
            )  # how orange and how blue is the fur in the photo at most?
            f["ears"] = check.ears(f, h)  # are the ears much darker than the head?

    @staticmethod
    def _references(sc, whole=None):
        """Every pet as a bust with an invented body: the head cut out, the chest a soft shape in the colours of the coat. For the last try, and for the close-ups."""
        pets, frames, places, bg = sc["pets"], sc["frames"], sc["places"], sc["bg"]
        whole = whole or composer.compose(pets, frames, places, bg, bare=True)
        refs = (
            [composer.alone(p, f, composer.place(f, z)[3], bg, bare=True) for p, f, z in zip(pets, frames, places)]
            if len(pets) > 1
            else [(whole["canvas"], whole["info"][0]["hb"])]
        )
        sc.update(refs=[r[0] for r in refs], boxes=[list(r[1]) for r in refs], heads=whole["heads"], canvas=whole["canvas"])

    def _dress(self, sc, out):
        """What the words say about the pet goes into the pictures the painter sees: a thing in the mouth is covered; black, grey and white pets in coloured light get
        daylight (their white fur says what is neutral), ginger, tan and golden ones in pink light, too; the invented body gets clean colours."""
        pets = [dict(p) for p in sc["pets"]]  # copies: ComfyUI keeps the scene of the node before
        tint = [
            check.tint(f, h) if d["facts"].get("species") != "bird" and words.black_and_white(d["facts"].get("parts")) else None
            for f, h, d in zip(sc["facts"], sc["heads"], out)
        ]
        sc["tint"] = [None if t is None else [round(float(v), 1) for v in t] for t in tint]
        for p, f, h, d in zip(pets, sc["frames"], sc["facts"], out):
            if d["held"]:
                r = self.sam(composer.closeup(p, f, sc["bg"]), ["ball", "toy", "stick", "bone", "food"], thr=0.35, top=2)
                m = [x > 0 for x in r["masks"] if 0 < (x > 0).sum() < 0.45 * h["hm"].sum()]
                d["covered"] = bool(len(r["masks"]))
                if m:  # the mouth is painted shut
                    composer.hide(p, f, ndi.gaussian_filter(ndi.binary_dilation(np.any(m, 0), iterations=4).astype(np.float32), 1.0))
                    d["facts"]["mouth"] = "closed"
                    (d["facts"].get("parts") or {}).update(mouth="closed mouth")
                elif d["facts"].get("mouth") in ("tongue", "open"):  # nothing was found in it, and it is open: the answer was wrong
                    d["held"], d["facts"]["held"] = None, False
        for p, t, h, head, d in zip(pets, tint, sc["facts"], sc["heads"], out):
            w = d["facts"].get("parts") or {}
            seen = check.fur(h, head) if t is None else None
            true = (
                None if d["facts"].get("species") == "bird" else bust.odd_light(words.coat_colour(w.get("coat")), seen)
            )  # red feathers are as red as that
            d["light"] = true and [round(v, 1) for v in (*seen, *true)]
            if true:
                p["rgb"] = composer.relight(p["rgb"], seen, true)
            if t is not None:
                p["rgb"] = composer.daylight(p["rgb"], t)
            p["bust"] = b = bust.spec(w.get("chest"), w.get("back"), words.coat_colour(w.get("coat")), bust.sample(p))
            if b:  # a colour that the body does not show was a guess from the head
                w["chest"], w["back"] = b["words"]
            d["clean"], d["cap"] = bust.clean(b), bust.cap(b)
            d["bust"] = b and {k: [round(float(x)) for x in v] if k in ("chest", "back") and v is not None else v for k, v in b.items()}
        sc["pets"] = pets
        if any(t is not None for t in tint) or any(p["bust"] for p in pets) or any(d["light"] or d.get("covered") for d in out):
            sc["facts"] = [dict(f) for f in sc["facts"]]
            self._references(sc)
            for i, d in enumerate(out):
                if d.get("covered"):
                    sc["facts"][i] = check.head_facts(self.sam, sc["heads"][i])
            self._colours(sc, sc["heads"])

    @staticmethod
    def _photo(sc, i, smaller=False):
        """The levelled photo with pet i's head where the plan wants it. -> composer.levelled()"""
        p, f, z, group = sc["pets"][i], sc["frames"][i], sc["places"][i], len(sc["pets"]) > 1
        w, h = (composer.GW, composer.GH) if group else SIZE
        z = composer.solo(f, composer.place(f, z)[3]) if group else z
        if smaller:
            z = {**z, "hh": 0.85 * z["hh"], "y": z["y"] + 0.05 * h}
        naked = (sc["words"][i]["facts"].get("parts") or {}).get("bare")  # without its body beside the head a hairless pet gets a human chest
        return composer.levelled(p, f, z, sc["bg"], w, h, group or (not naked and "single"))

    # ------------------------------------------------------------ the words
    @staticmethod
    def _cutout(p):
        """The visible pet on grey, for the recogniser."""
        a = np.maximum(p["al"], p["acc"])
        ys, xs = np.nonzero(a > 0.5)
        m = int(0.05 * max(np.ptp(xs), np.ptp(ys)))
        y0, y1, x0, x1 = max(0, ys.min() - m), ys.max() + m, max(0, xs.min() - m), xs.max() + m
        a = a[y0:y1, x0:x1, None]
        im = Image.fromarray(u8(p["rgb"][y0:y1, x0:x1] * a + 200 * (1 - a)))
        im.thumbnail((896, 896), Image.LANCZOS)
        return np.asarray(im)

    @staticmethod
    def _view(p):
        """The pet with what is around it on the photo."""
        im = Image.fromarray(u8(p["rgb"]))
        im.thumbnail((896, 896), Image.LANCZOS)
        return np.asarray(im)

    def describe(self, sc):
        """Adds "words": per pet the phrase for the painter and the facts the paintings are checked against."""
        views, forms, chests = [], [], []
        near = [composer.closeup(p, f, sc["bg"]) for p, f in zip(sc["pets"], sc["frames"])]  # the head on the photo; "head" below: cut out
        for p, head in zip(sc["pets"], sc["heads"]):
            v = [self._cutout(p), head]
            f = words.form(self.read(ASK["form"], v))
            forms.append(f or words.form(self.read(ASK["form"], v[1:])))  # rarely the answer is unusable: ask again with the head alone
            light = composer.body_light(p)
            chests.append(
                [words.chest_seen(self.read(ASK[q], v[:1], 14), light, forms[-1]) for q in ("chest", "back")]
            )  # corrected by what is measured
            views.append(v)
        self.tick("reader")
        cand = [{"form": f, "sam": c["species_scores"], "small": None} for f, c in zip(forms, sc["inst"])]
        for c, v in zip(cand, views):
            s = sorted((x for k, x in c["sam"].items() if k in words.SMALL), reverse=True)
            if s and s[0] > 0.5 and max(c["sam"].values()) < s[0] + 0.05 or c["sam"].get("chinchilla", 0) > 0.5:  # a small pet: which one?
                a = one_word(self.read(ASK["kind"], v, 6))
                if len(s) > 1 and s[0] - s[1] < 0.04:  # SAM cannot tell guinea pig, hamster and rabbit apart
                    c["small"] = a
                if a in ("rat", "mouse", "gerbil") and c["form"]:  # SAM was not asked for these
                    c["form"] = {**c["form"], "kind": a}
        out = []
        for i, (c, v, sp) in enumerate(zip(cand, views, words.species(cand))):
            h = sc["facts"][i]
            eyes = one_word(self.read(ASK["eyes"], v[1:], 4))
            ears = one_word(self.read(ASK["ears"], v[1:], 4)) if sp in ("dog", "rabbit") else None
            more = self._questions(c["form"], sp, h, v, near[i], eyes)
            dark = h["ears"][2] if check.dark_ears(h["ears"]) else None
            text, fa = words.phrase(
                c["form"],
                sp,
                h["tongue"],
                h["open"],
                eyes,
                ears,
                h["tip"],
                sc["flash"][i],
                chests[i][0],
                check.yellow(h, v[1].astype(np.float32)),
                dark,
                check.lightness(h, v[1].astype(np.float32)),
                composer.same_fur(sc["pets"][i]),
                check.short_ears(h),
                words.face_hidden(c["form"], sp, eyes, len(h["eye"]), len(h["ear"])),
                check.fur(h, v[1].astype(np.float32)),
                sp == "dog" and not h["ear"] and not sc["pets"][i]["edge"],
                chests[i][1],
                more["bare"],
                more["one_up"],
                more["eyes"],
                more["length"],
            )
            fa["held"] = bool(more["held"])
            fa["blue_tongue"] = (
                sp == "dog"
                and bool(
                    re.search(r"chow|shar|(blue|black)[a-z -]* tongue|tongue[a-z -]* (blue|black)", " | ".join((c["form"] or {}).values()).lower())
                )
                and check.blue_tongue(h, v[1])
            )  # any tongue is blue in blue light
            fa["odd_eyes"] = match.odd_eyes(h, v[1].astype(np.float32), (c["form"] or {}).get("eyes")) if sp in ("dog", "cat") else None
            fa["blue_eyes"] = (
                sp in ("dog", "cat")
                and fa.get("eyes") == "open"
                and not sc["flash"][i]
                and match.blue_eyes(h, v[1].astype(np.float32), (c["form"] or {}).get("eyes"))
            )
            p, f = sc["pets"][i], sc["frames"][i]
            if sp in ("dog", "cat") and check.partly(p["edge"]) and fa.get("parts"):  # what the photo cuts off can be painted like the breed
                fa["parts"]["breed2"] = words.breed_word(self.read(ASK["breed" if sp == "dog" else "breed_cat"], [self._view(p)], 12), sp)
            out.append(
                {
                    "words": text,
                    "facts": fa,
                    "form": c["form"],
                    "answers": [eyes, ears, c["small"], *chests[i]],
                    "sam": c["sam"],
                    "edge": p["edge"],
                    "turn": (f["c"], f["s"]),
                    "flash": sc["flash"][i],
                    "lamp": sc["lamp"],
                    **{k: more[k] for k in ("held", "votes")},
                }
            )
        self.tick("questions")
        self._dress(sc, out)
        for d, p, f, h, ref, box in zip(out, sc["pets"], sc["frames"], sc["facts"], sc["refs"], sc["boxes"]):
            d["head"], d["ref"], d["ref_box"], d["bg"] = h, ref, check.crop(ref, box, sc["bg"])[1], sc["bg"]
            d["hues"] = finish.colours(p["rgb"], (p["al"] > 0.7) & ((p["hm"] if p["hm"] is not None else 0 * p["al"]) < 0.5))
            d["close"] = composer.closeup(p, f, sc["bg"])
        sc["words"] = out
        for i, d in enumerate(out):
            photo, own, box, seen = self._photo(sc, i)
            d.update(photo=photo, own=own, photo_box=check.crop(photo, box, sc["bg"])[1], head_box=(list(box), sc["boxes"][i]), seen=seen)
            d["pet"] = composer.whole_pet(sc["pets"][i], sc["frames"][i], sc["bg"])
            d["body"] = {k: sc["pets"][i][k] for k in ("rgb", "al", "hm")}
        self.tick("compose")
        return sc

    def _questions(self, form, sp, h, v, near, eyes):
        """The narrow questions that are only asked when they matter. v: the pet cut out and its head cut out, near: the head on the photo"""
        ask = lambda q, pic: one_word(self.read(ASK[q], [pic], 6))
        coat = ask("coat", v[0]) if sp in ("dog", "cat") else ""
        r = {"length": next((x for x in ("short", "long") if x in coat), None), "one_up": sp == "rabbit" and check.one_up(h)}
        r["bare"] = sp in ("dog", "cat") and ask("naked", v[0]) == "yes" and (sp == "dog" or "skin" in coat)
        said, votes = (form or {}).get("eyes", ""), [eyes]
        if (
            eyes != "open" or re.search("closed|hidden", said) or max([x[1] for x in h["eye"]] or [0]) < 0.65
        ):  # doubtful: the head on the photo, and the eyes enlarged
            votes += [ask("eyes", near), *[ask("eyes_close", check.eye_view(x, h)) for x in (v[1], near)]]
        held = (
            ask("held", near)
            if sp in ("dog", "cat") and ("closed" not in (form or {}).get("mouth", "") or h["tongue"] > 0.4 or h["open"] > 0.4)
            else ""
        )
        return {
            **r,
            "votes": votes,
            "eyes": words.eye_state(said, votes),
            "held": None if not held or re.search("nothing|none|^no$|tongue|teeth", held) else held,
        }

    # ------------------------------------------------------------ painting and checking
    @staticmethod
    def _unseen(d):
        """The photo does not show the whole face: its ears cannot be compared."""
        return check.partly(d["edge"]) or bool(d["facts"].get("hidden"))

    def judge(self, img, d, head, group, invented=False, front=False, style=styles.STYLES[styles.DEFAULT]):
        """One painting against the photo -> everything known about it. invented: it was painted from the bust with the invented body, front: the head was turned to the front"""
        a = self.matte(img)
        L, k, info = finish.layer(img, a)
        self.tick("matte")
        w, box = check.whole(self.sam, img, a, d["head_box"][invented])
        w["edge"], w["cut"], cropped = d["edge"], check.still_cut(a, box, d["edge"], (1.0, 0.0) if front else d["turn"]), self._unseen(d)
        compare = check.compare_front if front else check.compare
        view = None
        w["foot"] = box and finish.foot(a, box, group)  # the body ends a little above the bottom edge
        m = eyes = ears = close = None
        tone = {}
        if box:
            photo = d["head"]
            close, place = check.crop(img, box, info["bg"])
            f = check.head_facts(self.sam, close)
            if w.get("guess") and not (f["eye"] or f["nose"] or f["ear"]) and (photo["eye"] or photo["nose"] or photo["ear"]):
                w["guess"] = False  # no head where it was expected
            raw, light = compare(photo, f, head, close), words.lights(d["facts"].get("parts"))
            before = img
            far, animal = raw["head_iou"] <= 0.5, d["facts"]["species"]  # the painter decides on the strokes, the photo on the colours
            blue = ("eye",) * bool(
                "eye" in d["facts"].get("blue", ())
                or d["facts"].get("blue_eyes")
                or d["facts"].get("odd_eyes")
                or not d["flash"]
                and re.search("blue|gr[ea]y", (d["form"] or {}).get("eyes", ""))
            ) + ("tongue",) * bool("tongue" in d["facts"].get("blue", ()) or d["facts"].get("blue_tongue"))
            iris = (
                (d["form"] or {}).get("eyes", "")
                if animal in ("dog", "cat") and d["facts"].get("eyes") == "open" and not d["flash"] and not d["light"]
                else None
            )
            look = (
                dict(ref=d["ref"], rbox=d["ref_box"], clean=d["clean"], cap=d["cap"])
                if invented
                else dict(ref=None, rbox=None, turned=True) if front else dict(ref=d["photo"], rbox=d["photo_box"], own=d["own"])
            )
            img, part = match.colours(
                img,
                1 - k,
                place,
                photo,
                f,
                head,
                close,
                (1.0, 0.0, 0.0) if far else raw["al"],
                bg=d["bg"],
                light=light,
                fur_=animal != "bird",
                loose=far or bool(d["facts"].get("hidden")),
                shut=d["facts"].get("eyes") == "closed",
                asleep=(d["facts"].get("told") or {}).get("eyes") == "closed",
                grey=d["facts"].get("species") != "bird" and words.neutral(d["facts"].get("parts")),
                warm_light=d["lamp"],
                blue=blue,
                eyes=iris,
                **look,
            )
            if part:
                tone["match"] = {**part, "raw": [round(raw.get(x) or 0, 1) for x in ("dE", "dRest", "dAB")]}
            else:  # hardly any fur to be seen: only the mean colours are compared
                keep = check.back(check.features(f), place, img.shape).clip(0, 1)  # eyes, nose and tongue keep their colours
                img, calm = finish.calm(img, a, photo["hues"], d["hues"], w["mask"], keep)
                if calm:
                    tone["calm"] = calm
            if front:
                y = d["body"]
                img, below = match.body_front(img, 1 - k, place, f, y["rgb"], y["al"], y["hm"], fur_=animal != "bird")
                if below:
                    tone["body"] = below
            if style["match"] < 1:
                img = before + style["match"] * (img - before)
            if part or tone:
                close = check.crop(img, box, info["bg"])[0]
            m = compare(photo, f, head, close)
            if front:
                m["facing"] = check.facing(f)
            m["rest"], m["light"], m["ears"] = raw.get("dRest"), light, [photo["ears"], check.ears(f, close)]
            m["front"] = not front and not cropped and animal in ("dog", "cat") and check.front_ear(photo, f)
            m["body"] = part.get("body") if part and invented and d["clean"] >= 1 else None  # how far the painter was from the colours of the body
            if cropped:  # the photo does not show the whole ears: nothing to compare
                m["ears"] = m["ear_iou"] = None
            if not part and not front:
                img, more = finish.tone(img, a, m)
                if more:
                    tone.update(more)
                    close = check.crop(img, box, info["bg"])[0]
            self.tick("check")
            eyes = one_word(self.read(ASK["eyes"], [close], 4))
            if d["facts"]["ears"] and d["facts"]["species"] in ("dog", "rabbit"):
                ears = one_word(self.read(ASK["ears"], [close], 4))
            if front and animal in ("dog", "cat", "rabbit", "horse"):
                view = one_word(self.read(ASK["facing"], [close], 4))
        self.tick("check")
        more = dict(lighter=style["light"], rough=style["rough"], view=view)
        faults, like = words.not_said(check.faults(d["facts"], w, m, info["noise"], eyes, ears, group, d["sam"], **more), d["facts"]), None
        if box and sum(f[1] for f in faults) < REPAINT_AT and not d["facts"].get("hidden"):  # nothing wrong so far: photo and painting side by side
            like = self.read(ASK["likeness"], [head, close], 16)
            faults = words.not_said(
                check.faults(
                    d["facts"], w, m, info["noise"], eyes, ears, group, d["sam"], check.likeness(like, d["facts"], cropped or len(photo["ear"]) < 2), **more
                ),
                d["facts"],
            )
            self.tick("likeness")
        return {
            "rest": box and finish.restless(img, a, box),
            "img": img,
            "close": close,
            "alpha": a,
            "L": L,
            "k": k,
            "noise": info["noise"],
            "box": box,
            "face": w.pop("mask", None),
            "whole": w,
            "like": m,
            "answers": [eyes, ears, like, view],
            "faults": faults,
            "score": check.score(faults, {**m, "ear_iou": None} if m and "ears" in (d["facts"].get("said") or ()) else m),
            "tone": tone,
        }

    def portrait(self, sc, i, seed=1, tries=4, style=styles.DEFAULT, pose=POSES[0]):
        """Paints pet i at least twice, and again when something is wrong, with the fault named. -> (best try, all tries)"""
        st, front = styles.STYLES[style], pose == POSES[0]
        d, group = sc["words"][i], len(sc["pets"]) > 1
        w, h = (composer.GW, composer.GH) if group else SIZE
        h = composer.TALL if group and front else h
        parts, animal, weight = d["facts"].get("parts"), d["facts"]["species"], lambda x: sum(f[1] for f in x["faults"])
        text = plain = words.told(d["facts"], d["words"])  # the photo says what the pet looks like, words about its markings only mislead
        named = words.chest_line(parts, group)
        chest = named if d["seen"] < 0.35 else words.photo_line(parts, group)  # colours of the body are only named when the photo hardly shows it
        said = d["facts"].get("said") or []
        if front:
            dark = check.darkness(sc["heads"][i], d["head"])
            told = lambda p: (d["facts"].get("own") or words.greys(words.say(p), dark) or d["words"]).rstrip(" .")
            text = plain = told(words.of_breed(parts) or parts)
            chest = named
        base = (
            CUT_OFF.format("" if animal == "bird" or "ears" in said or not check.partly(d["edge"]) else " with two complete ears")
            if d["edge"]
            else HIDDEN if d["facts"].get("hidden") and "eyes" not in said else ""
        )
        known = (EMPTY if d["facts"].get("held") else BLUE_TONGUE if d["facts"].get("blue_tongue") else "") + (
            TWO_COLOURS.format(*d["facts"]["odd_eyes"]) if d["facts"].get("odd_eyes") else BLUE_EYES if d["facts"].get("blue_eyes") else ""
        )
        hint = base = base + known
        look, done = None, []
        for t in range(max(1, tries)):
            invented = (
                not front and t == 3 and min(weight(x) for x in done) >= 5 or not front and t == 2 and all(any(f[0] == "no chest" for f in x["faults"]) for x in done)
            )  # the last resort: the head on a bust with an invented body
            pics = [d["pet"] if front else d["photo"], d["close"] if t % 2 == 0 else sc["heads"][i]]  # two kinds of close-ups: from the photo, and the head cut out
            if invented:
                pics = [sc["refs"][i], sc["heads"][i]]
            elif not front and any(f[0] == "head cut" for x in done for f in x["faults"]):
                pics[0] = self._photo(sc, i, smaller=True)[0]
            prompt = (FRONT_GROUP if group else FRONT) if front else GROUP if group else SINGLE
            if invented:  # its body is on the picture already
                prompt = prompt.replace(BUST + " ", "").replace(" the bottom edge, no paws.", " the bottom edge.")
            fill = {
                "style": st["paint"],
                "word": text,
                "colour": sc["colour"],
                "hint": hint,
                "chest": words.chest_line(parts, False)[0].lower() + words.chest_line(parts, False)[1:] if front else named if invented else chest,
                "strokes": words.strokes(parts),
                "skin": "bare skin" if (parts or {}).get("bare") else "natural fur",
            }
            for k, v in fill.items():
                prompt = prompt.replace("{" + k + "}", v)
            prompt += st.get("foot", "") if front else ""
            # A clean first painting gets a second one from the same seed: the same hand, another close-up. A faulty one gets another seed, because the same
            # seed makes the same mistake again. (In portraits with several pets no difference between the seeds was visible.)
            nth = t if group and not front or t >= len(ORDER) else 0 if t == 1 and weight(done[0]) < REPAINT_AT else ORDER[t]
            img = self.paint(prompt, pics, w, h, seed + 101 * nth)
            self.tick("repaint" if t else "paint")
            r = self.judge(img, d, sc["heads"][i], group, invented, front, st)
            r.update(front=front, words=text, hint=hint, invented=invented, seed=seed + 101 * nth)
            done.append(r)
            if t + 1 >= PAINTINGS and min(weight(x) for x in done) < REPAINT_AT:
                break
            hint = base + "".join(" " + x for x in dict.fromkeys(f[2] for f in r["faults"] if f[2] and f[1] >= 2))  # the next try: the fault is named
            if {f[0].split(":")[0] for x in done for f in x["faults"]} & {
                "ears moved",
                "eyes moved",
                "ear shape",
            }:  # "paint the whole head" can turn the head
                hint, base = known + hint[len(base) :], known
            if t == 0 and not front:  # a part of the head is not on the photo, or the painter missed it: the second try is told the breed
                lost = ((r["tone"] or {}).get("match") or {}).get("loose") and not d["facts"].get("hidden") and animal in ("dog", "cat")
                look = None if d["facts"].get("own") else (parts or {}).get("breed2") or (words.breed_hint(parts) if lost else None)
            text = words.seen({**parts, "kind": look}, d["facts"]) if look and t == 0 and not front else plain
            if front and any(re.search(r"differs.*(breed|snout|muzzle|nose|face|head shape|longer|shorter)", f[0], re.I) for f in r["faults"]):
                breed = words.of_breed(parts, sure=False)  # the head has another shape than the photo's: one try with the breed as it was read
                text = told(breed) if breed and not any(x["words"] == told(breed) for x in done) else plain
        while True:  # the try that is taken must have stood beside the photo, too
            calm = min([x["rest"] for x in done if x["rest"]] or [0])
            best = done[min(range(len(done)), key=lambda k: done[k]["score"] + LATE * k + min(1.5, CALM * max(0, (done[k]["rest"] or calm) - calm)))]
            if len(done) == 1 or best["answers"][2] is not None or best["close"] is None or d["facts"].get("hidden"):
                break
            best["answers"][2] = self.read(ASK["likeness"], [sc["heads"][i], best["close"]], 16) or ""
            other = check.likeness(best["answers"][2], d["facts"], self._unseen(d) or len(d["head"]["ear"]) < 2)
            other = other if other and words.not_said([("differs: " + other[0],)], d["facts"]) else None
            self.tick("likeness")
            if other:
                best["faults"] = sorted(best["faults"] + [("differs: " + other[0], 2.5, other[1])], key=lambda f: -f[1])
                best["score"] += 1.2
        if best["tone"]:
            best["L"], best["k"], _ = finish.layer(best["img"], best["alpha"])
        self.tick("tone")
        return best, done

    # ------------------------------------------------------------ the final picture
    def finish(self, sc, best, seed=1, brushwork=True, style=styles.DEFAULT):
        """best: the chosen try of every pet -> (final picture, notes)"""
        st = styles.STYLES[style]
        out, note = self._together(sc, best, seed, st)
        note["brushwork"] = "off"
        if st["paper"] and brushwork:
            out = styles.paper(out, st["paper"])
        if brushwork and st["strokes"]:
            try:
                heads = [h for h in self.det(Image.fromarray(u8(out)))["heads"] if h["score"] > 0.5] if self.det else []
                out = strokes.over(out, sc["bg"], heads, seed, "cuda" if torch.cuda.is_available() else "cpu")
                note["brushwork"] = "done" if heads else "done, without knowing where the faces are"
            except Exception as e:  # the portrait is complete without them
                note["brushwork"] = f"failed: {type(e).__name__}: {str(e)[:200]}"
            self.tick("brushwork")
        return out, note

    def _together(self, sc, best, seed, style=styles.STYLES[styles.DEFAULT]):
        n = len(best)
        if n == 1:
            foot = best[0]["whole"].get("foot")
            out = finish.single(best[0]["L"], best[0]["k"], sc["bg"], FINAL, foot and foot[1])
            self.tick("finish")
            return out, {}
        boxes = [b["box"] or sc["boxes"][i] for i, b in enumerate(best)]
        faces = [b["face"] if b["box"] else np.ones((8, 8)) for b in best]
        if best[0].get("front"):  # the painted heads look elsewhere than those of the photo: they get places of their own, all equally large
            spans = [((b["like"] or {}).get("facing") or {}).get("span") for b in best]
            spans = [s and s * check.PAD * max(x[2] - x[0], x[3] - x[1]) for s, x in zip(spans, boxes)]
            big = composer.even(boxes, spans, [d["facts"]["species"] for d in sc["words"]])
            sc["plan"], sc["rows"] = composer.together([(b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in boxes], sc["frames"], *FINAL, big=big)
        order, plan, hidden = finish.arrange([b["alpha"] for b in best], faces, boxes, sc["plan"], sc["rows"], FINAL)
        feet = [(b["whole"].get("foot") or [None])[0] for b in best]
        front = bool(best[0].get("front"))
        out, stack, todo = finish.assemble([(b["L"][:y], b["k"][:y]) for b, y in zip(best, feet)], boxes, plan, order, sc["bg"], FINAL, mirror=not front)
        self.tick("finish")
        side = [math.sqrt(max(1.0, (b[2] - b[0]) * (b[3] - b[1]))) * s["scale"] for b, s in zip(boxes, sorted(stack, key=lambda s: s["i"]))]
        note = {"sizes": [round(v / max(side), 2) for v in side], "hidden": [round(v, 3) for v in hidden], "stack": stack, "mended": bool((todo > 0.5).mean() > 0.002)}
        if note["mended"]:
            note["rough"] = out
            out, _ = finish.mend(
                out, todo, sc["bg"], self.paint, self.matte, sc["colour"], [d["words"].split(" with ")[0] for d in sc["words"]], seed, style=style["mend"], off=0.08 if front else 1.0
            )
            self.tick("mend")
        return out, note

    # ------------------------------------------------------------ all of it
    def __call__(self, im, seed=1, background="auto", tries=4, brushwork=True, style=styles.DEFAULT, pose=POSES[0]):
        self.start()
        t = time.time()
        sc = self.find(im)
        if sc is None:
            return None
        self.describe(self.lay_out(sc, background))
        sc["style"], sc["pose"] = style, pose
        res = [self.portrait(sc, i, seed, tries, style, pose) for i in range(len(sc["pets"]))]
        sc["final"], sc["note"] = self.finish(sc, [r[0] for r in res], seed, brushwork, style)
        sc["best"], sc["tries"], sc["time"], sc["sec"] = [r[0] for r in res], [r[1] for r in res], dict(self.t), time.time() - t
        return sc


def doubts(best, d, found):
    """Why somebody should look at this pet before the portrait goes out."""
    out = [f[0] for f in best["faults"]] if sum(f[1] for f in best["faults"]) >= 2 else []
    hidden = d["facts"].get("hidden")
    if hidden:
        out.append("the photo hides the face")
    elif not found.get("head"):
        out.append("no head found on the photo")
    elif check.partly(d["edge"]):
        out.append("a part of the head is cut off or covered on the photo")
    elif not best.get("front") and ((best["tone"] or {}).get("match") or {}).get("loose"):
        out.append("the painted head differs from the photo")
    return out


def report(sc):
    """Everything worth logging, as plain data."""
    r = lambda x: round(float(x), 2)
    tries = [
        [
            {
                "score": r(t["score"]),
                "faults": [list(f[:2]) for f in t["faults"]],
                "words": t["words"],
                "hint": t["hint"],
                "seed": t["seed"],
                "answers": t["answers"],
                "noise": r(t["noise"]),
                "restless": t["rest"] and r(t["rest"]),
                "whole": t["whole"],
                "like": t["like"],
                "tone": t.get("tone"),
                "best": t is b,
            }
            for t in T
        ]
        for b, T in zip(sc["best"], sc["tries"])
    ]
    pets = [
        {k: d[k] for k in ("words", "facts", "form", "answers", "votes", "held", "light", "sam", "edge", "flash", "seen", "bust")}
        for d in sc["words"]
    ]
    why = [doubts(b, d, c) for b, d, c in zip(sc["best"], sc["words"], sc["inst"])]
    look = [f"pet {i + 1}: " + ", ".join(w) for i, w in enumerate(why) if w] + [
        f"left out: {n} ({w})" for n, _, w in sc["dropped"] if w.startswith(("unsure", "more than", "far", "no "))
    ]
    look += [f"pet {i + 1}: partly covered by another pet" for i, v in enumerate(sc["note"].get("hidden") or []) if v > 0.1]
    if str(sc["note"].get("brushwork")).startswith("failed"):
        look.append("without the last brushstrokes, " + sc["note"]["brushwork"])
    return {
        "n": len(pets),
        "style": sc.get("style"),
        "pose": sc.get("pose"),
        "head sizes": sc["note"].get("sizes"),  # of a group, the largest is 1
        "ok": not look,
        "look at": look,
        "colour": sc["colour"],
        "pets": pets,
        "dropped": sc["dropped"],
        "detector": sc["detector"],
        "wear": sc["wear"],
        "tint": sc.get("tint"),
        "tries": tries,
        "stack": sc["note"].get("stack"),
        "hidden": sc["note"].get("hidden"),
        "mended": sc["note"].get("mended"),
        "brushwork": sc["note"].get("brushwork"),
        "t": {k: r(v) for k, v in sc.get("time", {}).items()},
        "sec": r(sc.get("sec", 0)),
    }
