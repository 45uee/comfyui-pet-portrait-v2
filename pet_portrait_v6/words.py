"""words : what the painter is told about each pet. The recogniser's form + SAM's scores + the narrow questions -> one phrase.
A word about ears, eyes or mouth is only used when two independent readings agree; otherwise the picture decides."""

import re, math
from . import bust as BT

SPEC = [
    ("guinea pig", ["guinea pig", "guinea-pig", "cavy"]),
    ("hamster", ["hamster"]),
    ("rabbit", ["rabbit", "bunny", "hare"]),
    (
        "cat",
        [
            "cat",
            "kitten",
            "tabby",
            "siamese",
            "persian",
            "ragdoll",
            "maine coon",
            "sphynx",
            "bengal",
            "birman",
            "russian blue",
            "british shorthair",
            "scottish fold",
            "calico",
            "tortoiseshell",
            "tuxedo",
            "abyssinian",
            "burmese",
        ],
    ),
    ("horse", ["horse", "pony", "foal", "donkey", "mare", "stallion"]),
    ("bird", ["bird", "parrot", "cockatoo", "macaw", "budgie", "budgerigar", "parakeet", "cockatiel", "lorikeet", "lovebird", "canary"]),
    ("chinchilla", ["chinchilla"]),
    ("ferret", ["ferret"]),
    ("hedgehog", ["hedgehog"]),
    (
        "other",
        ["gerbil", "mouse", "rat", "squirrel", "goat", "sheep", "pig", "cow", "duck", "chicken", "tortoise", "turtle", "lizard", "snake", "fox"],
    ),
]
SMALL = {"guinea pig", "hamster", "rabbit"}
RARE = {"chinchilla", "ferret", "hedgehog"}  # SAM knows them, the reader calls a chinchilla a rabbit
MANE = r"chow|pomeranian|samoyed|spitz|eskimo|akita|husky|malamute|keeshond|elkhound|shiba|corgi"  # small upright ears, often hidden in the fur
# breeds whose usual ears are upright: with other ears the breed word would win over the ears, so it is dropped
PRICK = [
    "german shepherd",
    "shepherd",
    "husky",
    "malamute",
    "akita",
    "shiba",
    "corgi",
    "chihuahua",
    "french bulldog",
    "doberman",
    "westie",
    "west highland",
    "papillon",
    "pomeranian",
    "samoyed",
    "spitz",
    "malinois",
    "basenji",
    "cairn",
    "scottish terrier",
    "boston terrier",
    "pinscher",
    "min pin",
    "vallhund",
    "elkhound",
    "kelpie",
    "heeler",
    "cattle dog",
    "schipperke",
    "chow",
    "eskimo",
]
FLOP = [
    "labrador",
    "retriever",
    "spaniel",
    "beagle",
    "hound",
    "setter",
    "pointer",
    "poodle",
    "doodle",
    "poo",
    "bernese",
    "rottweiler",
    "mastiff",
    "dachshund",
    "shih tzu",
    "maltese",
    "bichon",
    "pyrenees",
    "vizsla",
    "weimaraner",
    "dalmatian",
    "newfoundland",
    "st. bernard",
    "saint bernard",
]
EMOJI = {
    "\U0001f429": "poodle dog",
    "\U0001f415": "dog",
    "\U0001f408": "cat",
    "\U0001f407": "rabbit",
    "\U0001f430": "rabbit",
    "\U0001f439": "hamster",
    "\U0001f434": "horse",
}
AWAY = r"\b(tail(?: tip)?|tip of (?:the )?tail|paws?|feet|legs?|(?:front|lower|hind|back) legs?|underbelly|belly|underside|back(?! of)|sides? of (?:the )?body|sides?(?=\s*(?:,|$|and\b))|body|neck)\b"


def has(t, w):
    return re.search(r"(?<![a-z])" + re.escape(w), t) is not None


def kind_species(kind):
    k = kind.lower()
    if re.search(r"\bdog\b|\bpuppy\b|\bhound\b|\bterrier\b|spaniel|poodle|shepherd|retriever|bulldog", k):
        return "dog"
    for s, ws in SPEC:
        if any(re.search(r"\b" + re.escape(w) + r"s?\b", k) for w in ws):
            return s
    return "dog" if k else None


def plain(kind, spec):
    """The animal without its breed: a breed word brings that breed's usual face, ears and markings, whatever the photo shows."""
    k = kind.lower()
    if spec == "dog":
        return "puppy" if "puppy" in k else "dog"
    if spec == "cat":
        t = [x for x in re.findall(r"[a-z-]+", k) if x in ("tabby", "tuxedo", "calico", "tortoiseshell", "hairless", "sphynx", "kitten")]
        t = ["hairless" if x == "sphynx" else x for x in t]
        return " ".join(list(dict.fromkeys(t)) + ([] if "kitten" in t else ["cat"]))
    return kind


def chest_words(t):
    """The answer about the chest -> plain colour words, or None."""
    t = re.sub(r"[^a-z ,-]", " ", (t or "").lower().split("\n")[0])
    t = re.sub(r"\b(the|is|are|its|chest|throat|shoulders?|neck|body|fur|coat|colou?rs?|and shoulders)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" ,.-")
    t = re.sub(r"^(and|with|a)\b\s*|\s*\b(and|with|a)$", "", t).strip(" ,")
    n = len(t.split())
    return (
        t
        if 1 <= n <= 8
        and re.search(
            r"white|black|gr[ea]y|brown|tan|cream|ginger|orange|red|gold|yellow|fawn|beige|blue|green|chocolate|silver|apricot|chestnut|tabby|brindle|merle|pink|sable|rust|buff|sand|charcoal|lilac|tortoise|calico",
            t,
        )
        else None
    )


def chest_seen(t, light, f=None):
    """The answer about the chest, corrected by what was measured. light: composer.body_light(), f: the form about the whole pet"""
    if (
        t
        and f
        and re.search(r"white|cream|ivory", f["coat"].lower())
        and coat_colour(f["coat"])
        and re.search(r"black|dark|brown|charcoal|gr[ea]y", t.lower())
        and not re.search(r"white|cream|spot|patch", t.lower())
        and (not light or light[1] < 0.15)
    ):
        return ""
    if not light or not t:
        return t
    l = t.lower()
    if (
        f
        and light[2] < 0.34
        and re.fullmatch(r"\W*(the )?(chest is )?(pure |mostly |creamy )?white\W*", l)
        and not re.search(r"white|cream|pale|light|silver|grizzl", (f["coat"] + " " + f["marks"]).lower())
    ):
        return ""  # a light spot on the chest at most
    if light[0] > 0.60 and not re.search(r"white|cream|gr[ea]y|silver|pale|light|blond|beige|ivory", l):
        return "white"
    if light[1] > 0.75 and not re.search(r"black|dark|brown|chocolate|gr[ea]y|charcoal|brindle|blue", l):
        return "black"
    if light[2] < 0.10 and re.fullmatch(r"\W*(the )?(chest is )?(pure |mostly |creamy )?white\W*", l):
        return ""  # no white fur is to be seen there
    if light[2] < 0.12:
        t = re.sub(
            r"\bwith (a )?(small |tiny )?white (bib|chest|patch|blaze|front|markings?|spot)( on (the )?chest)?",
            "with a tiny white spot",
            t,
            flags=re.I,
        )
    return t


TEXTURE = r"(short|long|medium|medium-length|length|smooth|thick|dense|soft|fluffy|silky|wiry|coarse|curly|wavy|shaggy|wrinkled|plush|fine|sleek|glossy|shiny|rough|woolly|fuzzy|straight|feathered|double|scruffy)"


def coat_colour(coat):
    """'short smooth greyish-brown fur' -> 'greyish-brown' (None when it is more than one plain colour)"""
    t = [x for x in re.findall(r"[a-z-]+", (coat or "").lower()) if not re.fullmatch(TEXTURE + r"|coat|fur|hair|wool|skin|feathers", x)]
    return " ".join(t) if 1 <= len(t) <= 3 and not set(t) & {"and", "with", "over", "on", "or"} else None


def true_colour(coat, lab):
    """The coat's plain colour word against the fur as measured (median Lab of the head): a better word where the two clearly contradict each other, else None."""
    h = (coat_colour(coat) or "").lower()
    if not h or lab is None:
        return None
    L, a, b = lab
    hue = math.degrees(math.atan2(b, a))
    if (
        re.search(r"gold|tan\b|fawn|cream|yellow|sand|beige|buff|blond|apricot|wheat|light brown", h)
        and not re.search(r"red|ginger|orange|rust", h)
        and a >= 13
        and 50 <= hue <= 60
        and L < 56
    ):
        return "reddish-brown" if L < 45 else "ginger-brown"
    if re.search(r"red\b|reddish|rust|mahogany|chestnut", h) and L > 57 and hue > 57:
        return "golden-orange"
    if re.search(r"cream|beige|fawn|sand|tan\b|buff|ivory", h) and math.hypot(a, b) < 9 and 25 < L < 58:
        return "light grey" if L > 50 else "grey"  # a grey cat called cream is painted cream
    return None


def form(text):
    """'kind | coat | markings | ears | eyes | mouth' -> dict (None when the answer is unusable)."""
    t = re.sub(r"<think>.*?(</think>|$)", " ", text or "", flags=re.S)
    t = next((l for l in t.split("\n") if "|" in l and not re.match(r"\W*kind\W+coat\b|[\W_]*$", l, re.I)), "")
    for e, w in EMOJI.items():
        t = t.replace(e, w)
    t = re.sub(r"<[^>]*>", " ", t)
    p = [re.sub(r"\s+", " ", x).strip(" .;,") for x in t.strip().strip("|").split("|")]
    p = p[:1] + [x or "none" for x in p[1:]]
    if (
        len(p) >= 5
        and re.search(r"\b(fur|hair|coat|skin|feathers)\b", p[0], re.I)
        and not re.search(r"cat|kitten|dog|puppy|rabbit|bunny|pig|hamster|horse|terrier|hound|spaniel|poodle|bird", p[0], re.I)
    ):
        p = [""] + p  # the animal was left out
    if len(p) < 5 or p[0] and not re.search(r"[A-Za-z]{3}", p[0]):
        return None
    return {
        "kind": re.sub(r"[^\x20-\x7e]", "", p[0]).strip(),
        "coat": p[1],
        "marks": p[2],
        "ears": p[3].lower(),
        "eyes": p[4].lower(),
        "mouth": " ".join(p[5:]).lower(),
    }


def species(pets):
    """pets: [{"form", "sam": {noun: score}, "small": narrow answer or None}] -> species of every pet of one photo."""
    out, tie = [], []
    for i, p in enumerate(pets):
        sam = {k: v for k, v in p["sam"].items() if k != "animal"}
        r = kind_species(p["form"]["kind"]) if p["form"] else None
        o = sorted(sam, key=sam.get, reverse=True)
        top, s1 = (o[0], sam[o[0]]) if o else (None, 0.0)
        s2 = sam[o[1]] if len(o) > 1 else 0.0
        if s1 < 0.45:
            out.append(
                "other"
                if r == "dog"
                and sam.get("dog", 0) < 0.1
                and not re.search(
                    r"dog|pupp|hound|terrier|spaniel|poodle|doodle|shepherd|retriever|bull|corgi|pug|collie|husky|papillon|pinscher|schnauzer|chihuahua|mastiff|setter|pointer",
                    p["form"]["kind"].lower(),
                )
                else r or "other"
            )
            continue
        if top in ("ferret", "hedgehog") and r in ("hamster", "guinea pig") and sam.get(r, 0.0) > s1 - 0.15:
            out.append(r)
            continue  # a golden hamster asleep looks like a ferret to SAM
        if top in RARE:
            out.append(top)
            continue
        if r == "other" and top in SMALL | {"cat", "dog"} and (top in SMALL or s1 < 0.8):
            out.append("other")
            continue  # ferret, chinchilla, rat ...: SAM was not asked for them
        if len(o) > 1 and s1 - s2 < 0.04 and {o[0], o[1]} <= SMALL:
            tie.append(i)
            out.append(top)
            continue
        out.append(top)
    if tie:  # near ties of small animals: one vote per reading, all tied pets of the photo together
        v = {}
        for i in tie:
            for a in (kind_species(pets[i]["form"]["kind"]) if pets[i]["form"] else None, pets[i].get("small")):
                if a in SMALL:
                    v[a] = v.get(a, 0) + 1
        if v and sorted(v.values())[-1] > (sorted(v.values())[-2] if len(v) > 1 else 0):
            b = max(v, key=v.get)
            out = [b if i in tie and pets[i]["sam"].get(b, 0) > 0.5 else s for i, s in enumerate(out)]
    return out


def _clauses(t):
    """Markings of the head and chest only: names of other body parts are taken out of the lists."""
    keep = []
    for c in re.split(r"\s*;\s*", t):
        if re.search(AWAY, c, re.I):
            c = re.sub(r"(?:,\s*and|,|\band)\s+(?:the\s+|white\s+)?" + AWAY + r"(?=\s*(?:,|$|and\b))", "", c, flags=re.I)  # "..., and paws"
            c = re.sub(r"\b(?:the\s+)?" + AWAY + r"\s*(?:,\s*and|,|and)\s+", "", c, flags=re.I)  # "back and head"
            c = re.sub(r"\s*\b(?:on|over|along|across|of|with)\s+(?:the\s+|white\s+)?" + AWAY, "", c, flags=re.I)
            c = re.sub(r"\b(?:the\s+)?" + AWAY, "", c, flags=re.I)
        c = re.sub(r"\s+", " ", c).strip(" ,")
        c = re.sub(r"\b(?:on|over|along|and|of|with|the|to|in)$", "", c).strip(" ,")
        c = re.sub(r"\s+,", ",", c)
        if len(c.split()) > 1:
            keep.append(c)
    return "; ".join(keep)


PLAIN = r"(?:(?:light|pale|medium|dark|soft|warm)(?:er)?[ -])?(?:[a-z]+ish[ -])?(?:gr[ea]y|brown|ginger|orange|tan|cream|golden|gold|apricot|fawn|beige|silver|chocolate|red|sand|buff)(?:[ -](?:gr[ea]y|brown|ginger|orange|tan|cream))?"


def phrase(
    f,
    spec,
    tongue=0.0,
    open_m=0.0,
    q_eye=None,
    q_ear=None,
    tip=False,
    flash=False,
    chest=None,
    yellow=None,
    ear=None,
    light=None,
    same=None,
    short=False,
    hidden=False,
    lab=None,
    earless=False,
    back=None,
    bare=False,
    pair=False,
    state=None,
    length=None,
):
    """-> (words, facts). tongue / open_m: SAM scores on the head close-up; q_eye, q_ear: narrow answers."""
    facts = {"species": spec, "ears": None, "eyes": None, "mouth": None}
    noun = {"other": "pet"}.get(spec, spec)
    if f is None:
        return ("a " + noun, facts)
    kind = re.sub(r"\s*\(.*?\)", "", f["kind"]).strip(" .,")
    r = kind_species(kind)
    if spec == "bird" and (
        re.search(r"\b(duck|chicken|hen|rooster|goose)\b", kind.lower()) or r == "dog" and not re.search(r"\bdog\b|\bpuppy\b", kind.lower())
    ):
        r = spec
    if spec != "other" and r != spec:  # the form named another animal: keep only its adjectives
        adj = re.search(r"(long|short|medium)[- ]hair(ed)?|fluffy|curly|lop[- ]eared", kind.lower())
        kind = ((adj.group(0) + " ") if adj else "") + noun
        r = spec
    kind = kind or noun
    kl = kl0 = kind.lower()
    if "french bulldog" in kl and re.search(r"hang|fold|flop|droop", f["ears"]) and q_ear in (None, "hanging", "folded"):
        kind = "English bulldog"
        kl = kind.lower()
    # ears
    e = (
        "hanging"
        if re.search(r"hang|flop|droop|lop|down", f["ears"])
        else "folded" if "fold" in f["ears"] else "upright" if re.search(r"upright|erect|prick|stand|up\b", f["ears"]) else None
    )
    if "one" in f["ears"]:
        e = None
    if q_ear is not None and e:
        e = e if q_ear == e else ("folded" if {e, q_ear} == {"hanging", "folded"} else None)
    if spec == "dog":
        if e in ("hanging", "folded") and any(b in kl for b in PRICK) or e == "upright" and any(b in kl for b in FLOP):
            kind = "puppy, a mixed breed dog" if "puppy" in kl else "mixed breed dog"
            kl = kind
        ears = {"hanging": "hanging ears", "folded": "folded ears hanging to the sides", "upright": "upright ears"}.get(e)
    elif spec == "rabbit":
        ears = {
            "hanging": "short floppy ears sticking out to the sides" if short else "long lop ears hanging down beside the head",
            "upright": "upright ears",
        }.get(e)
        e = e if e != "folded" else None
        kind = kind if e == "hanging" or "lop" not in kl else noun
        kind = re.sub(r"lop[- ]eared ", "", kind, flags=re.I)
    elif spec == "cat":
        ears = "folded ears" if e == "folded" and "fold" in kl else None
        e = "upright" if e == "upright" else None
        kind = kind if ears else re.sub(r"scottish fold cat", "cat", kind, flags=re.I)
    else:
        ears = None
        e = None
    if spec == "dog" and e == "folded" and re.search(MANE, kl0):
        ears = e = None
    if spec == "rabbit" and pair:
        ears, e, ear = "one ear standing up and the other ear hanging down", None, None
    facts["ears"] = e
    if ear:  # measured: much darker than the head
        ears = {
            "short floppy ears sticking out to the sides": "short floppy %s ears sticking out to the sides",
            "long lop ears hanging down beside the head": "long %s lop ears hanging down beside the head",
            "folded ears hanging to the sides": "folded %s ears hanging to the sides",
            "hanging ears": "hanging %s ears",
            "upright ears": "upright %s ears",
            "folded ears": "folded %s ears",
        }.get(ears, "%s ears") % ear
    if spec in ("dog", "cat", "rabbit", "horse") and not re.search(
        r"\b(dogs?|cats?|rabbits?|horse|pony|foal|puppy|kitten|bulldog|bunny)\b", kind.lower()
    ):
        kind += " " + noun
    # coat and markings
    coat = re.sub(r"\s+", " ", f["coat"]).strip(" .,")
    coat = (
        ""
        if re.fullmatch(r"(none|n/a|unknown|-)?", coat, re.I)
        else coat if re.search(r"fur|hair|coat|skin|feather|wool|plumage", coat, re.I) else coat + (" feathers" if spec == "bird" else " fur")
    )
    if yellow is not None and yellow < 7:  # "cream" is said of any pale coat, and painted golden: hardly any yellow in the fur = white
        c = lambda t: re.sub(r"\b(pale |light )?cream(y)?(-white|-coloured|-colored)?\b", "white", t, flags=re.I) if t else t
        coat, chest = re.sub(r"white and white|white white", "white", c(coat)), c(chest)
        f = {**f, "marks": f["marks"] if "white" in f["marks"].lower() else c(f["marks"])}
    m = "" if re.fullmatch(r"(none|no markings|solid.*|n/a|-)", f["marks"], re.I) else _clauses(f["marks"])
    chest = chest_words(chest)
    hue = old = coat_colour(coat)
    new = true_colour(coat, lab)
    back = chest_words(c(back) if yellow is not None and yellow < 7 else back)
    if new:
        chest = (
            new
            if chest
            and (
                chest == hue
                or re.search(r"\b(ginger|gold\w*|tan|orange|red|fawn|apricot|rust|cream|beige|brown)\b", chest)
                and len(chest.split()) < 3
            )
            else chest
        )
        coat = coat.replace(hue, new) if hue in coat else re.sub(re.escape(hue.split()[-1]), new, coat)
        hue = new
    if (
        spec == "dog"
        and re.search(r"cream|tan\b|fawn|gold|beige|sand|apricot", coat.lower())
        and hue
        and "white" not in (coat + " " + (chest or "")).lower()
    ):  # faint spots on the skin of a pale dog would be painted as a Dalmatian's
        chest = (
            re.sub(r"\s*\b(with|and) (a few |some |small |tiny |dark |light |faint |brown |black |gr[ea]y )*(spots|speckles|flecks)$", "", chest)
            if chest
            else chest
        )
        m = re.sub(
            r"(,? and|,|;)?\s*(small |tiny |dark |light |faint |brown |black |gr[ea]y )*(spots|speckles|flecks) on (the )?chest", "", m, flags=re.I
        ).strip(" ,;")
    if spec == "dog" and "brindle" in (coat + " " + kind).lower():  # "brindle" alone is painted as spots on tan
        pale = re.search(r"grey|gray|tan|fawn|cream|silver|golden|beige|sand", coat.lower()) if light and light >= 48 else None
        b = (
            "dark brown"
            if light is None or light < 50 and not pale
            else (
                "brown"
                if not pale
                else "light " + pale.group(0).replace("gray", "grey") + "-brown" if pale.group(0) in ("grey", "gray") else "light " + pale.group(0)
            )
        ) + " brindle"
        tx = [x for x in dict.fromkeys(re.findall(r"[a-z-]+", coat.lower())) if re.fullmatch(TEXTURE, x)]
        coat = " ".join(
            tx + [b] + (["and white"] if "white" in coat.lower() else []) + ["fur with thin dark stripes" if pale else "fur with thin black stripes"]
        )
        m = "; ".join(
            x
            for x in (
                re.sub(
                    r"\s+",
                    " ",
                    ", ".join(
                        y
                        for y in c.split(",")
                        if not re.search(
                            r"brindl|strip|fleck|streak|brown|tan\b|on (the )?(forehead|cheeks?|muzzle|head)\s*$|^\s*(and )?(the )?(forehead|cheeks?|muzzle|head)\s*$",
                            y,
                            re.I,
                        )
                        or "white" in y.lower()
                    ),
                ).strip(" ,")
                for c in m.split(";")
            )
            if x
        )
        if chest and "white" not in chest:
            chest = b
    elif (
        same
        and chest
        and hue
        and re.fullmatch(
            r"(?:(?:light|pale|medium|dark|soft|warm)(?:er)?[ -])?(?:[a-z]+ish[ -])?(?:gr[ea]y|brown|ginger|orange|tan|cream|golden|gold|apricot|fawn|beige|silver|chocolate|red|sand|buff)(?:[ -](?:gr[ea]y|brown|ginger|orange|tan|cream))?",
            chest,
        )
    ):
        chest = hue  # measured: body and head are alike
    if spec == "dog":  # brown on brown: the painter would make a Dalmatian of it
        calm = lambda t: (
            re.sub(
                r"^((?:light |pale |dark |medium |golden[ -]|reddish[ -]|greyish[ -])*(?:brown|tan|fawn|gr[ea]y|beige|sand|cream)) (?:with|and) (?:a few |some |small |tiny |faint |dark(?:er)? |light(?:er)? |brown(?:ish)? |tan |gr[ea]y(?:ish)? )+(?:spots?|speckles|flecks|ticking|mottling|patches|markings)$",
                r"\1",
                t,
            )
            if t
            else t
        )
        chest, back = calm(chest), calm(back)
    if back:
        if spec == "dog" and "brindle" in coat and "white" not in back:
            back = re.sub(r"\s*fur with.*", "", coat).split(" and ")[0].replace("short smooth ", "").strip()
        elif new and (
            back == old or re.search(r"\b(ginger|gold\w*|tan|orange|red|fawn|apricot|rust|cream|beige|brown)\b", back) and len(back.split()) < 3
        ):
            back = new
        elif same and hue and re.fullmatch(PLAIN, back):
            back = hue
    head = (coat + " " + m + " " + kind).lower()
    if "black" in head and not re.search(
        r"brown|tan\b|ginger|orange|cream|gold|fawn|red\b|reddish|rust|apricot|chocolate|beige|caramel|buff|sand|copper|yellow|calico|tortoise|tabby|brindle|merle|honey|liver|mahogany",
        head,
    ):
        dark = lambda t: (
            re.sub(
                (
                    r"\b((very|dark|deep|blackish)[- ])*(chocolate[- ]brown|chocolate|brown)\b"
                    if spec == "cat"
                    else r"\b((very|dark|deep|blackish)[- ])+(chocolate[- ]brown|chocolate|brown)\b"
                ),
                "black",
                t,
            )
            if t
            else t
        )
        chest, back = dark(chest), dark(back)
    # eyes
    ey = f["eyes"]
    eyes = None
    if state == "closed":
        eyes = "closed eyes"
        facts["eyes"] = "closed"
    elif state == "hidden" and spec == "dog" and re.search(SHAGGY, (kind + " " + coat).lower()):
        eyes = "eyes covered by the long fur"
        facts["eyes"] = "covered"
    elif state != "open":
        pass
    else:
        facts["eyes"] = "open"
        c = re.sub(r"\b(eyes?|colou?red|and|both|with)\b", " ", ey)
        c = re.sub(r"\s+", " ", c).strip(" ,.")
        if spec in ("dog", "cat") and re.search(r"red|pink|white|violet|purple|silver|glow", c):
            c = ""  # flash light, not a colour
        if flash and (spec == "dog" or re.search(r"blue|dark|brown|black", c)):
            c = "dark brown" if spec == "dog" else ""
        if c and len(c) < 26 and not (spec == "cat" and re.search(r"brown|black|dark|hazel", c)) and not re.search(r"open|unknown|none|visible", c):
            eyes = c + " eyes"
        if (
            spec == "cat"
            and eyes
            and "blue" not in eyes
            and re.search(r"siamese|ragdoll|birman|himalayan|balinese|colou?r ?point", kl0)
            and re.search(r"cream|white|beige|fawn|pale|light", coat.lower())
            and re.search(r"mask|(dark|brown|gr[ea]y|black|chocolate|blue)[^;,]*(face|ears|muzzle)", (f["marks"] + " " + (ear or "")).lower())
        ):
            eyes = "blue eyes"  # these cats always have blue eyes, warm light turns them amber
    # mouth
    mo = f["mouth"]
    mouth = None
    if spec in ("dog", "cat", "horse", "other"):
        if "tongue" in mo and tongue >= 0.70:
            mouth = (
                "open mouth with the tongue showing" if open_m >= 0.60 and not tip else "mouth almost closed with only the tip of the tongue showing"
            )
            facts["mouth"] = "tongue"
        elif re.search(r"open", mo) and "tongue" not in mo and open_m >= 0.70:
            mouth = "open mouth"
            facts["mouth"] = "open"
        elif "closed" in mo and "open" not in mo and "tongue" not in mo and tongue < 0.5:
            mouth = "closed mouth"
            facts["mouth"] = "closed"
    elif tongue < 0.5:
        facts["mouth"] = "closed"
    kind = (
        kind[0].lower() + kind[1:]
        if re.match(
            r"(Tabby|Black|White|Grey|Gray|Ginger|Orange|Long|Short|Domestic|Mixed|Calico|Tortoise|Guinea|Hamster|Rabbit|Lop|Brown|Golden[- ]brown|Tuxedo|Poodle|Pug|Horse|Cream|Scruffy|Brindle|Fluffy)",
            kind,
        )
        else kind
    )
    breed = kind
    kind = plain(kind, spec)
    if earless and not re.search(SHAGGY, (breed + " " + coat).lower()):
        kind = breed
        ears = facts["ears"] = None  # no ear is to be seen: the breed says what they look like
    if hidden:
        kind = breed
        facts["hidden"] = True
        ears = {"hanging": "hanging ears", "folded": "hanging ears", "upright": "upright ears"}.get(
            e or ("hanging" if re.search(r"hang|fold|flop|droop", f["ears"]) else None)
        )
        eyes = "dark brown eyes" if spec == "dog" else "open eyes"
        facts["ears"] = None  # nothing of the face to go by: the breed says what it looks like
    facts["parts"] = {
        "bare": bool(bare),
        "length": length,
        "breed": breed,
        "chest": chest,
        "back": back,
        "kind": kind,
        "coat": coat[:1].lower() + coat[1:],
        "marks": m[:1].lower() + m[1:],
        "ears": ears,
        "eyes": eyes,
        "mouth": mouth,
    }
    return say(facts["parts"]), facts


SHAGGY = r"puli\b|komondor|sheep ?dog|bearded|briard|havanese|lhasa|shih|maltese|yorkshire|tibetan|poodle|doodle|afghan|shag|skye|wheaten|curly"


def eye_state(form, votes):
    """Are the eyes open? form: the form's word for them, votes: the narrow answers for several views -> "open", "closed", "hidden" or None (not sure)"""
    n = {k: sum(k in v for v in votes) for k in ("open", "closed", "hidden")}
    shut = "closed" in (form or "")
    if (
        n["closed"] >= 3
        or len(votes) == 4
        and "closed" in votes[3]
        and "closed" in votes[0] + votes[1]
        or shut
        and (n["closed"] >= 2 or n["closed"] and not n["open"])
    ):
        return "closed"  # the last view, the eyes enlarged from the photo, is the best one
    if n["hidden"] >= 3 or n["hidden"] == 2 and not n["open"] and not shut:
        return "hidden"
    return "open" if n["open"] >= 2 or n["open"] == len(votes) else None


def face_hidden(f, spec, q_eye, n_eyes, n_ears):
    """The photo shows neither eyes nor ears of this dog or cat (and it is no breed whose fur always covers them)."""
    return bool(
        f
        and spec in ("dog", "cat")
        and not n_eyes
        and not n_ears
        and "hidden" in f["eyes"]
        and q_eye == "hidden"
        and not re.search(SHAGGY, (f["kind"] + " " + f["coat"]).lower())
    )


def black_and_white(p):
    """White fur on the head and no other colour than black, grey and white anywhere: then every tint of the white is the light of the photo."""
    head = ((p or {}).get("coat") or "") + " " + ((p or {}).get("marks") or "")
    t = (head + " " + ((p or {}).get("chest") or "")).lower()
    return "white" in head and not re.search(
        r"brown|tan\b|ginger|orange|cream|gold|fawn|red\b|reddish|rust|apricot|chocolate|beige|caramel|buff|sand|copper|yellow|calico|tortoise|tabby|pink|brindle|merle|lilac|cinnamon|blonde|honey|chestnut|sable|amber|peach|biscuit|auburn|russet|tawny|toffee|wheat|mahogany|liver|bronze",
        t + " " + ((p or {}).get("kind") or "").lower(),
    )


def neutral(p):
    """Black, white and grey are the only colours that anybody saw on this pet: brown strokes on it come from the lamp or from the painter."""
    t = " ".join((p or {}).get(k) or "" for k in ("coat", "marks", "chest", "back", "kind")).lower()
    return bool(re.search(r"white|black|gr[ea]y|silver|charcoal|slate|blue", t)) and not re.search(
        r"brown|tan\b|ginger|orange|cream|gold|fawn|red\b|reddish|rust|apricot|chocolate|beige|caramel|buff|sand|copper|yellow|calico|tortoise|tabby|brindle|merle|lilac|cinnamon|blond|honey|seal|point|mask|bronze|liver|bare|skin|taupe|mahogany|chestnut|sable|amber|peach|biscuit|auburn|russet|tawny|toffee|wheat",
        t,
    )


def same_coat(p):
    """Do the words for the head's coat and for the chest share a colour?"""
    c = set(re.findall(r"[a-z]+", (p.get("chest") or "").lower())) - {
        "and",
        "with",
        "light",
        "dark",
        "short",
        "long",
        "a",
        "of",
        "bib",
        "patches",
        "patch",
        "spots",
        "spot",
        "stripes",
        "stripe",
        "as",
        "head",
        "same",
    }
    h = (p.get("coat") or "").lower().replace("gray", "grey")
    return not c or any(x.replace("gray", "grey") in h for x in c)


BARE = r"hairless|naked|bald|bare skin|no fur|sphynx|xolo|crested"
PATTERN = r"tabby|tortoise|tortie|calico|brindle|merle|harlequin|spot|patch|strip|mask|point|piebald|roan|ticked"


def is_cat(p):
    return bool(re.search(r"\bcat\b|kitten|sphynx", ((p or {}).get("kind") or "").lower()))


def animal(p):
    a = "cat" if is_cat(p) else kind_species((p or {}).get("kind") or "")
    return "animal" if a in (None, "other") else a


def fur_words(p):
    """What the fur below the head feels like."""
    t = ((p or {}).get("coat") or "").lower() + " " + ((p or {}).get("kind") or "").lower() + " " + ((p or {}).get("breed") or "").lower()
    if "feather" in t:
        return "smooth feathers"
    if (p or {}).get("bare"):
        return "bare wrinkled skin" if is_cat(p) else "bare smooth skin and no fur"
    said = "short" if re.search(r"\bshort|smooth|sleek", t) else "long" if re.search(r"\blong|fluffy|shaggy|silky", t) else None
    if said and (p or {}).get("length") and said != p["length"] and not re.search(r"curl|wir[ey]|rough|coarse|poodle", t):
        return "soft fur"  # two readings, two answers
    if (p or {}).get("length") == "short" and not re.search(r"curl|wir[ey]|rough|coarse", t):
        return "short smooth fur"
    if (p or {}).get("length") == "long" and not re.search(r"curl|wir[ey]|rough|coarse|poodle", t):
        return "soft long fur"
    if re.search(BARE, t) and not re.search(r"\bfur\b", ((p or {}).get("coat") or "").lower()):
        return "bare wrinkled skin" if is_cat(p) else "bare smooth skin and no fur"
    return (
        "short smooth fur"
        if re.search(r"\bshort|smooth|sleek", t)
        else (
            "curly fur"
            if re.search(r"curl|woolly|poodle", t)
            else (
                "rough wiry fur"
                if re.search(r"wir[ey]|rough|coarse", t)
                else (
                    "soft long fur"
                    if re.search(r"\blong|fluffy|shaggy|silky|feathered", t)
                    else "dense soft fur" if re.search(r"thick|dense|plush|medium|double", t) else "soft fur"
                )
            )
        )
    )


def strokes(p):
    """The painter gives every coat long tufts and ribbons: it is told how to paint the body."""
    f = fur_words(p)
    return (
        " It has the body of a cat: loose bare skin with soft wrinkles and folds."
        if f == "bare wrinkled skin"
        else (
            " It has the body of a " + animal(p) + ": bare smooth skin in broad, flat strokes, no hair on the neck and the chest."
            if f.startswith("bare")
            else (
                " The fur is short and sleek."
                if f == "short smooth fur"
                else "" if "feather" in f else " The body is painted simply and softly: calm areas of fur, no long separate strands."
            )
        )
    )


def long_fur(p):
    """How much longer the hair of the chest is painted than that of the face."""
    f = fur_words(p)
    return 2.2 if "long" in f else 1.0 if "short" in f else 1.4


def chest_line(p, group):
    """What fills the picture below the head."""
    g = lambda n: None if not (p or {}).get(n) or "same" in p[n] else p[n]
    c, b = g("chest"), g("back")
    c, b = (b, None) if c is None else (c, b)
    f = fur_words(p)
    two = c and b and b != c and BT.name(b)[0] != BT.name(c)[0] and not re.search(r"\bwith\b", c)
    if group:
        return (
            ", the " + c + " chest and the " + b + " shoulders with " + f
            if two and " with" not in b
            else ", the shoulders and the long chest " + ("are " + c + " with " if c else "with ") + f + (" and" if c else "")
        )
    if two:
        return "The throat and the chest are " + c + ", the shoulders and the back are " + b + ", with " + f + "; they fill"
    own = "The " + animal(p) + "'s neck, chest and shoulders" if f.startswith("bare") else None  # a bare chest without an owner becomes a human one
    return (
        ((own or "The neck, chest and shoulders") + " are " + c + ", with " + f + "; they fill")
        if c
        else (own or "The neck, the chest and the shoulders") + ", with " + f + ", fill"
    )


def photo_line(p, group):
    """The same when the photo itself shows the body: no colour words."""
    c, b = (p or {}).get("chest"), (p or {}).get("back")
    if c and c == b and re.fullmatch("white|black|" + PLAIN, c):
        return chest_line(p, group)  # one plain colour: said once more, the painter likes dark shoulders under a dark head
    f = fur_words(p)
    return (
        ", the shoulders and the long chest with " + f + " in the colours of the photo"
        if group
        else ("The " + animal(p) + "'s neck, chest and shoulders, with " if f.startswith("bare") else "The neck, the chest and the shoulders, with ")
        + f
        + " in the colours of the photo, fill"
    )


LIGHTS = [
    (r"dark (chocolate|brown)|chocolate|liver|mahogany", 14, 42),
    (r"charcoal|dark gr[ea]y", 16, 46),
    (r"light brown|tan\b|fawn|sand|buff|wheat|beige|apricot", 52, 82),
    (r"white|ivory", 78, 97),
    (r"cream|blond", 70, 93),
    (r"gold|yellow", 54, 82),
    (r"black", 5, 30),
    (r"ginger|orange|red|rust|copper|chestnut", 36, 72),
    (r"silver|light gr[ea]y|pale gr[ea]y", 54, 84),
    (r"gr[ea]y|blue|slate|lilac", 32, 70),
    (r"brown", 20, 56),
]


def lights(p):
    """How light can fur of this name be under good light? -> (from, to, is it a colour without a tint, does the head have other colours, too) for the main colour of the coat, or None"""
    t = ((p or {}).get("coat") or "").lower()
    hit = [(m.start(), a, b, r) for r, a, b in LIGHTS for m in [re.search(r, t)] if m]
    if not hit or re.search(r"\band\b|brindle|merle|calico|tortoise|harlequin|tabby", t):
        return None
    _, a, b, r = min(hit)
    return (
        a,
        b,
        bool(re.search(r"white|cream|gr\[ea\]y|black|silver", r))
        and not re.search(r"brown", r)
        and not re.search(r"gr[ea]y(ish)?[- ]brown|brown(ish)?[- ]gr[ea]y|taupe", t),
        bool((p or {}).get("marks")) or bool(re.search(PATTERN + "|tuxedo", ((p or {}).get("kind") or "").lower())),
    )


def breed_hint(p):
    """The breed of a dog or cat as the first reading named it, when it is a real one: 'Papillon', 'Persian cat'; else None"""
    b = ((p or {}).get("breed") or "").strip()
    l = b.lower()
    n = re.sub(
        r"\b(dog|puppy|cat|kitten|long|short|medium|haired|hair|domestic|mixed|breed|mix|tabby|tuxedo|calico|tortoiseshell|small|large|black|white|grey|gray|brown|ginger|orange|cream|fluffy|scruffy|brindle|golden[- ]brown|a|an|the)\b|[-,]",
        " ",
        l,
    ).split()
    return b if n and "mixed" not in l and "mix" not in l.split() else None


def breed_word(t, sp="dog"):
    """The answer about the breed -> 'Standard Poodle', or None"""
    t = re.sub(r"[^A-Za-z' -]", " ", (t or "").split("\n")[0])
    t = re.sub(r"\b(dog|puppy|breed|an?|the|looks?|like|this|is|it)\b", " ", t, flags=re.I)
    t = " ".join(t.split())
    t = t if 1 <= len(t.split()) <= 4 and len(t) > 2 and not re.search(r"mix|unknown|none|sure|cross|mutt", t, re.I) else None
    return t + " cat" if t and sp == "cat" and not re.search(r"\bcat\b", t, re.I) else t


def _what(k, coat):
    """The painter takes a chinchilla for a rabbit of that colour: it is told what the animal looks like."""
    if "chinchilla" not in k.lower():
        return None
    c = coat_colour(coat) or ""
    return (
        "a pet chinchilla, a small plump rodent with a short blunt face, big round thin ears and dense velvety "
        + (c + " " if c else "")
        + "fur, not a rabbit"
    )


def naked(coat):
    """'short smooth black fur' -> 'bare smooth black skin'; long hair of a crested dog stays on its head"""
    c = coat_colour(coat) or ""
    return (coat + " on the head only") if re.search(r"long|silky|fluffy|shaggy", coat.lower()) else "bare " + (c + " " if c else "") + "skin"


def overrule(facts, line):
    """The user's own words for one pet win over everything that was read from the photo about the same thing; the rest (length of the fur, bare skin ...) stays.
    told: closed eyes, a closed mouth or a visible tongue that they ask for, the check looks for them on the painting.
    blue: blue eyes or a blue tongue that they ask for, the colour step leaves them blue."""
    l, fa = line.lower(), {**facts, "own": line}
    named = (
        "dog"
        if re.search(r"\bdog\b|\bpuppy\b|\bhound\b|terrier|spaniel|poodle|shepherd|retriever|labrador|bulldog", l)
        or any(b in l for b in PRICK + FLOP)
        else (
            "bird"
            if re.search(r"\b(duck|chicken|hen|rooster|goose|owl)\b", l)
            else next((s for s, ws in SPEC if any(re.search(r"\b" + re.escape(w) + r"s?\b", l) for w in ws)), None)
        )
    )
    if named:
        fa["species"] = named
    if re.search(r"\beye[sd]?\b|asleep|sleep|awake", l):
        fa.update(eyes=None, blue_eyes=False, odd_eyes=None)
    if re.search(r"\bear(s|ed)?\b", l):
        fa["ears"] = None
    if re.search(r"mouth|tongue|teeth|smil", l):
        fa.update(mouth=None, blue_tongue=False, held=False)
    fa["said"] = [k for k, r in ABOUT.items() if re.search(r, l)]
    fa["told"], fa["blue"] = asked(l), [k for k, r in BLUE.items() if re.search(r, l)]
    if fa.get("parts") and (
        coat_colour(l) or re.search(COLOUR + r"|\b(chest|body|neck|back|belly|bib|shoulders?)\b", re.sub(r"\b[a-z]+[- ](eyes?|eyed)\b", "", l))
    ):  # the fur keeps its length, its colours come from the photo alone
        fa["parts"] = {
            **fa["parts"],
            "coat": " ".join(
                re.findall(r"\b" + TEXTURE + r"\b", (fa["parts"].get("coat") or "").lower())
                + ["feathers" if "feather" in (fa["parts"].get("coat") or "") else "fur"]
            ),
            "marks": "",
            "chest": None,
            "back": None,
        }
    return fa


COLOUR = r"\b(white|black|gr[ea]y|brown|tan|cream|ginger|orange|red|gold(en)?|yellow|fawn|beige|blue|green|chocolate|silver|apricot|chestnut|tabby|brindle|merle|sable|rust|buff|sandy?|charcoal|lilac|tortoiseshell|calico|tricolou?r|liver|spotted|striped)\b"
ABOUT = {"eyes": r"\beye[sd]?\b|asleep|sleep|awake", "ears": r"\bear(s|ed)?\b", "mouth": r"mouth|tongue|teeth|smil"}


BLUE = {
    "eye": r"\b(blue|gr[ea]y)[ -](gr[ea]y |green )?eye|\beyes?( is| are)? (light |pale )?(blue|gr[ea]y)\b",
    "tongue": r"\b(blue|black|purple)([ -](blue|black|purple))* tongue|\btongue( is)? (blue|black|purple)\b",
}
TOLD = (  # the last one that fits counts: the tip of the tongue can stick out of a closed mouth
    ("eyes", "closed", r"\bshut eyes\b(?! open)|\beyes shut\b|\b(asleep|sleeps|sleeping(?! (bag|basket|mat|place)))\b"),
    ("mouth", "closed", r"\bshut mouth\b(?! open)|\bmouth shut\b"),
    ("mouth", "tongue", r"\btongue( (hangs|hanging|sticks|sticking|slightly))* (out|visible|showing)\b|\bout (its|his|her|the) tongue\b"),
)


def asked(l):
    """Closed eyes, a closed mouth or a visible tongue that the user's own words ask for."""
    t = re.sub(r"[-:\s]+", " ", l.replace("\u2019", "'"))
    t = re.sub(r"\b(half|almost|nearly|partly|partially|slightly|semi) (closed|shut)\b", "open", t)  # the reader calls such eyes open
    if not re.search(r"\bopen mouth\b|\bmouth[^,.;]* open\b", t):
        t = re.sub(r"\b(no|without)( \w+)? tongue\b|\btongue (is )?not\b", "mouth shut", t)
    t = re.sub(r"\b(no|not|never|without|instead of|\w+n't)\b( with\b)?.*?(?=[,.;]|\b(and|but|with)\b|$)", "-", t)
    t = re.sub(r"\bclosed\b", "shut", re.sub(r" (is|are|both|fully|tightly|completely|firmly|wide|slightly)\b", "", t))
    t = re.sub(r"(^|[,.;] ?|\b(its|his|her|the|both|with|and) )(eyes|mouth) and (its |the )?(eyes|mouth) shut\b", r"\1\3 shut, \5 shut", t)
    t = re.sub(r"\bshut (eyes|mouth) and (eyes|mouth)\b(?! (open|-))", r"shut \1, shut \2", t)
    return {k: v for k, v, r in TOLD if re.search(r, t)}


def not_said(faults, facts):
    """The user's own words win over the photo: no fault and no hint about a thing that they speak of. Too many ears, eyes at the wrong place and what contradicts the words themselves stay."""
    keep = {"extra ears", "third ear", "ear in front", "eyes moved", "eyes opened"}
    if (facts.get("told") or {}).get("mouth"):
        keep |= {"tongue added", "mouth opened", "tongue lost"}
    said = [ABOUT[k] for k in facts.get("said") or ()]
    return [f for f in faults if f[0] in keep or not any(re.search(r, f[0].lower()) for r in said)]


def told(facts, words):
    """What the painter is told about a pet."""
    return facts.get("own") or seen(facts.get("parts"), facts) or words


def seen(p, facts):
    """The first try: the picture alone says what the head looks like. Words about markings, ears or colours of the head would be painted from memory, at the wrong place.
    Only a coat of one plain colour is named, because the painter likes to add orange and blue patches to it."""
    if not p:
        return None
    if facts.get("hidden"):
        return say(p)
    k = p["kind"]
    coat = p.get("coat") or ""
    if _what(k, coat):
        return _what(k, coat)
    t = (k + " " + coat + " " + (p.get("breed") or "")).lower()
    out = k
    if p.get("bare") and is_cat(p):
        out = k = "sphynx cat"
    if (
        p.get("bare") or facts.get("species") == "dog" and re.search(BARE, t) and not re.search(r"\blong|silky|fluffy", coat.lower())
    ) and not re.search("hairless|sphynx", k):
        out = "hairless " + k
    if coat_colour(coat) and not p.get("marks") and not re.search(PATTERN, t):
        out += " with " + (naked(coat) if p.get("bare") else coat)
    more = [
        w
        for w in (
            {"closed": "closed eyes", "covered": "eyes covered by the long fur"}.get(facts.get("eyes")),
            p.get("ears") if facts.get("species") == "rabbit" and re.search(r"hanging", p.get("ears") or "") else None,
        )
        if w
    ]
    if more:
        out += (" and " if " with " in out else " with ") + " and ".join(more)
    return ("an " if re.match(r"[aeiou]", out, re.I) else "a ") + out


PATTERN = r"strip|tabby|tortie|tortoise|calico|spot|brindle|merle|point|patch(?:es)? of|mottl|speckl|ticked|roan|silver"


FACES = r"\bpug\b|poodle|bichon|yorkshire|husky|bull ?dog|\bboxer\b|boston terrier|shih ?tzu|pekingese|chihuahua|dachshund|bull terrier|shar[- ]?pei|chow|siamese|persian|exotic shorthair|sphynx|himalayan"


def of_breed(p, sure=True):
    """The parts with the breed as the kind of animal. Turned to the front, the painter has to invent the shape of the head: the right breed helps (a pug got the long
    nose of a mongrel without it), a wrong one does harm. sure: only breeds whose face nobody mistakes; else any real breed. None: nothing to add"""
    b = breed_hint(p)
    if not b or b.lower() == (p.get("kind") or "").lower() or sure and not re.search(FACES, b, re.I):
        return None
    animal = (p.get("kind") or "").split(" ")[-1]
    return {**p, "kind": b if re.search(r"\b(dog|cat|puppy|kitten)\b", b, re.I) or animal not in ("dog", "cat", "puppy", "kitten") else b + " " + animal}


def greys(text, dark):
    """Plain "grey" is painted as a light tabby. dark: Lab lightness of the darker fur of the head -> the phrase with the shade that the photo shows"""
    if not text or dark is None or dark >= 36 or re.search(PATTERN, text, re.I):
        return text
    return re.sub(r"(?<![-\w])(?<!dark )(?<!light )(?<!pale )gr[ea]y(?![-\w])", "solid dark grey", text, flags=re.I)


def say(p, drop=()):
    """The phrase for the painter without the parts in `drop`."""
    if not p:
        return None
    k = re.sub(r"\blop[- ]eared\s+", "", p["kind"], flags=re.I) if "ears" in drop else p["kind"]
    out = (
        ("an " if re.match(r"[aeiou]", k, re.I) else "a ")
        + k
        + (" with " + p["coat"] + ("" if same_coat(p) else " on the head") if p["coat"] and "coat" not in drop else "")
    )
    for n in ("marks", "ears", "eyes", "mouth"):
        t = p.get(n) if n not in drop else None
        if t and n == "marks" and "ears" in drop:
            t = "; ".join(x for x in t.split("; "))
        if t:
            out += ", " + t
    return re.sub(r"\s+", " ", out)
