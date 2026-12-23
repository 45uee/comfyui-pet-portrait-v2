"""A second look at the portraits that batch.py made: photo and portrait side by side, for you or for Claude.

    python second_look.py OUT             makes OUT/look/<name>.jpg: the photo, the heads cut out of it, the portrait
    python second_look.py OUT --claude    also asks Claude about every portrait and sorts them into three groups:
        good      at least one "pass" and no "fail"
        look      only small faults every time: look at it yourself
        rejected  one "fail": the portrait moves to OUT/rejected/
    Claude looks twice, and up to four times if it finds only small faults.

Run batch.py with --keep, otherwise the heads are missing. After --claude run batch.py again with --seed 304 (its hand is close to that of
seed 1): it paints what is missing in OUT/final/. Then ask again: Claude is not asked twice about the same portrait. When you find a rejected
one good, move it back to OUT/final/ without the number in its name (rex_1.jpg becomes rex.jpg): it stays there.
With two machines bring their OUT folders together first. Then run this once, on one of them.

--claude sends photos and portraits to Anthropic. It needs the package anthropic in the Python that runs this script
("/root/venv/bin/python -m pip install -U anthropic") and a sign-in ("ant auth login", or ANTHROPIC_API_KEY).
OUT/second_look.txt    everything that is not good, with the reason
OUT/second_look.jsonl  every answer
"""

import argparse
import base64
import glob
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # the Python of ComfyUI's portable version leaves the script's folder out
from batch import open_photo, records

# As tested. With "high" 3 of the 37 portraits that most inspectors reject got past two looks, with "max" 0.5 on average.
MODEL, EFFORT = "claude-opus-5-6", "max"
PRICE = 4.0, 20.0  # US$ per million tokens in and out, December 2026
FAULTS = ["count", "species_breed", "colour_pattern", "ears", "eyes", "mouth", "anatomy", "leftover", "composition", "style"]
ANSWER = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "mild", "fail"]},
        "faults": {"type": "array", "items": {"type": "string", "enum": FAULTS}},
        "note": {"type": "string", "description": "what is wrong and where, at most 25 words; empty for pass"},
    },
    "required": ["verdict", "faults", "note"],
    "additionalProperties": False,
}
RULES = """You are a strict, experienced quality inspector in a shop that sells painted pet portraits. You inspect a finished portrait against the photo the customer sent.

The picture shows side by side: LEFT the customer's photo; {heads}RIGHT the finished portrait, the only thing you grade.

What the shop promises: every pet of the photo whose face can be seen, painted as an upright bust (head, neck, chest) on one flat pastel background; the head turned as in the photo; collars, harnesses, clothes, toys, hands and everything else removed; a visible painterly style. So these are NOT faults: another body pose, an invented chest, parts that were hidden or cut off in the photo completed in a plausible way, a pastel background, brushstrokes, tidier fur, better light, a normal eye colour instead of flash glow, tiny, blurred or faceless animals in the background left out, toys and pictures of animals left out.

Check one by one, comparing with the photo{and_heads}:
1 number of pets; 2 animal and look of the breed: would the owner recognise THIS pet at once; 3 colours and pattern of the coat on head and chest; 4 ears: number, shape, position; 5 eyes: open or closed, colour, both sound; 6 mouth and tongue; 7 anatomy: extra ear, limb, lump, melted or doubled face, straight cut edges, holes, body missing at the bottom; 8 leftovers: collar, leash, clothes, object, hand, text; 9 composition: head complete, nothing important covered in groups, background flat and clean.

Verdict for the portrait as a whole:
- "fail": a normal customer would send it back: not clearly their pet, or something is plainly wrong at first glance (wrong or missing pet, clearly wrong coat colour or pattern, wrong ears, eyes open instead of closed, extra parts, deformed face, leftover object, missing chest).
- "mild": a small deviation that most customers would accept.
- "pass": good.
Do not be polite and do not be petty: judge like the customer who pays for it."""
HEADS = "MIDDLE (small) the head of every pet cut out of that photo, turned upright and enlarged (blurred fill below it: only a help for you to see the details, not a product); "


def group(looks, most):
    """good, look or rejected; None as long as another look is needed. eval/evaluate.py measures this rule."""
    verdicts = [x["verdict"] for x in looks]
    if "fail" in verdicts:
        return "rejected"
    if len(looks) < min(2, most) or ("pass" not in verdicts and len(looks) < most):
        return None
    return "good" if "pass" in verdicts else "look"


def notes(d):
    return "; ".join(x["note"] for x in d["looks"] if x["note"])


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def find_photo(record, folder):
    """The photo where batch.py found it, or in --photos."""
    name = record["photo"].replace("\\", "/").rsplit("/", 1)[-1]
    for p in (record["photo"], os.path.join(folder, name)):
        if os.path.isfile(p) and md5(p) == record["md5"]:
            return p


def side_by_side(photo, heads, portrait, dst):
    """1560 x 800: small enough that nobody scales it down before looking at it."""
    from PIL import Image

    w, h = 1560, 800
    im, left = Image.new("RGB", (w, h), "white"), 630 if heads else 906
    a = open_photo(photo)
    a.thumbnail((left, h), Image.LANCZOS)
    im.paste(a, (0, (h - a.height) // 2))
    s = min(266, h // max(1, len(heads)))
    for k, p in enumerate(heads):
        im.paste(Image.open(p).convert("RGB").resize((s, s), Image.LANCZOS), (644, k * s))
    im.paste(Image.open(portrait).convert("RGB").resize((640, h), Image.LANCZOS), (920, 0))
    im.save(dst, "JPEG", quality=90, comment=md5(portrait))


def shows(look, key):
    """Was this picture made from exactly this portrait? The file times do not tell after a copy."""
    from PIL import Image

    try:
        with Image.open(look) as im:
            return im.info.get("comment") == key.split()[0].encode()
    except OSError:
        return False


def ask(client, picture, heads):
    """One look -> {"verdict", "faults", "note", "tokens": [in, out]}; None without a usable answer."""
    with open(picture, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode()
    r = client.beta.messages.create(
        model=MODEL,
        max_tokens=20000,
        system=RULES.format(heads=HEADS if heads else "", and_heads=" and the cut-out head" if heads else ""),
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": ANSWER}},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                    {"type": "text", "text": "Inspect this portrait."},
                ],
            }
        ],
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if r.stop_reason != "end_turn":  # refusal, schema_enforcement_failed, max_tokens
        return None
    return {**json.loads("".join(b.text for b in r.content if b.type == "text")), "tokens": [r.usage.input_tokens, r.usage.output_tokens]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="the --out folder of batch.py")
    p.add_argument("--claude", action="store_true", help="ask Claude, move the rejected portraits to OUT/rejected/")
    p.add_argument("--looks", type=int, default=4, help="the most looks at a portrait (default 4); after two looks a pass is enough")
    p.add_argument("--photos", default="", help="the folder of the photos, if they are not where batch.py read them")
    p.add_argument("--workers", type=int, default=6, help="how many portraits at the same time")
    args = p.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    dst = os.path.abspath(args.out)
    last, jobs, lines = records(dst), [], []
    if not last:
        raise SystemExit(f"There is no log of batch.py in {dst}")
    os.makedirs(os.path.join(dst, "look"), exist_ok=True)
    seen, answers = {}, os.path.join(dst, "second_look.jsonl")
    if args.claude and os.path.isfile(answers):
        with open(answers, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:  # half a line: a run was cut off here
                    continue
                seen[d["md5"]] = d
    for name, r in sorted(last.items()):
        portrait, look = os.path.join(dst, "final", name + ".jpg"), os.path.join(dst, "look", name + ".jpg")
        if not os.path.isfile(portrait):
            continue
        photo, key, t = find_photo(r, args.photos), f"{md5(portrait)} {name}", int(os.path.getmtime(portrait))
        if not photo and key not in seen:
            lines.append(f"{name}: not looked at, the photo {r['photo']} is not there or has changed (use --photos)")
            continue
        heads = sorted(glob.glob(os.path.join(glob.escape(dst), "ref", glob.escape(name) + "_[1-6]_head.jpg")))
        if photo and (not shows(look, key) or int(os.path.getmtime(look)) != t):
            try:
                side_by_side(photo, heads, portrait, look)
            except Exception as e:  # one broken file must not stop the others
                lines.append(f"{name}: not looked at, the portrait or a head in ref/ is broken ({e})")
                continue
            os.utime(look, (t, t))  # the time of its portrait, set last: a picture that is cut off or shows another portrait is made again
        jobs.append({"id": name, "portrait": portrait, "look": look, "heads": len(heads), "md5": key})
    there = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(glob.escape(dst), "final", "*.jpg"))}
    lines += [f"{name}: not looked at, it is in no log of batch.py" for name in sorted(there - set(last))]
    print(f"{len(jobs)} picture(s) in {os.path.join(dst, 'look')}")
    for line in lines[:20]:
        print(line)
    if len(lines) > 20:
        print(f"... and {len(lines) - 20} more")
    if not args.claude or not jobs:
        return

    import anthropic

    client = anthropic.Anthropic(max_retries=5)
    todo = [j for j in jobs if j["md5"] not in seen]

    def inspect(j):
        looks = []
        while group(looks, max(1, args.looks)) is None:
            looks.append(ask(client, j["look"], j["heads"]))
            if looks[-1] is None:  # it is asked again next time
                return {"id": j["id"], "error": "Claude gave no usable answer"}
        return {"id": j["id"], "md5": j["md5"], "at": time.time(), "group": group(looks, 0), "looks": looks}

    def careful(j):
        try:
            return inspect(j)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise SystemExit(f"Claude does not accept this sign-in or key: {str(e)[:300]}")
        except anthropic.APIError as e:
            return {"id": j["id"], "error": f"{type(e).__name__}: {str(e)[:300]}"}
        except (anthropic.AnthropicError, TypeError) as e:
            raise SystemExit(f"No sign-in for Claude ('ant auth login' or ANTHROPIC_API_KEY) or the package anthropic is too old: {str(e)[:100]} ...")

    failed, lock = {}, Lock()
    with open(answers, "a", encoding="utf-8") as log, ThreadPoolExecutor(max(1, args.workers)) as pool:

        def note(d):
            with lock:
                if "error" in d:
                    failed[d["id"]] = d["error"]
                else:
                    seen[d["md5"]] = d
                    log.write(json.dumps(d) + "\n")
                    log.flush()
                print(f"{d['id']}: " + (d.get("error") or f"{d['group']}  {notes(d)}"), flush=True)

        log.write("\n")  # ends half a line of a run that was cut off
        if todo:  # the first one alone: when Claude cannot be asked at all, this is said once
            note(careful(todo[0]))
            if "Error" in failed.get(todo[0]["id"], ""):
                raise SystemExit("Stopped, nothing was moved. Try again later.")
            for _ in pool.map(lambda j: note(careful(j)), todo[1:]):  # noted in its thread: an answer is saved as soon as it is there
                pass
    os.makedirs(os.path.join(dst, "rejected"), exist_ok=True)
    good = 0
    for j in jobs:
        d, name = seen.get(j["md5"]), j["id"]
        if not os.path.isfile(j["portrait"]):  # the looks take up to an hour
            lines.append(f"{name}: this portrait was deleted or moved away while Claude looked at it")
        elif f"{md5(j['portrait'])} {name}" != j["md5"]:
            lines.append(f"{name}: this portrait was changed while Claude looked at it, run second_look.py again")
        elif d is None:
            lines.append(f"{name}: look at it yourself, {failed[name]}")
        elif d["group"] == "good":
            good += 1
        elif d["group"] == "look":
            lines.append(f"{name}: look at it yourself, {notes(d)}")
        elif "moved" in d and (
            last[name].get("portrait", j["md5"][:32]) != j["md5"][:32]  # the last painting of this photo was another one
            or min(os.path.getmtime(j["portrait"]), last[name]["at"]) < max(x.get("moved", 0) for x in seen.values() if x["id"] == name)
        ):
            lines.append(f"{name}: rejected before, but somebody put it back, {notes(d)}")  # the photo was not painted since the last rejection
        else:
            k = 1
            while os.path.exists(os.path.join(dst, "rejected", f"{name}_{k}.jpg")):
                k += 1
            os.replace(j["portrait"], os.path.join(dst, "rejected", f"{name}_{k}.jpg"))
            d["moved"] = time.time()
            with open(answers, "a", encoding="utf-8") as f:
                f.write(json.dumps(d) + "\n")
    bad = {d["id"]: d for d in sorted(seen.values(), key=lambda d: d["at"]) if "moved" in d}  # the newest one of each photo
    listed = lambda n: any(line.startswith(f"{n}: ") for line in lines)
    there = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(glob.escape(dst), "final", "*.jpg"))}
    lines += [
        f"{n}: not looked at, this portrait came while Claude looked at the others, run second_look.py again"
        for n in sorted(there - {j["id"] for j in jobs})
        if not listed(n)
    ]
    bad = {n: d for n, d in bad.items() if n not in there and not listed(n)}
    lines += [f"{n}: rejected, {notes(d)}" for n, d in sorted(bad.items())]
    with open(os.path.join(dst, "second_look.txt"), "w", encoding="utf-8", errors="replace") as f:
        f.writelines(line + "\n" for line in lines)
    used = [sum(x["tokens"][i] for j in todo for x in (seen.get(j["md5"]) or {"looks": []})["looks"]) for i in (0, 1)]
    print(f"{good} good, {len(lines)} in second_look.txt")
    print(f"{used[0]} tokens in, {used[1]} out, about ${(used[0] * PRICE[0] + used[1] * PRICE[1]) / 1e6:.2f}")


if __name__ == "__main__":
    main()
