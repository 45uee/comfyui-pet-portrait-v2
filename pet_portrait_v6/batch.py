"""Paints many photos in one process, without ComfyUI's server. The same code as the nodes.

    python batch.py --comfy /path/to/ComfyUI --out OUT photo.jpg folder @list.txt ...

"python" is the Python that runs your ComfyUI.

OUT/final/<name>.jpg   the portraits (1344 x 1680); photos that already have one are skipped
OUT/check.txt          portraits that somebody should look at, and files that were not painted, with the reason
OUT/log.jsonl          everything that was seen, said and measured, one line per photo
OUT/ref, OUT/paint     only with --keep: the pictures the painter sees, and every try

With --part the lists are called check0.txt and log0.jsonl on the first machine, check1.txt and log1.jsonl on the second.
"""

import argparse
import glob
import hashlib
import importlib.util
import itertools
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "sam": "sam3.1_multiplex_fp16.safetensors",
    "birefnet": "birefnet.safetensors",
    "reader": "gemma4_12b_int8_convrot.safetensors",
    "flux": "flux-2-klein-4b-fp8.safetensors",
    "text": "qwen_3_4b.safetensors",
    "vae": "flux2-vae.safetensors",
}
PICTURES = (".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff")


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("photos", nargs="+", help="photos, folders (without their subfolders) or @text files with one path per line")
    p.add_argument("--comfy", required=True, help="the ComfyUI folder")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1, help="keep it at 1 (304 to paint rejected ones again): every seed paints in its own hand")
    p.add_argument("--tries", type=int, default=4, help="the most paintings per pet; two are made in any case, unless you set 1")
    p.add_argument("--background", default="auto", help="auto or the name of a pastel")
    p.add_argument("--style", default="oil_gouache", choices=("oil_gouache", "watercolor", "impasto"))
    p.add_argument("--pose", default="front", choices=("front", "as on the photo"))
    p.add_argument("--keep", action="store_true", help="save the pictures the painter sees and every try, too")
    p.add_argument("--no-brushwork", action="store_true", help="leave out the last step, the same brushstrokes over every portrait")
    p.add_argument("--part", default="0/1", help="for several machines: i/n paints every n-th photo, i counts from 0 (0/2 and 1/2 for two machines)")
    for k, v in FILES.items():
        p.add_argument(f"--{k}", default=v, help=argparse.SUPPRESS)
    a = p.parse_args()
    try:
        a.i, a.n = (int(v) for v in a.part.split("/"))
    except ValueError:
        p.error("--part looks like 0/2")
    if not 0 <= a.i < a.n:
        p.error(f"--part {a.part}: the first number goes from 0 to {a.n - 1}")
    return a


def photo_list(args):
    """-> the photos, the files in the folders that cannot be read"""
    paths, left = [], []
    for a in args:
        if a.startswith("@"):
            with open(a[1:], encoding="utf-8-sig") as f:
                paths += [line.strip() for line in f if line.strip()]
        elif os.path.isdir(a):
            there = sorted(p for p in glob.glob(os.path.join(glob.escape(a), "*")) if os.path.isfile(p))
            paths += [p for p in there if p.lower().endswith(PICTURES)]
            left += [p for p in there if not p.lower().endswith(PICTURES) and os.path.basename(p).lower() not in ("thumbs.db", "desktop.ini")]
        else:
            paths.append(a)
    paths = list(dict.fromkeys(os.path.abspath(p) for p in paths))
    lost = [p for p in paths if not os.path.isfile(p)]
    if lost:
        raise SystemExit(f"{len(lost)} photo(s) or folder(s) not found: " + ", ".join(lost[:20]))
    return paths, left


def records(dst):
    """The newest record of every photo, from all logs of the folder."""
    last = {}
    for p in glob.glob(os.path.join(glob.escape(dst), "log*.jsonl")):
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:  # half a line: a run was cut off here, or another machine is writing it
                    continue
                if d["id"] not in last or d["at"] >= last[d["id"]]["at"]:
                    last[d["id"]] = d
    return last


def names(paths, there, last):
    """-> [(name, path, md5)]. A photo that is in the log keeps its name. Another photo with the same file name gets a longer one."""
    used = {**{n.lower(): None for n in there}, **{n.lower(): d.get("md5") for n, d in last.items()}}
    out, new = [], set()
    for p in paths:
        with open(p, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        stem, file, folder = os.path.splitext(os.path.basename(p))[0], os.path.basename(p).replace(".", "_"), os.path.basename(os.path.dirname(p))
        for n in itertools.chain((stem, file, f"{folder}_{file}"), (f"{folder}_{file}_{k}" for k in itertools.count(2))):
            if n.lower() not in new and used.get(n.lower(), md5) == md5:
                break
        new.add(n.lower())
        out.append((n, p, md5))
    return out


def write_check(path, last, left):
    lines = [f"{n}: {'; '.join(d['look at'])}" for n, d in sorted(last.items()) if not d["ok"]] + [
        f"{os.path.basename(p)}: not painted, this kind of file cannot be read" for p in left
    ]
    with open(path + ".part", "w", encoding="utf-8", errors="replace") as f:
        f.writelines(line + "\n" for line in lines)
    os.replace(path + ".part", path)


def load_engine(args):
    """ComfyUI's own loaders + this package -> (package, Engine)"""
    import nodes
    from comfy_extras.nodes_bg_removal import LoadBackgroundRemovalModel

    more = os.path.join(args.comfy, "extra_model_paths.yaml")
    if os.path.isfile(more):
        from utils.extra_config import load_extra_path_config

        load_extra_path_config(more)
    spec = importlib.util.spec_from_file_location("pet_portrait_v6", os.path.join(HERE, "__init__.py"), submodule_search_locations=[HERE])
    pack = importlib.util.module_from_spec(spec)
    sys.modules["pet_portrait_v6"] = pack
    spec.loader.exec_module(pack)
    from pet_portrait_v6.models import Matte, Painter, Reader, Sam, out

    if args.background != "auto" and args.background not in pack.pastel.PAL:
        raise SystemExit(f"There is no background called {args.background!r}. Take auto or one of: " + ", ".join(pack.pastel.PAL))
    sam, sam_clip = nodes.CheckpointLoaderSimple().load_checkpoint(args.sam)[:2]
    reader = nodes.CLIPLoader().load_clip(args.reader, type="stable_diffusion")[0]
    text = nodes.CLIPLoader().load_clip(args.text, type="flux2")[0]
    vae = nodes.VAELoader().load_vae(args.vae)[0]
    flux = nodes.UNETLoader().load_unet(args.flux, "default")[0]
    matte = out(LoadBackgroundRemovalModel.execute(args.birefnet))[0]
    return pack, pack.Engine(
        sam=Sam(sam, sam_clip), matte=Matte(matte), reader=Reader(reader), painter=Painter(flux, text, vae), detector=pack.detector()
    )


def open_photo(path):
    """Upright, RGB; see-through places become grey."""
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (128, 128, 128, 255)), im)
    return im.convert("RGB")


def main():
    args = arguments()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    dst, args.comfy, part = os.path.abspath(args.out), os.path.abspath(args.comfy), str(args.i) if args.n > 1 else ""
    paths, left = photo_list(args.photos)
    if left:
        print(f"{len(left)} file(s) cannot be read and are not painted:", ", ".join(os.path.basename(p) for p in left[:20]))
    there = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(glob.escape(dst), "final", "*.jpg"))}
    last = records(dst)  # after the portraits, because the record comes first
    photos = names(paths, there, last)[args.i :: args.n]
    todo = [x for x in photos if x[0] not in there]
    print(f"{len(todo)} photo(s) to paint" + (f", {len(photos) - len(todo)} already done" if len(photos) > len(todo) else ""), flush=True)
    for d in ("final",) + (("ref", "paint") if args.keep else ()):
        os.makedirs(os.path.join(dst, d), exist_ok=True)
    check, logfile = os.path.join(dst, f"check{part}.txt"), os.path.join(dst, f"log{part}.jsonl")
    write_check(check, last, left)
    if not todo:
        return
    sys.argv = sys.argv[:1]  # ComfyUI reads the command line, too
    sys.path.insert(0, args.comfy)
    os.chdir(args.comfy)

    import numpy as np
    import torch
    from PIL import Image

    def save(a, *name):
        Image.fromarray(np.clip(a, 0, 255).round().astype(np.uint8)).save(os.path.join(dst, *name), "JPEG", quality=95)

    with torch.inference_mode(), open(logfile, "a+b") as log:
        if log.tell():
            log.seek(-1, os.SEEK_END)
            if log.read() != b"\n":  # the last run was cut off in the middle of a line
                log.write(b"\n")
        pack, engine = load_engine(args)
        for name, path, md5 in todo:
            if os.path.exists(os.path.join(dst, "final", name + ".jpg")):
                print(name, "skipped: somebody put a portrait into final/ since the start", flush=True)
                continue
            r, final = {"id": name, "photo": path, "md5": md5, "at": time.time(), "portrait": None}, None
            try:
                sc = engine(open_photo(path), args.seed, args.background, args.tries, not args.no_brushwork, args.style, args.pose)
                r.update(pack.report(sc) if sc else {"n": 0, "ok": False, "look at": ["no pet found"]})
                if sc and args.keep:
                    for k, (d, head, best, tries) in enumerate(zip(sc["words"], sc["heads"], sc["best"], sc["tries"]), 1):
                        save(d["photo"], "ref", f"{name}_{k}.jpg")
                        save(d["close"], "ref", f"{name}_{k}_close.jpg")
                        save(head, "ref", f"{name}_{k}_head.jpg")
                        save(best["img"], "paint", f"{name}_{k}.jpg")
                        for t, x in enumerate(tries, 1):
                            save(x["img"], "paint", f"{name}_{k}_t{t}.jpg")
                if sc:
                    save(sc["final"], "final", name + ".part")
                    final = os.path.join(dst, "final", name)
                    with open(final + ".part", "rb") as f:
                        r["portrait"] = hashlib.md5(f.read()).hexdigest()
            except Exception as e:
                r.update({"n": 0, "ok": False, "look at": [f"error: {type(e).__name__}: {str(e)[:200]}"], "error": traceback.format_exc()[-1500:]})
            log.write(json.dumps(r, default=float).encode() + b"\n")
            log.flush()
            if final and os.path.exists(final + ".jpg"):  # the owner was faster
                os.remove(final + ".part")
            elif final:  # after its record: every portrait in final/ has one
                os.replace(final + ".part", final + ".jpg")
            last[name] = r
            write_check(check, last, left)
            print(
                name,
                f"{r['n']} pet(s)",
                f"{r.get('sec', 0)} s",
                "ok" if r["ok"] else "LOOK AT IT: " + "; ".join(r["look at"]),
                r.get("t", ""),
                flush=True,
            )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
