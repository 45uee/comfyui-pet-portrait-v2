"""ComfyUI nodes: Pet Portrait v6. Photo -> painted bust portrait of every pet in it, on a flat pastel, checked against the photo.

PetPortraitScene   finds the pets, cuts them out, levels them, plans the picture     -> scene, the plan and the heads, number of pets
PetPortraitWords   describes every pet for the painter (or takes your own words)     -> scene, the words, the pictures the painter sees
PetPortraitPaint   paints every pet, checks it, paints again when something is wrong -> scene, the chosen paintings, all tries
PetPortraitFinish  puts them on the exact pastel (groups: together), same brushwork  -> final picture, ok (False: have a look), report (JSON)
"""

import json
import os

import numpy as np
import torch

from . import composer, pastel, styles, words
from .engine import POSES, Engine, report
from .models import Matte, Painter, Reader, Sam

_SAM, _DET = {}, {}


def _sam(model, clip):
    """SAM with its words already read. Only the last one is kept."""
    if _SAM.get("model") is not model or _SAM.get("clip") is not clip:
        _SAM.clear()
        _SAM.update(model=model, clip=clip, sam=Sam(model, clip))
    return _SAM["sam"]


def _need(scene, key, node):
    if key not in scene:
        raise ValueError(f"This scene has not been through '{NODE_DISPLAY_NAME_MAPPINGS[node]}' yet: connect the four nodes in the order 1, 2, 3, 4.")


def _add(a, b):
    """Seconds per step of two nodes, added up."""
    return {k: a.get(k, 0) + b.get(k, 0) for k in {**a, **b}}


def detector():
    """The keypoint detector, petdet_1.pt and petdet_2.pt in this folder. Without it tilted heads are not levelled and a pet that is close to another one can be missed."""
    if "det" not in _DET:
        here = os.path.dirname(os.path.abspath(__file__))
        parts = [os.path.join(here, f"petdet_{i}.pt") for i in (1, 2)]
        if all(os.path.isfile(p) for p in parts):
            from .petdet import PetDetector

            _DET["det"] = PetDetector(parts, device="cuda" if torch.cuda.is_available() else "cpu")
        else:
            _DET["det"] = None
            print(f"[pet portrait] petdet_1.pt and petdet_2.pt are not in {here}: tilted heads are not levelled, and pets that are close together can be missed.")
    return _DET["det"]


def _batch(pics):
    """Pictures of one size -> IMAGE; smaller ones are centred on white."""
    h, w = max(p.shape[0] for p in pics), max(p.shape[1] for p in pics)
    t = torch.ones(len(pics), h, w, 3)
    for i, p in enumerate(pics):
        y, x = (h - p.shape[0]) // 2, (w - p.shape[1]) // 2
        t[i, y : y + p.shape[0], x : x + p.shape[1]] = torch.from_numpy(np.clip(p, 0, 255).astype(np.float32) / 255)
    return t


class PetPortraitScene:
    CATEGORY, FUNCTION = "pet portrait", "run"
    RETURN_TYPES, RETURN_NAMES = ("PET_SCENE", "IMAGE", "INT"), ("scene", "plan", "pets")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "sam_model": ("MODEL", {"tooltip": "SAM 3.1 (Load Checkpoint)"}),
                "sam_clip": ("CLIP",),
                "bg_model": ("BACKGROUND_REMOVAL", {"tooltip": "BiRefNet"}),
                "background": (["auto"] + list(pastel.PAL), {"default": "auto", "tooltip": "auto: the pastel that suits the fur"}),
            },
            "optional": {"mask": ("MASK", {"tooltip": "The mask of Load Image: see-through places of a PNG become grey"})},
        }

    def run(self, image, sam_model, sam_clip, bg_model, background, mask=None):
        from PIL import Image

        if image.shape[0] != 1:
            raise ValueError(f"One photo per run, please: this batch has {image.shape[0]}. For many photos use batch.py.")
        photo = image[0].cpu().float()
        clear = (
            1 - photo[..., 3:]
            if photo.shape[-1] == 4
            else mask[0].cpu().float()[..., None] if mask is not None and mask.shape[-2:] == photo.shape[:2] else None
        )
        if clear is not None:  # see-through places become grey
            photo = photo[..., :3] * (1 - clear) + 0.5 * clear
        e = Engine(sam=_sam(sam_model, sam_clip), matte=Matte(bg_model), detector=detector())
        sc = e.find(Image.fromarray((photo.numpy() * 255).clip(0, 255).round().astype(np.uint8)))
        if sc is None:
            raise ValueError("No pet found in the photo.")
        e.lay_out(sc, background)
        sc.update(sam_=e.sam, matte_=e.matte, time=dict(e.t))
        return sc, _batch([sc["canvas"]] + sc["heads"]), len(sc["pets"])


class PetPortraitWords:
    CATEGORY, FUNCTION = "pet portrait", "run"
    RETURN_TYPES, RETURN_NAMES = ("PET_SCENE", "STRING", "IMAGE"), ("scene", "words", "references")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"scene": ("PET_SCENE",), "reader": ("CLIP", {"tooltip": "Gemma 4 12B (Load CLIP)"})},
            "optional": {
                "own_words": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Short, one line per pet, from left to right on the photo, such as: a black cat with green eyes. An empty line keeps the automatic words",
                    },
                )
            },
        }

    def run(self, scene, reader, own_words=""):
        sc, lines = dict(scene), [x.strip() for x in own_words.rstrip().split("\n")] if own_words.strip() else []
        if len(lines) > len(sc["pets"]):
            raise ValueError(
                f"own_words has {len(lines)} lines, but {len(sc['pets'])} pet(s) were found. Write one line per pet, from left to right on the photo. The plan shows which pets were found."
            )
        e = Engine(sam=sc["sam_"], matte=sc["matte_"], reader=Reader(reader))
        e.describe(sc)
        for d, line in zip(sc["words"], lines):
            if line:
                d["words"], d["facts"] = line, words.overrule(d["facts"], line)
        sc.update(reader_=e.read, time=_add(sc["time"], e.t))
        return (
            sc,
            "\n".join(words.told(d["facts"], d["words"]) for d in sc["words"]),
            _batch([x for d in sc["words"] for x in (d["photo"], d["close"])]),
        )


class PetPortraitPaint:
    CATEGORY, FUNCTION = "pet portrait", "run"
    RETURN_TYPES, RETURN_NAMES = ("PET_SCENE", "IMAGE", "IMAGE"), ("scene", "paintings", "all_tries")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scene": ("PET_SCENE",),
                "model": ("MODEL", {"tooltip": "FLUX.2 klein 4B"}),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "seed": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "max": 2**48,
                        "control_after_generate": True,
                        "tooltip": "Keep it (1, fixed): another seed also paints in another hand, and the portraits no longer look alike",
                    },
                ),
                "tries": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 6,
                        "tooltip": "The most paintings per pet. Two are made in any case (one if you set 1), more only when both have a serious fault",
                    },
                ),
                "steps": ("INT", {"default": 4, "min": 1, "max": 50}),
                "style": (
                    list(styles.STYLES),
                    {"default": styles.DEFAULT, "tooltip": "oil_gouache: the look of this project; watercolor: thin washes on paper; impasto: thick oil paint"},
                ),
                "pose": (list(POSES), {"default": POSES[0], "tooltip": "front: the pet looks at the viewer, whatever it does on the photo"}),
            }
        }

    def run(self, scene, model, clip, vae, seed, tries, steps, style=styles.DEFAULT, pose=POSES[0]):
        _need(scene, "reader_", "PetPortraitWords")
        sc = dict(scene)
        e = Engine(sam=sc["sam_"], matte=sc["matte_"], reader=sc["reader_"], painter=Painter(model, clip, vae, steps))
        res = [e.portrait(sc, i, seed, tries, style, pose) for i in range(len(sc["pets"]))]
        sc.update(best=[r[0] for r in res], tries=[r[1] for r in res], painter_=e.paint, seed=seed, style=style, pose=pose, time=_add(sc["time"], e.t))
        return sc, _batch([b["img"] for b in sc["best"]]), _batch([t["img"] for T in sc["tries"] for t in T])


class PetPortraitFinish:
    CATEGORY, FUNCTION = "pet portrait", "run"
    RETURN_TYPES, RETURN_NAMES = ("IMAGE", "BOOLEAN", "STRING"), ("image", "ok", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"scene": ("PET_SCENE",)},
            "optional": {
                "brushwork": ("BOOLEAN", {"default": True, "tooltip": "The same brushstrokes over every portrait, so that they go together better"})
            },
        }

    def run(self, scene, brushwork=True):
        _need(scene, "painter_", "PetPortraitPaint")
        sc = dict(scene)
        e = Engine(sam=sc["sam_"], matte=sc["matte_"], painter=sc["painter_"], detector=detector())
        img, sc["note"] = e.finish(sc, sc["best"], sc["seed"], brushwork, sc["style"])
        sc["time"] = _add(sc["time"], e.t)
        sc["sec"] = sum(sc["time"].values())
        r = report(sc)
        return _batch([img]), r["ok"], json.dumps(r, ensure_ascii=False, default=float)


NODE_CLASS_MAPPINGS = {
    "PetPortraitScene": PetPortraitScene,
    "PetPortraitWords": PetPortraitWords,
    "PetPortraitPaint": PetPortraitPaint,
    "PetPortraitFinish": PetPortraitFinish,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PetPortraitScene": "Pet Portrait 1 Find the pets",
    "PetPortraitWords": "Pet Portrait 2 Describe them",
    "PetPortraitPaint": "Pet Portrait 3 Paint, check, repaint if wrong",
    "PetPortraitFinish": "Pet Portrait 4 Put together",
}
