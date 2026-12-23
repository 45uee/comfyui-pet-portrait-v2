"""Every model of the workflow behind a plain call. They get what ComfyUI's own loader nodes return, so ComfyUI keeps managing the memory."""

import re

import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
import node_helpers
import nodes
from comfy_extras import nodes_custom_sampler, nodes_flux
from comfy_extras.nodes_sam3 import _extract_text_prompts

ANIMALS = ["dog", "cat", "rabbit", "guinea pig", "hamster", "horse", "bird", "chinchilla", "ferret", "hedgehog", "animal"]
SCENE = ANIMALS + [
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
    "cone",
    "tag",
    "blanket",
    "toy",
    "ball",
    "person",
    "hand",
    "poster",
    "picture",
    "drawing",
    "screen",
    "photograph",
    "stuffed animal",
    "tail",
    "hair tie",
    "hair bow",
    "hair clip",
    "ribbon",
    "strap",
    "snout",
    "paw",
    "ear",
]
MORE = [
    "tongue",
    "open mouth",
    "eye",
    "nose",
    "text",
    "closed eyes",
    "animal ear",
    "food bowl",
    "plant",
    "stick",
    "bone",
    "food",
    "rat",
    "mouse",
    "gerbil",
]


def out(x):
    return x.result if hasattr(x, "result") else (x.args if hasattr(x, "args") else x)


def tensor(a):
    """h x w x 3, 0..255 -> ComfyUI image"""
    return torch.from_numpy(np.asarray(a, dtype=np.float32) / 255)[None]


def new_enough():
    try:
        from comfyui_version import __version__ as v
    except ImportError:
        return
    if tuple(int(x) for x in re.findall(r"\d+", v)[:2]) < (0, 49):
        raise RuntimeError(f"Pet Portrait needs ComfyUI 0.49.0 or later: SAM 3 finds too little in older versions. This one is {v}.")


class Sam:
    """SAM 3.1: which of these nouns are in the picture, and where."""

    def __init__(self, model, clip, nouns=None):
        new_enough()
        self.model = model
        nouns = nouns or SCENE + MORE
        cond = {n: nodes.CLIPTextEncode().encode(clip, n)[0] for n in nouns}
        self._load()
        self.text = {}
        for n in nouns:
            e, m, _ = _extract_text_prompts(cond[n], self.dev, self.dtype)[0]
            self.text[n] = (self.det.backbone["language_backbone"]["resizer"](e), m.bool())

    def _load(self):
        mm.load_model_gpu(self.model)
        self.dev, self.dtype = mm.get_torch_device(), self.model.model.get_dtype()
        self.det = self.model.model.diffusion_model.detector

    def __call__(self, rgb, nouns, thr=0.3, batch=8, top=12, feats=False):
        """-> {"noun", "score", "pres" (is the noun there at all), "masks" (288 x 288 logits)}, best first per noun"""
        self._load()
        x = comfy.utils.common_upscale(tensor(rgb).movedim(-1, 1), 1008, 1008, "bilinear", crop="disabled").to(self.dev, self.dtype)
        fe, pos, _, _ = self.det._get_backbone_features(x)
        r = {"noun": [], "score": [], "pres": []}
        masks = []
        if feats:
            f = fe[-1][0].float()
            r["f"] = (f / f.norm(dim=0, keepdim=True).clamp(min=1e-6)).cpu().numpy()
        for i in range(0, len(nouns), batch):  # one image, eight nouns at a time
            ns = nouns[i : i + batch]
            b, n_tok = len(ns), max(self.text[n][0].shape[1] for n in ns)
            pad = torch.nn.functional.pad
            e = torch.cat([pad(self.text[n][0].to(self.dev), (0, 0, 0, n_tok - self.text[n][0].shape[1])) for n in ns])
            m = torch.cat([pad(self.text[n][1].to(self.dev), (0, n_tok - self.text[n][1].shape[1])) for n in ns])
            _, score, mask, d = self.det._detect([t.expand(b, -1, -1, -1) for t in fe], [t.expand(b, -1, -1, -1) for t in pos], e, m)
            pres = d.get("presence")
            pres = pres.float().sigmoid().reshape(b, -1)[:, 0].tolist() if pres is not None else [1.0] * b
            score = score.float().sigmoid().reshape(b, -1)
            for j, n in enumerate(ns):
                k = torch.nonzero(score[j] > thr).flatten()
                k = k[score[j][k].argsort(descending=True)][:top]
                if len(k):
                    r["noun"] += [n] * len(k)
                    r["score"] += score[j][k].tolist()
                    r["pres"] += [pres[j]] * len(k)
                    masks.append(mask[j][k].float())
        r["masks"] = torch.cat(masks).cpu().numpy() if masks else np.zeros((0, 288, 288), np.float32)
        return r


class Matte:
    """BiRefNet: how much of every pixel belongs to the animal."""

    def __init__(self, bg_model):
        self.model = bg_model

    def __call__(self, rgb):
        a = self.model.encode_image(tensor(rgb), image_size=None)
        return a.reshape(a.shape[-2:]).float().cpu().numpy()


class Reader:
    """A picture-reading language model (Gemma 4 12B): short answers about the pet."""

    def __init__(self, clip, tokens=280):
        self.clip, self.tokens = clip, tokens

    def __call__(self, prompt, images, length=90):
        t = self.clip.tokenize(
            prompt,
            images=[tensor(i) for i in images],
            skip_template=False,
            min_length=1,
            thinking=False,
            system_prompt="",
            max_soft_tokens=self.tokens,
        )
        return self.clip.decode(self.clip.generate(t, do_sample=False, max_length=length, mtp=False))


class Painter:
    """FLUX.2 klein with reference pictures; with init and mask it only fills the mask."""

    def __init__(self, model, clip, vae, steps=4):
        self.model, self.clip, self.vae, self.steps = model, clip, vae, steps
        self.sampler = out(nodes_custom_sampler.KSamplerSelect.execute("euler"))[0]

    def __call__(self, prompt, refs, w=896, h=1120, seed=1, init=None, mask=None):
        pos = nodes.CLIPTextEncode().encode(self.clip, prompt)[0]
        neg = nodes.ConditioningZeroOut().zero_out(pos)[0]
        for r in refs:
            pos = node_helpers.conditioning_set_values(pos, {"reference_latents": [self.vae.encode(tensor(r))]}, append=True)
        guider = out(nodes_custom_sampler.CFGGuider.execute(self.model, pos, neg, 1.0))[0]
        if init is None:
            latent = {"samples": torch.zeros([1, 128, h // 16, w // 16], device=mm.intermediate_device())}
        else:
            latent = {"samples": self.vae.encode(tensor(init)), "noise_mask": torch.from_numpy(np.asarray(mask, np.float32))[None]}
        noise = out(nodes_custom_sampler.RandomNoise.execute(seed))[0]
        sigmas = out(nodes_flux.Flux2Scheduler.execute(self.steps, w, h))[0]
        latent = out(nodes_custom_sampler.SamplerCustomAdvanced.execute(noise, guider, self.sampler, sigmas, latent))[0]
        x = self.vae.decode(latent["samples"])
        x = x.reshape(-1, *x.shape[-3:])[0]
        return (x.float().cpu().numpy() * 255).clip(0, 255)
