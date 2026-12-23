"""ComfyUI before 0.49 ran SAM 3 with four small mistakes, and before 0.48 BiRefNet with the wrong picture range. RunComfy still has such versions, so the corrections
are applied here when they are missing. Every correction looks at what ComfyUI does, not at its version number; in a new ComfyUI nothing is changed."""

import inspect
import math
import re

import torch

OLDEST = (0, 46)  # the oldest version whose other functions were compared with those of 0.49


def check():
    try:
        from comfyui_version import __version__ as v
    except ImportError:
        return
    if tuple(int(x) for x in re.findall(r"\d+", v)[:2]) < OLDEST:
        raise RuntimeError(f"Pet Portrait needs ComfyUI {OLDEST[0]}.{OLDEST[1]} or later. This one is {v}.")


def sine_embedding(pos, num_feats=256):
    """(..., 4) -> (..., 4 * num_feats), in the order y, x, w, h"""
    half = num_feats // 2
    freqs = 10000.0 ** (2 * (torch.arange(half, dtype=torch.float32, device=pos.device) // 2) / half)
    out = []
    for c in (1, 0, 2, 3):
        raw = (pos[..., c].float() * 2 * math.pi).unsqueeze(-1) / freqs
        out.append(torch.stack([raw[..., 0::2].sin(), raw[..., 1::2].cos()], dim=-1).flatten(-2))
    return torch.cat(out, dim=-1).to(pos.dtype)


def positions(self, x):
    """PositionEmbeddingSine.forward, counted from 1"""
    B, _, H, W = x.shape
    key = ("from 1", H, W, x.device)
    if key not in self._cache:
        gy = torch.arange(1, H + 1, dtype=torch.float32, device=x.device)
        gx = torch.arange(1, W + 1, dtype=torch.float32, device=x.device)
        if self.normalize:
            gy, gx = gy / (H + 1e-6), gx / (W + 1e-6)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        self._cache[key] = torch.cat((self._sincos(yy), self._sincos(xx)), dim=-1).permute(2, 0, 1).unsqueeze(0)
    return self._cache[key].expand(B, -1, -1, -1)


def sam_words(clip):
    """The text encoder of SAM 3 uses GELU, not the quick one of CLIP."""
    from comfy.text_encoders import sam3_clip

    if sam3_clip.SAM3_CLIP_CONFIG.get("hidden_act") != "quick_gelu":
        return
    for m in clip.cond_stage_model.modules():
        if type(m).__name__ == "CLIPMLP":
            m.activation = torch.nn.functional.gelu


def sam_picture(det):
    """Corrects this SAM's detector. -> what a picture of 0..1 has to go through first"""
    from comfy.ldm.sam3 import detector, sam

    if "(1, 0, 2, 3)" not in inspect.getsource(detector.gen_sineembed_for_position) and detector.gen_sineembed_for_position is not sine_embedding:
        detector.gen_sineembed_for_position = sine_embedding
    if "H + 1" not in inspect.getsource(sam.PositionEmbeddingSine.forward):
        for m in det.modules():
            if isinstance(m, sam.PositionEmbeddingSine):
                m.forward = positions.__get__(m)
    trunk = inspect.getsource(sam.ViTDet.forward)
    return (lambda x: x) if "x * 2 - 1" in trunk else (lambda x: x * 2 - 1)


def cut_out(model, picture):
    """BiRefNet's mask. Older versions have the range of the picture in the model, and it was wrong."""
    if hasattr(model, "image_mean"):
        model.image_mean, model.image_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    return model.encode_image(picture)
