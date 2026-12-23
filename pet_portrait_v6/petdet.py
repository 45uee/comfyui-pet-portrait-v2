"""Pet detector: whole animals, heads (with eyes, nose, chin), toys. torchvision Keypoint R-CNN (BSD-3).

    det = PetDetector("petdet.pt", device="cuda")
    pets = det.pets(pil_image)    # one entry per animal, left to right:
                                  # {"box", "score", "head": {"box", "score", "kps": {"eye_a": (x, y, s), ...}} or None}
    det.qwen_animals(pets, w, h)  # '[{"bbox_2d": [x1,y1,x2,y2], "label": "animal 1"}, ...]' in 0-1000, like Qwen3-VL
    det.qwen_heads(pets, w, h)    # '[{"bbox_2d": [...], "label": "animal 1 head"}, ...]'
    det.qwen_points(pets, w, h)   # '[{"point_2d": [x,y], "label": "animal 1 left eye"}, ...]'
    r = det(pil_image)            # raw detections {"animals", "heads", "toys"} by score, before grouping

pets() groups the raw detections around heads: every confident head is one animal and takes the strongest animal
box that holds no other head (or a bigger one around the same head that scores within GROW of it); a box with no head counts only when it is confident, not tiny and not part of an
animal already found; heads on plush toys are dropped. Thresholds were set on Oxford-IIIT Pet, COCO and painted
portraits (see README); GROW was added in v2 after a photo failure (a cat lying stretched out got its front half).
"""
import json
import torch
from torch import nn
from torchvision.models.detection import KeypointRCNN, fasterrcnn_resnet50_fpn_v2, keypointrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.keypoint_rcnn import KeypointRCNNPredictor
import torchvision.transforms.functional as TF

CLASSES = {1: "animal", 2: "head", 3: "toy"}
KP_NAMES = ["eye_a", "eye_b", "nose", "chin"]   # eye_a = eye on the image's left
FLIP_KP = [1, 0, 2, 3]
# grouping thresholds (pets()): animal box, strong head, weak head, box a weak head needs, head-less animal, toy,
# containment, smallest head-less animal (share of the image)
T_ANIMAL, T_HEAD, T_HEAD_WEAK, T_WEAK_BOX, T_HEADLESS, T_TOY, CONTAIN, MIN_HEADLESS_FRAC = 0.5, 0.9, 0.5, 0.7, 0.9, 0.5, 0.6, 0.01
GROW = 0.02  # score margin within which a bigger box around the same single head replaces the chosen one (None: off)


def build_model(pretrained=True, min_size=(800,), max_size=1333):
    # weights_backbone=None: without it torchvision fetches ImageNet weights even when the checkpoint replaces them
    fr = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT" if pretrained else None, weights_backbone=None)
    kp = keypointrcnn_resnet50_fpn(weights="DEFAULT" if pretrained else None, weights_backbone=None)
    m = KeypointRCNN(
        fr.backbone, num_classes=None, min_size=min_size, max_size=max_size,
        rpn_anchor_generator=fr.rpn.anchor_generator, rpn_head=fr.rpn.head,
        box_head=fr.roi_heads.box_head, box_predictor=FastRCNNPredictor(1024, len(CLASSES) + 1),
        keypoint_head=kp.roi_heads.keypoint_head, keypoint_predictor=KeypointRCNNPredictor(512, len(KP_NAMES)),
        box_score_thresh=0.05, box_nms_thresh=0.5, box_detections_per_img=60)
    return m


def freeze_bn(model):
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eval()


def _inter(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
def _area(a): return max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
def _iou(a, b): i = _inter(a, b); return i / (_area(a) + _area(b) - i)
def _ctr(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
def _cin(p, b): return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def _heads(r, toys, lo, hi, taken=()):
    out = list(taken)
    for d in sorted((d for d in r["heads"] if lo <= d["score"] < hi), key=lambda d: -d["score"]):
        b = d["box"]
        if any(_inter(b, t) / _area(b) >= 0.7 for t in toys): continue  # a face on a plush toy
        if all(_iou(b, h["box"]) < 0.3 and _inter(b, h["box"]) / _area(b) < 0.7 for h in out): out.append(d)
    return out[len(taken):]


def group(r, img_area):
    """Raw detections -> animals [(score, box, head or None)] (see module doc)."""
    toys = [d["box"] for d in r["toys"] if d["score"] >= T_TOY]
    heads = _heads(r, toys, T_HEAD, 9.0)
    weak = _heads(r, toys, T_HEAD_WEAK, T_HEAD, heads)
    anim = sorted((d for d in r["animals"] if d["score"] >= T_ANIMAL), key=lambda d: -d["score"])
    claimed, kept = set(), []
    for d in anim:  # boxes holding exactly one strong head claim it
        inside = [i for i, h in enumerate(heads) if _cin(_ctr(h["box"]), d["box"])]
        if len(inside) == 1 and inside[0] not in claimed:
            claimed.add(inside[0]); kept.append((d["score"], d["box"], heads[inside[0]]))
    if GROW is not None:  # a box nearly as confident around the same single head, holding the chosen one: take the bigger
        for n, (s0, b0, h0) in enumerate(kept):
            alt = []
            for d in anim:
                ins = [h for h in heads if _cin(_ctr(h["box"]), d["box"])]
                if (d["score"] >= s0 - GROW and _area(d["box"]) > _area(b0) and _inter(b0, d["box"]) / _area(b0) >= 0.9
                        and len(ins) == 1 and ins[0] is h0 and all(d["box"] is not k for _, k, _ in kept)):
                    alt.append(d)
            if alt:
                d = max(alt, key=lambda d: _area(d["box"])); kept[n] = (d["score"], d["box"], h0)
    for i, h in enumerate(heads):  # strong heads left over take the strongest unused box holding them, or stand alone
        if i in claimed: continue
        cand = [d for d in anim if _cin(_ctr(h["box"]), d["box"]) and all(d["box"] is not k for _, k, _ in kept)]
        kept.append((cand[0]["score"], cand[0]["box"], h) if cand else (h["score"], h["box"], h))
        claimed.add(i)

    def free(b):  # not part of an animal already found
        return all(_inter(b, k) / _area(b) < CONTAIN and _inter(b, k) / _area(k) < CONTAIN for _, k, _ in kept)
    used = set()
    for j, h in enumerate(weak):  # a weak head counts when a confident box of its own holds it
        cand = [d for d in anim if d["score"] >= T_WEAK_BOX and _cin(_ctr(h["box"]), d["box"])
                and not any(_cin(_ctr(x["box"]), d["box"]) for x in heads) and free(d["box"])]
        if cand:
            kept.append((cand[0]["score"], cand[0]["box"], h)); used.add(j)
    for d in anim:  # confident head-less animals (seen from behind) that are not part of one already found
        b = d["box"]
        if d["score"] < T_HEADLESS or any(_cin(_ctr(h["box"]), b) for h in heads): continue
        if _area(b) < MIN_HEADLESS_FRAC * img_area or any(_inter(b, t) / _area(b) >= 0.7 for t in toys): continue
        if free(b): kept.append((d["score"], b, None))
    for n, (s, b, h) in enumerate(kept):  # an animal without a head takes the best weak head inside it
        if h is None:
            c = [j for j, w in enumerate(weak) if j not in used and _cin(_ctr(w["box"]), b)]
            if c: used.add(c[0]); kept[n] = (s, b, weak[c[0]])
    return kept


class PetDetector:
    def __init__(self, weights, device="cuda", score=0.5, min_size=800):
        self.model = build_model(pretrained=False, min_size=(min_size,))
        if isinstance(weights, (list, tuple)):  # one file in several parts
            sd = {k: v for w in weights for k, v in torch.load(w, map_location="cpu").items()}
        else:
            sd = torch.load(weights, map_location="cpu")
        self.model.load_state_dict(sd.get("model", sd))
        self.model.eval().to(device)
        self.device, self.score = device, score

    @torch.no_grad()
    def __call__(self, img, score=None):
        score = self.score if score is None else score
        x = TF.to_tensor(img.convert("RGB")).to(self.device)
        o = self.model([x])[0]
        out = {"animals": [], "heads": [], "toys": []}
        for b, l, s, k, ks in zip(o["boxes"].tolist(), o["labels"].tolist(), o["scores"].tolist(),
                                  o["keypoints"].tolist(), o["keypoints_scores"].tolist()):
            if s < score:
                continue
            d = {"box": b, "score": s}
            if l == 2:
                d["kps"] = {n: (p[0], p[1], q) for n, p, q in zip(KP_NAMES, k, ks)}
            out[{1: "animals", 2: "heads", 3: "toys"}[l]].append(d)
        return out

    def pets(self, img):
        """One entry per animal, left to right: {"box", "score", "head"} (head: {"box", "score", "kps"} or None)."""
        r = self(img, score=min(T_ANIMAL, T_HEAD_WEAK, T_TOY))
        kept = group(r, img.size[0] * img.size[1])
        return [{"box": b, "score": s, "head": h} for s, b, h in sorted(kept, key=lambda x: _ctr(x[1])[0])]

    @staticmethod
    def _q(b, w, h):
        return [max(0, min(1000, round(b[0] * 1000 / w))), max(0, min(1000, round(b[1] * 1000 / h))),
                max(0, min(1000, round(b[2] * 1000 / w))), max(0, min(1000, round(b[3] * 1000 / h)))]

    @classmethod
    def qwen_animals(cls, pets, w, h):
        return json.dumps([{"bbox_2d": cls._q(p["box"], w, h), "label": f"animal {i}"} for i, p in enumerate(pets, 1)])

    @classmethod
    def qwen_heads(cls, pets, w, h):
        return json.dumps([{"bbox_2d": cls._q(p["head"]["box"], w, h), "label": f"animal {i} head"}
                           for i, p in enumerate(pets, 1) if p["head"]])

    @staticmethod
    def qwen_points(pets, w, h, names=("eye_a", "eye_b", "nose")):
        lab = {"eye_a": "left eye", "eye_b": "right eye", "nose": "nose", "chin": "chin"}
        pts = []
        for i, p in enumerate(pets, 1):
            if not p["head"]: continue
            for n in names:
                x, y, _ = p["head"]["kps"][n]
                pts.append({"point_2d": [max(0, min(1000, round(x * 1000 / w))), max(0, min(1000, round(y * 1000 / h)))],
                            "label": f"animal {i} {lab[n]}"})
        return json.dumps(pts)
