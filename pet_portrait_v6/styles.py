"""The three painting styles. A request names one of them in node 12 ("style"). Everything that differs between them stands here.

paint    what FLUX is asked for ("Turn this photo into ...")
match    how strongly the colours of the photo are put on the painting (1 = fully): thin watercolour has to stay lighter than the fur
strokes  the same brushstrokes over every portrait at the end (strokes.py), only for the main style: the others have a surface of their own
paper    grain of watercolour paper over the whole picture (0 = none)
rough    how uneven the painted background may be: thick paint has ridges there, too (17 to 29 on good paintings). The final background is always flat
foot     a sentence that makes the chest reach the bottom edge. Do not name the fault ("no ragged end"): then the painter paints it
light    how much lighter than the fur the painting may be before the check complains (L of Lab)
"""

STYLES = {
    "oil_gouache": {  # the look of this project from the first version on
        "paint": "an expressive hand-painted portrait in oil and gouache: confident brushstrokes that follow the direction of the fur, finer on the face, broader on the body, with soft tonal transitions",
        "mend": "oil and gouache painting",
        "match": 1.0,
        "strokes": True,
        "paper": 0.0,
        "light": 17,
        "rough": 14,
    },
    "watercolor": {
        "paint": "a finished watercolor painting: transparent layered washes, soft color blooms inside the fur, visible brush marks, fine brush lines for the eyes, the nose and the whiskers",
        "mend": "watercolor painting",
        "match": 0.55,
        "strokes": False,
        "paper": 1.0,
        "foot": " The chest is fully painted in solid washes from side to side, and the lower picture edge cuts straight through it.",
        "light": 30,
        "rough": 16,
    },
    "impasto": {
        "paint": "a thick impasto oil painting: bold, broad palette knife and bristle brush strokes, raised ridges of paint, rich colors",
        "mend": "thick impasto oil painting",
        "match": 0.8,
        "strokes": False,
        "paper": 0.0,
        "light": 20,
        "rough": 40,
    },
}
DEFAULT = "oil_gouache"


def paper(picture, strength=1.0, seed=5):
    """The grain of cold-pressed paper, the same on every portrait. picture: H, W, 3 in 0..255"""
    import numpy as np
    from scipy import ndimage as ndi

    h, w = picture.shape[:2]
    g = np.random.default_rng(seed).normal(0, 1, (h, w)).astype(np.float32)
    g = ndi.gaussian_filter(g, 1.3) / 0.216 + 0.8 * ndi.gaussian_filter(g, 3.2) / 0.088
    g = g - np.roll(g, (2, 2), (0, 1))  # lit from the upper left
    g = np.clip(g / max(1e-6, float(g.std())), -2.5, 2.5)
    return np.clip(picture + strength * 2.6 * g[..., None], 0, 255)
