"""The shipped 24-tone background palette and its automatic choice (from PetPastelPalette)."""

import colorsys, json, os

PAL = {k: int(v, 16) for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "palette.json"))).items()}
rgb01 = lambda c: ((c >> 16 & 255) / 255, (c >> 8 & 255) / 255, (c & 255) / 255)


def pick(rgb, seed=0, top=3):
    hd = lambda a, b: min(abs(a - b) % 1.0, 1 - abs(a - b) % 1.0) * 360
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    sc = []
    for name, c in PAL.items():
        ch, cs, cv = colorsys.rgb_to_hsv(*rgb01(c))
        q = 0.45 if cs < 0.06 else 1 - abs(hd(h, ch) - 150) / 150 if s > 0.2 and v > 0.15 else 1 - hd(ch, 20 / 360) / 180
        if v > 0.75 and s < 0.25:
            q += (1 - cv) * 3 + cs * 2
        sc.append((q, name))
    sc.sort(reverse=True)
    return sc[seed % min(top, len(sc))][1]
