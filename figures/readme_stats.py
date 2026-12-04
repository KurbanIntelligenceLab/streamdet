"""Render the README's key-number strip as light and dark PNGs.

GitHub styles HTML tables with borders and heading rules, so the strip is drawn as an image
instead: three large numbers with short captions, no rules, on a transparent background.
The README places the two files in a <picture> element so each matches the reader's theme.
The same numbers appear in the README text, so search and assistants still read them.

Run from the repo root: python figures/readme_stats.py
Writes docs/assets/stats-light.png and docs/assets/stats-dark.png.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/HelveticaNeue.ttc"   # faces: 0 Regular, 10 Medium
OUT = Path("docs/assets")
SCALE = 2                                          # draw at 2x for sharp retina display
W, H = 900 * SCALE, 168 * SCALE
NUM_PX, CAP_PX, SUP_PX = 52 * SCALE, 17 * SCALE, 26 * SCALE
LINE = 23 * SCALE
NUM_TOP, CAP_TOP = 18 * SCALE, 94 * SCALE

THEMES = {   # number ink, caption ink
    "light": ("#1D1D1F", "#6E6E73"),
    "dark": ("#F0F6FC", "#9198A1"),
}
# (number, superscript, suffix, caption lines)
STATS = [
    ("0.85", "", "", ["AUC from the first", "group of pictures"]),
    ("10", "5", "×", ["less compute per GOP", "than a pixel model"]),
    ("16%", "", "", ["of clips reach a GPU,", "at pixel-model accuracy"]),
]


def font(px, face):
    return ImageFont.truetype(FONT, px, index=face)


def render(theme):
    ink, muted = THEMES[theme]
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    fnum, fsup, fcap = font(NUM_PX, 10), font(SUP_PX, 10), font(CAP_PX, 0)
    col = W / len(STATS)
    for i, (num, sup, suf, cap) in enumerate(STATS):
        cx = col * (i + 0.5)
        parts = [(num, fnum, 0), (sup, fsup, int(NUM_PX * 0.07)), (suf, fnum, 0)]
        widths = [d.textlength(t, font=f) for t, f, _ in parts]
        x = cx - sum(widths) / 2
        for (t, f, dy), w in zip(parts, widths):
            if t:
                d.text((x, NUM_TOP + dy), t, font=f, fill=ink)
            x += w
        for k, line in enumerate(cap):
            d.text((cx, CAP_TOP + k * LINE), line, font=fcap, fill=muted, anchor="ma")
    OUT.mkdir(parents=True, exist_ok=True)
    img.save(OUT / f"stats-{theme}.png", optimize=True)


if __name__ == "__main__":
    for t in THEMES:
        render(t)
    print("wrote", OUT / "stats-light.png", OUT / "stats-dark.png")
