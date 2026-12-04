"""Render the README hero: Figure 1 beside the three key numbers, as light and dark PNGs.

GitHub draws HTML tables with borders and does not lay images out side by side reliably, so the
pair is one image. The README places the two files in a <picture> element so each matches the
reader's theme. The same numbers appear in the README text, so search and assistants read them.

Run from the repo root: python figures/readme_hero.py
Reads docs/assets/teaser.png; writes docs/assets/hero-light.png and docs/assets/hero-dark.png.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/HelveticaNeue.ttc"   # faces: 0 Regular, 10 Medium
ASSETS = Path("docs/assets")
TEASER = ASSETS / "teaser.png"

PAD = 36                     # white card margin around the figure
RADIUS = 28                  # card corner radius
GAP = 110                    # space between the card and the numbers
COL_W = 640                  # width of the numbers column
NUM_PX, SUP_PX, CAP_PX = 128, 62, 40
CAP_LINE = 54
NUM_TO_CAP = 26              # gap from number baseline area to caption
BLOCK_GAP = 96               # gap between stat blocks

THEMES = {   # number ink, caption ink, card border
    "light": ("#1D1D1F", "#6E6E73", None),
    "dark": ("#F0F6FC", "#9198A1", None),
}
# (number, superscript, suffix, caption lines)
STATS = [
    ("0.85", "", "", ["AUC from the first", "group of pictures"]),
    ("10", "5", "×", ["less compute per GOP", "than a pixel model"]),
    ("16%", "", "", ["of clips reach a GPU,", "at pixel-model accuracy"]),
]


def font(px, face):
    return ImageFont.truetype(FONT, px, index=face)


def card(teaser):
    w, h = teaser.size
    c = Image.new("RGBA", (w + 2 * PAD, h + 2 * PAD), (0, 0, 0, 0))
    mask = Image.new("L", c.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, c.width - 1, c.height - 1], RADIUS, fill=255)
    c.paste(Image.new("RGBA", c.size, "white"), (0, 0), mask)
    c.paste(teaser, (PAD, PAD))
    return c


def render(theme):
    ink, muted, _ = THEMES[theme]
    fig = card(Image.open(TEASER).convert("RGBA"))
    fnum, fsup, fcap = font(NUM_PX, 10), font(SUP_PX, 10), font(CAP_PX, 0)
    block_h = NUM_PX + NUM_TO_CAP + len(STATS[0][3]) * CAP_LINE
    stack_h = len(STATS) * block_h + (len(STATS) - 1) * BLOCK_GAP
    W, H = fig.width + GAP + COL_W, fig.height
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    img.alpha_composite(fig, (0, 0))
    d = ImageDraw.Draw(img)
    x0 = fig.width + GAP
    y = (H - stack_h) // 2
    for num, sup, suf, cap in STATS:
        x = x0
        for t, f, dy in [(num, fnum, 0), (sup, fsup, int(NUM_PX * 0.07)), (suf, fnum, 0)]:
            if t:
                d.text((x, y + dy), t, font=f, fill=ink)
                x += d.textlength(t, font=f)
        cy = y + NUM_PX + NUM_TO_CAP
        for k, line in enumerate(cap):
            d.text((x0 + 4, cy + k * CAP_LINE), line, font=fcap, fill=muted)
        y += block_h + BLOCK_GAP
    img.save(ASSETS / f"hero-{theme}.png", optimize=True)


if __name__ == "__main__":
    for t in THEMES:
        render(t)
    print("wrote", ASSETS / "hero-light.png", ASSETS / "hero-dark.png")
