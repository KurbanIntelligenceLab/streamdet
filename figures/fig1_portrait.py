"""Portrait Figure-1 teaser. Section 3 rehauled: a clean trajectory chart
(no in-plot text) whose three curves each flow into an aligned OUTCOME CARD
(exit early / defer to GPU reasoning / commit real), so the streaming
decisions are the visual product. Absolute-inch grid, explicit gutters.

Run from the repo root: python figures/fig1_portrait.py
Writes figures/fig1_teaser.pdf (+ PNG preview beside it).
Camera-ready: serif text, no subtitles, short labels (the caption carries the detail).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#1A2530"
BLUE = "#0072B2"
DORANGE = "#B87700"
GREEN = "#009E73"
GRAY = "#6B7280"
PBLUE = "#EAF3F9"
PORANGE = "#FDF0DA"
PGREEN = "#E4F4EF"
VERM = "#D55E00"

DATA = Path("results/fig1-data")
# FIG1_SPEC / FIG1_GEN / FIG1_OUT render a variant (e.g. a pika-fold candidate) without touching
# the paper figure; unset, they give the camera-ready teaser.
SPEC = json.loads(Path(os.environ.get("FIG1_SPEC", "figures/fig1_clips.json")).read_text())
_out = os.environ.get("FIG1_OUT", "figures/fig1_teaser")
OUT_PDF = Path(_out + ".pdf")
OUT_PNG = Path(_out + ".png")

# image/MV file prefix per role, and the role key in fig1_clips.json. Generated clips are
# uid-keyed (generator::video_id). The figure shows gen6 (a bridge over a lake): a water/sky scene
# like the real and uncertain clips that survives the wide strip crop.
GEN_KEY = os.environ.get("FIG1_GEN", "gen14")
MV_GOP = int(os.environ.get("FIG1_MVGOP", "1"))   # GOP index for the generated motion panel
CALLOUT = os.environ.get("FIG1_CALLOUT", "1") == "1"   # label the generated crossing with its values
MARK = os.environ.get("FIG1_MARK", "ping")   # alarm marker: bullseye | ping | ring | burst
GEN_FY = float(os.environ.get("FIG1_GENY", "0.38"))   # vertical crop anchor for the generated clip (0 top, 0.5 centre)
GEN_FY_MV = float(os.environ.get("FIG1_GENY_MV", "0.40"))   # same, for the larger motion panel
STRETCH = os.environ.get("FIG1_STRETCH", "1") == "1"   # y axis -log10(1 - M): widens the top, values unchanged
ROLE_FILE = {"gen": GEN_KEY, "real": "real4", "unc": "unc1"}
SPEC_ROLE = {"gen": GEN_KEY, "real": "real4", "unc": "unc1"}
ROLE_LABEL = {"gen": "generated", "real": "real", "unc": "uncertain"}
ROLE_COLOR = {"gen": BLUE, "real": GREEN, "unc": DORANGE}

FIG_W, FIG_H = 3.32, 3.885   # camera-ready: 0.10 in shorter (subtitles removed)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 6.5,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "text.color": INK,
})

LEFT, RIGHT = 0.10, 3.22
CELL_H = 0.31
LANE_GAP = 0.035



def draw_alarm_marker(ax, x, y):
    """The gate-firing marker at the generated crossing, drawn on an inch overlay so circles stay
    round. 'bullseye' is the submitted design; the others are lighter alternatives."""
    from matplotlib.patches import Circle
    if MARK == "bullseye":
        ax.add_patch(Circle((x, y), 0.066, facecolor=BLUE, alpha=0.12, edgecolor="none", zorder=7.5))
        ax.add_patch(Circle((x, y), 0.046, facecolor="white", edgecolor=BLUE, linewidth=1.6,
                            zorder=7.7))
        ax.add_patch(Circle((x, y), 0.018, facecolor=BLUE, edgecolor="none", zorder=7.9))
    elif MARK == "ping":
        for r, a in ((0.060, 0.30), (0.042, 0.60)):
            ax.add_patch(Circle((x, y), r, facecolor="none", edgecolor=BLUE, linewidth=0.7,
                                alpha=a, zorder=7.5))
        ax.add_patch(Circle((x, y), 0.022, facecolor=BLUE, edgecolor="white", linewidth=0.9,
                            zorder=7.9))
    elif MARK == "ring":
        ax.add_patch(Circle((x, y), 0.040, facecolor="white", edgecolor=BLUE, linewidth=1.1,
                            zorder=7.6))
        ax.add_patch(Circle((x, y), 0.020, facecolor=BLUE, edgecolor="none", zorder=7.9))
    elif MARK == "burst":
        for k in range(8):
            t = k * np.pi / 4 + np.pi / 8
            ax.plot([x + 0.034 * np.cos(t), x + 0.054 * np.cos(t)],
                    [y + 0.034 * np.sin(t), y + 0.054 * np.sin(t)], color=BLUE, lw=0.9,
                    solid_capstyle="round", zorder=7.6)
        ax.add_patch(Circle((x, y), 0.022, facecolor=BLUE, edgecolor="white", linewidth=0.9,
                            zorder=7.9))


def frame_chip(ax, text, color, frame_lw, where="inside"):
    """A rounded label chip whose box sits flush with the frame's OUTER left edge: inside the
    top-left corner, or hanging just below the bottom edge. Placed in points, so the chip's
    padding never pushes it past the frame."""
    from matplotlib.transforms import ScaledTranslation
    PAD_PT = 0.25 * 6.0                   # boxstyle pad (fraction of the 6 pt font), in points
    half = frame_lw / 2.0                 # a spine straddles the axes edge
    dx = PAD_PT - half
    if where == "inside":
        y, dy = 1.0, -(PAD_PT - half)     # box top on the frame's outer top edge
    else:
        y, dy = 0.0, -(PAD_PT + half) + 0.3   # box top tucked 0.3 pt under the outer bottom edge (no seam)
    tr = ax.transAxes + ScaledTranslation(dx / 72, dy / 72, ax.figure.dpi_scale_trans)
    t = ax.text(0.0, y, text, transform=tr, ha="left", va="top", clip_on=False, fontsize=6.0,
            fontweight="bold", color="white", zorder=5,
            bbox=dict(boxstyle="square,pad=0.25", fc=color, ec="none"))
    t.get_bbox_patch().set_snap(False)    # spines are unsnapped too, so both rasterize alike
    for sp in ax.spines.values():          # the frame sits above the image and any arrow
        sp.set_snap(False)
        sp.set_zorder(6)

def IN(x, y, w, h):
    return [x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H]


def TX(x, y):
    return x / FIG_W, y / FIG_H


def traj(role):
    key = SPEC_ROLE[role]
    for c in SPEC["clips"]:
        if c["role"] == key:
            return np.array(c["running_max"], float)
    raise KeyError(role)


def raw(role):
    key = SPEC_ROLE[role]
    for c in SPEC["clips"]:
        if c["role"] == key:
            return np.array(c.get("scores", c["running_max"]), float)
    raise KeyError(role)


def crop_to(img, aspect, fy=0.5):
    """Crop to aspect: centred horizontally; vertically at fy (0 top, 0.5 centre, 1 bottom)."""
    h, w = img.shape[:2]
    tw = int(h * aspect)
    if w >= tw:
        x0 = (w - tw) // 2
        return img[:, x0:x0 + tw]
    th = int(w / aspect)
    y0 = int(round(fy * (h - th)))
    return img[y0:y0 + th]


def mv_crop(gx, gy, aspect, fy=0.5):
    """Crop the macroblock grid as crop_to crops the frame (same aspect and anchor)."""
    gh, gw = gx.shape
    tw = int(gh * aspect)
    if gw >= tw:
        c0 = (gw - tw) // 2
        return gx[:, c0:c0 + tw], gy[:, c0:c0 + tw]
    th = max(1, int(round(gw / aspect)))
    r0 = int(round(fy * (gh - th)))
    return gx[r0:r0 + th], gy[r0:r0 + th]


MV_ROWS = 4        # arrows per panel column: one common grid density for every panel
MV_GAIN = 4.0      # drawn length, in grid cells, per macroblock (16 px) of displacement
MV_CAP = 1.6       # longest drawn arrow, in grid cells (longer vectors are clipped)


def quiver_panel(ax, frame_path, npz_path, gop_key, aspect, fy=0.5):
    """Every panel uses the same rule: the mean motion vector of each grid cell, drawn
    with length proportional to its displacement in macroblocks, clipped at MV_CAP."""
    img = crop_to(mpimg.imread(frame_path), aspect, fy)
    ax.imshow(img, interpolation="lanczos", alpha=0.94)
    mv = np.load(npz_path)
    gx, gy = mv_crop(mv[f"{gop_key}_x"], mv[f"{gop_key}_y"], aspect, fy)
    gh, gw = gx.shape
    H, W = img.shape[:2]
    rows = MV_ROWS
    cols = max(1, int(round(rows * W / H)))
    # block-average the macroblock field onto a rows x cols grid
    ri = np.linspace(0, gh, rows + 1).astype(int)
    ci = np.linspace(0, gw, cols + 1).astype(int)
    U = np.array([[gx[ri[i]:ri[i + 1], ci[j]:ci[j + 1]].mean() for j in range(cols)]
                  for i in range(rows)])
    V = np.array([[gy[ri[i]:ri[i + 1], ci[j]:ci[j + 1]].mean() for j in range(cols)]
                  for i in range(rows)])
    cell = H / rows
    L = np.hypot(U, V) / 16.0 * MV_GAIN                 # length in cells
    f = np.where(L > MV_CAP, MV_CAP / np.maximum(L, 1e-9), 1.0)
    U, V = U / 16.0 * MV_GAIN * f * cell, V / 16.0 * MV_GAIN * f * cell
    X, Y = np.meshgrid((np.arange(cols) + 0.5) * W / cols, (np.arange(rows) + 0.5) * H / rows)
    keep = np.hypot(U, V) > 0.40 * cell
    ax.quiver(X[keep], Y[keep], U[keep], V[keep], angles="xy", scale_units="xy", scale=1,
              color=VERM, width=0.008, headwidth=3.6, headlength=3.6, headaxislength=3.2,
              edgecolor="white", linewidth=0.3, zorder=3)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])


_HEAVY_PATH = None


def _heavy_path():
    """Path to a REAL bold face for headings. matplotlib can't read the bold
    weight out of a macOS .ttc, so we extract Helvetica Neue Bold once (it
    matches the figure's Helvetica body) into a cache; falls back to the
    default synthetic bold off-mac."""
    global _HEAVY_PATH
    if _HEAVY_PATH is not None:
        return _HEAVY_PATH or None
    cache = Path(OUT_PNG).parent / "HelveticaNeue-Bold.ttf"
    try:
        if not cache.exists():
            from fontTools.ttLib import TTCollection
            col = TTCollection("/System/Library/Fonts/HelveticaNeue.ttc")
            col.fonts[1].save(str(cache))   # face 1 = Helvetica Neue Bold
        import matplotlib.font_manager as fm
        fm.fontManager.addfont(str(cache))
        _HEAVY_PATH = str(cache)
    except Exception:
        _HEAVY_PATH = ""
    return _HEAVY_PATH or None


def _overlay(fig):
    """A transparent full-figure axes in INCH coordinates (0..FIG_W, 0..FIG_H).
    One inch in x equals one inch in y on paper, so a Circle drawn here is
    truly round regardless of the figure's aspect ratio."""
    if not hasattr(fig, "_ovl"):
        ax = fig.add_axes([0, 0, 1, 1], zorder=12)
        ax.set_xlim(0, FIG_W)
        ax.set_ylim(0, FIG_H)
        ax.axis("off")
        ax.patch.set_alpha(0.0)
        fig._ovl = ax
    return fig._ovl


def _overlay_bg(fig):
    """Like _overlay but UNDERNEATH the content axes, so anything drawn here is
    occluded by the frame cells and shows only in the gaps between them."""
    if not hasattr(fig, "_ovlbg"):
        ax = fig.add_axes([0, 0, 1, 1], zorder=-1)
        ax.set_xlim(0, FIG_W)
        ax.set_ylim(0, FIG_H)
        ax.axis("off")
        ax.patch.set_alpha(0.0)
        fig._ovlbg = ax
    return fig._ovlbg


def section_header(fig, y, num, title, sub=None, left=False):
    import matplotlib.font_manager as fm
    from matplotlib.patches import Circle
    cx = (LEFT + RIGHT) / 2
    ov = _overlay(fig)
    ren = fig.canvas.get_renderer()
    R = 0.088          # badge radius, inches
    GAP = 0.115        # badge-to-title gap, inches
    hp = None   # camera-ready: bold serif to match the body text
    tkw = ({"fontproperties": fm.FontProperties(fname=hp, size=8.0)} if hp
           else {"fontsize": 8.0, "fontweight": "bold"})
    dkw = ({"fontproperties": fm.FontProperties(fname=hp, size=7.0)} if hp
           else {"fontsize": 7.0, "fontweight": "bold"})
    # measure the title so the badge+title pair can be laid out as a unit
    ttl = fig.text(*TX(cx, y), title, ha="left", va="center", color=INK, **tkw)
    fig.canvas.draw()
    tw_in = ttl.get_window_extent(ren).width / fig.bbox.width * FIG_W
    # left-aligned (keeps the header clear of a right-hand card column) or
    # centred as a unit
    startx = LEFT if left else cx - (2 * R + GAP + tw_in) / 2
    bx = startx + R
    ov.add_patch(Circle((bx, y), R, facecolor=INK, edgecolor="none",
                        zorder=13))
    # tiny downward nudge so the digit reads optically centred in the disc
    ov.text(bx, y - 0.004, num, ha="center", va="center", color="white",
            zorder=14, **dkw)
    ttl.set_position(TX(startx + 2 * R + GAP, y))
    if sub:
        sx, sha = (startx + 2 * R + GAP, "left") if left else (cx, "center")
        fig.text(*TX(sx, y - 0.145), sub, ha=sha,
                 va="center", fontsize=5.5, color=GRAY, style="italic")


# ------------------------------------------------------------- section 1
def strip_row(fig):
    section_header(fig, 3.735, "1", "Video arrives one GOP at a time")
    n, gapx = 4, 0.045
    cell_w = (RIGHT - LEFT - (n - 1) * gapx) / n
    lane_tops = {r: 3.575 - i * (CELL_H + LANE_GAP) for i, r in enumerate(("gen", "real", "unc"))}
    aspect = cell_w / CELL_H
    for role, ytop in lane_tops.items():
        y0 = ytop - CELL_H
        pref = ROLE_FILE[role]
        n_gen = min(len(traj("gen")), 4)          # a short generated clip ends early
        slots = list(range(n_gen)) if role == "gen" else [0, 1, 2, 3]
        for k in slots:
            ax = fig.add_axes(IN(LEFT + k * (cell_w + gapx), y0, cell_w,
                                 CELL_H))
            ax.set_zorder(1)   # above the registration-stem background layer
            ax.imshow(crop_to(mpimg.imread(DATA / f"{pref}_f{k}.jpg"), aspect,
                              GEN_FY if role == "gen" else 0.5),
                      aspect="auto", interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(ROLE_COLOR[role])
                s.set_linewidth(0.9)
            if k == 0:
                frame_chip(ax, ROLE_LABEL[role], ROLE_COLOR[role], 0.9, "inside")
        if role == "gen" and n_gen < 4:
            ax = fig.add_axes(IN(LEFT + n_gen * (cell_w + gapx), y0,
                                 (4 - n_gen) * cell_w + (3 - n_gen) * gapx, CELL_H))
            ax.set_zorder(1)
            ax.set_facecolor("#F4F5F7")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor("#B9C0C9")
                s.set_linewidth(0.7)
                s.set_linestyle((0, (2.5, 2.5)))
            ax.text(0.5, 0.5, "clip ends",
                    ha="center", va="center", fontsize=6.5, color=GRAY,
                    style="italic", transform=ax.transAxes, linespacing=1.4)
    ay = lane_tops["unc"] - CELL_H - 0.105
    ov = _overlay(fig)
    from matplotlib.patches import Circle, Polygon
    from matplotlib.collections import LineCollection
    gr = tuple(int(GRAY[i:i + 2], 16) / 255 for i in (1, 3, 5))
    x_end = RIGHT - 0.02
    # a ruler-like GOP time-axis: contiguous segments (flush, no gaps)
    # alternating darker / lighter, the whole bar fading toward the
    # un-streamed future, capped by a matching arrow-head
    n_seg = 22
    e = np.linspace(LEFT, x_end, n_seg + 1)
    segs, cols = [], []
    for i in range(n_seg):
        grad = 1.0 - 0.48 * i / (n_seg - 1)        # overall fade
        base = 0.95 if i % 2 == 0 else 0.42         # darker '=' vs lighter '-'
        segs.append([[e[i], ay], [e[i + 1], ay]])
        cols.append((*gr, min(1.0, base * grad)))
    ov.add_collection(LineCollection(segs, colors=cols, linewidths=3.0,
                                     capstyle="butt", zorder=6))
    a_tail = 0.95 * (1.0 - 0.48)                     # shade at the bar's end
    ov.add_patch(Polygon([[x_end, ay + 0.044], [x_end + 0.10, ay],
                          [x_end, ay - 0.044]], closed=True,
                         facecolor=(*gr, a_tail), edgecolor="none", zorder=6))
    lane_top = lane_tops["gen"]                # very top of the strip stack
    ovbg = _overlay_bg(fig)                     # BEHIND the frame cells
    for k in range(n):
        cxk = LEFT + k * (cell_w + gapx) + cell_w / 2
        # a registration stem tying each GOP marker UP through all three rows
        # to the frames it timestamps; drawn on the background layer, so it is
        # occluded by the frames and reads only in the gaps between them
        ovbg.plot([cxk, cxk], [ay, lane_top], color=VERM, lw=1.1, zorder=1,
                  solid_capstyle="round")
        ov.add_patch(Circle((cxk, ay), 0.044, facecolor="white",
                            edgecolor="none", zorder=8.5))
        ov.add_patch(Circle((cxk, ay), 0.032, facecolor=VERM,
                            edgecolor="white", linewidth=0.8, zorder=9))
        ov.text(cxk, ay - 0.078, f"$t_{{{k+1}}}$", ha="center", va="center",
                fontsize=6.3, color=GRAY, zorder=9)
    return ay - 0.100


# ------------------------------------------------------------- section 2
def mv_row(fig, top):
    hy = top - 0.105
    section_header(fig, hy, "2", "The bitstream already holds the motion")
    # taller panels; the square generated clip gets a narrower panel than the 16:9 real one
    p_h, gapx = 0.52, 0.10
    pw_g = (RIGHT - LEFT - gapx) * 0.43
    pw_r = (RIGHT - LEFT - gapx) - pw_g
    y0 = hy - 0.135 - p_h          # no subtitle line
    aspect = pw_g / p_h
    axg = fig.add_axes(IN(LEFT, y0, pw_g, p_h))
    mg = MV_GOP                                   # which GOP's motion field panel 2 shows
    quiver_panel(axg, DATA / f"{ROLE_FILE['gen']}_f{mg}.jpg", DATA / f"{ROLE_FILE['gen']}_mv.npz",
                 f"g{mg}", aspect, GEN_FY_MV)
    for s in axg.spines.values():
        s.set_edgecolor(BLUE)
        s.set_linewidth(1.0)
    # panel tags hang just below each panel, so they never cover the subject
    frame_chip(axg, "generated: erratic motion", BLUE, 1.0, "below")
    aspect = pw_r / p_h
    axr = fig.add_axes(IN(LEFT + pw_g + gapx, y0, pw_r, p_h))
    quiver_panel(axr, DATA / "real4_f1.jpg", DATA / "real4_mv.npz", "g1",
                 aspect)
    for s in axr.spines.values():
        s.set_edgecolor(GREEN)
        s.set_linewidth(1.0)
    frame_chip(axr, "real: smooth motion", GREEN, 1.0, "below")
    return y0


# ------------------------------------------------------------- section 3
def chart_row(fig, mv_bottom):
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    tau, w = float(SPEC["tau"]), float(SPEC["width"])
    hy = mv_bottom - 0.235          # leaves room for the panel-2 tags hanging below
    section_header(fig, hy, "3", "One score, three outcomes", left=True)

    # legend strip: line-style key lives BELOW the graph, centred under the
    # plot's data span (drawn later, once ch_bot is known)
    ch_top = hy - 0.150            # no subtitle line
    ch_bot = 0.420     # plot sits low; cards are decoupled onto the overlay
    YLO, YHI = -0.07, 1.12          # chart data y-range (also the card frame)
    if STRETCH:
        # plot every score at -log10(1 - v): the same measured values, with the axis widened near 1
        # so a crossing of tau from just below reads at a glance (ticks keep the original values)
        def Y(v):
            return -np.log10(1.0 - np.minimum(np.asarray(v, dtype=float), 0.9999))
        YLO, YHI = float(Y(YLO)), 1.90
    else:
        def Y(v):
            return np.asarray(v, dtype=float)
    K = (YHI - YLO) / 1.19          # text offsets below are in linear-axis units; scale them
    axs = fig.add_axes(IN(0.38, ch_bot, RIGHT - 0.38, ch_top - ch_bot))
    T = 8
    XMAX = 11.3     # data ends at 8; 8.45-11.3 is the annotation lane
    LANE = 10.0     # lane centerline

    # zones: commit-generated above the gate, defer band under it
    axs.fill_between([0.55, 8.45], Y(tau), YHI, color=PBLUE, alpha=0.65,
                     zorder=0, lw=0)
    axs.fill_between([0.55, 8.45], Y(tau - w), Y(tau), color=PORANGE, alpha=0.8,
                     zorder=0, lw=0)
    axs.plot([0.55, 8.45], [Y(tau), Y(tau)], color=INK, ls=(0, (5, 2.4)),
             lw=1.0, zorder=2, clip_on=False)
    if CALLOUT:   # the callout occupies the left; label the threshold at its right end
        axs.text(8.42, Y(tau) + 0.05 * K, "threshold $\\tau$", fontsize=6.3,
                 color=INK, ha="right", va="bottom", zorder=8)
    else:
        axs.text(0.72, Y(tau) + 0.05 * K, "threshold $\\tau$", fontsize=6.3,
                 color=INK, ha="left", va="bottom", zorder=8)
    axs.text(8.42 if CALLOUT else 5.2, (Y(tau) + Y(tau - w)) / 2, "uncertain band", fontsize=6.0,
             style="italic", color=DORANGE, alpha=0.95, ha="right" if CALLOUT else "center",
             va="center", zorder=8)

    glow = [pe.Stroke(linewidth=2.5, foreground="white"), pe.Normal()]

    def series(role, color, upto=None, z=4):
        s_raw = raw(role)
        m = traj(role)
        n = min(len(s_raw), len(m), T) if upto is None else upto
        t = np.arange(1, n + 1)
        # the raw per-GOP signal: dashed trace beneath the envelope
        axs.plot(t, Y(s_raw[:n]), color=color, lw=1.25, ls=(0, (2.4, 1.5)),
                 alpha=0.62, marker="o", ms=1.9, mfc="white", mew=0.6,
                 zorder=z, clip_on=False)
        # the running-max envelope: a true staircase riding the signal
        axs.plot(t, Y(m[:n]), color=color, lw=1.5, zorder=z + 1,
                 drawstyle="steps-post", path_effects=glow, clip_on=False,
                 solid_capstyle="round")
        axs.plot(t, Y(m[:n]), color=color, lw=0, marker="o", ms=2.0,
                 zorder=z + 1, clip_on=False)
        return m, n

    g = traj("gen")
    flagged = bool(g.max() >= tau)            # False: the generated clip ends below tau
    cross = int(np.argmax(g >= tau)) + 1 if flagged else len(g)
    series("gen", BLUE, upto=cross, z=5)
    u, _ = series("unc", DORANGE)
    r, _ = series("real", GREEN)
    u = u[:T]
    r = r[:T]

    # gate-firing marker at the generated crossing: a clean "detection pulse"
    # bullseye, drawn on the INCH overlay so the rings are truly circular
    from matplotlib.patches import Circle
    bx, by = cross, g[cross - 1]
    ovg = _overlay(fig)
    ix = 0.38 + (bx - 0.55) / (XMAX - 0.55) * (RIGHT - 0.38)
    iy = ch_bot + (Y(by) - YLO) / (YHI - YLO) * (ch_top - ch_bot)
    if flagged:
        draw_alarm_marker(ovg, ix, iy)

    # callout: state the crossing with its values in the free space above tau, and mark the
    # decision time with a faint guide, so the early alarm reads at a glance
    if CALLOUT and flagged:
        val = g[cross - 1]
        axs.plot([cross, cross], [YLO + 0.07 * K, Y(val)], color=BLUE, lw=0.7, ls=(0, (1.2, 1.6)),
                 alpha=0.75, zorder=1.5)
        lab = axs.text(cross + 0.30, Y(val), f"alarm: $M_{{{cross}}} = {val:.2f} \\geq \\tau = {tau:.2f}$",
                       fontsize=6.2, color=BLUE, fontweight="bold", ha="left", va="center", zorder=8)
        axs.set_xlim(0.55, XMAX); axs.set_ylim(YLO, YHI)       # fix the transform before measuring
        bb = lab.get_window_extent(fig.canvas.get_renderer())
        lab_end = axs.transData.inverted().transform((bb.x1, bb.y0))[0]

    # OUTCOME CARDS: a fixed right-hand column drawn on the INCH overlay,
    # DECOUPLED from the plot -- so the chart can sit low (no white gap below)
    # without dragging the taller card column off the figure.
    from matplotlib.patches import Rectangle
    ov = _overlay(fig)
    CARD_X = 2.90                              # column centre, inches
    W_IN = 0.46                                # chip width on paper (inches)
    CH_IN = W_IN * 9 / 16                       # chip height (16:9)
    TAG_IN, SUB_IN = 0.082, 0.078              # measured text-line heights
    GCT_IN, GTS_IN, GBLK_IN = 0.026, 0.014, 0.040
    SUB_IN = GTS_IN = 0.0                      # no subtitle line
    block_in = CH_IN + GCT_IN + TAG_IN + GTS_IN + SUB_IN
    stack_in = 3 * block_in + 2 * GBLK_IN
    blocks = [
        ("gen", 1, BLUE, (f"generated at GOP {cross}" if flagged else "generated: to GPU"), None,
         (lab_end + 0.12, Y(by)) if (CALLOUT and flagged) else (bx + 0.42, Y(by) + 0.03 * K)),
        ("unc", 7, DORANGE, "uncertain: to GPU", None, (T + 0.14, Y(u[-1]))),
        ("real", 3, GREEN, "real at clip end", None, (7 + 0.14, Y(r[-1]))),
    ]

    def d2ix(xd):
        return 0.38 + (xd - 0.55) / (XMAX - 0.55) * (RIGHT - 0.38)

    def d2iy(yd):
        return ch_bot + (yd - YLO) / (YHI - YLO) * (ch_top - ch_bot)

    yc = (ch_top + ch_bot) / 2 + stack_in / 2 + 0.010   # centre on the plot,
    #                                                   nudged up for edge room
    for role, fidx, col, tag, sub, (exd, eyd) in blocks:
        fcy = yc - CH_IN / 2
        img = crop_to(mpimg.imread(DATA / f"{ROLE_FILE[role]}_f{fidx}.jpg"),
                      16 / 9, GEN_FY if role == "gen" else 0.5)
        ov.imshow(img, extent=[CARD_X - W_IN / 2, CARD_X + W_IN / 2,
                               fcy - CH_IN / 2, fcy + CH_IN / 2],
                  aspect="auto", interpolation="lanczos", zorder=13)
        ov.add_patch(Rectangle((CARD_X - W_IN / 2, fcy - CH_IN / 2), W_IN,
                               CH_IN, fill=False, edgecolor=col, lw=1.0,
                               zorder=13.5))
        # the top card's leader arrives from below-left: attach it to the
        # card's LOWER-left corner so it passes under the section subtitle
        end_y = fcy - CH_IN / 2 + 0.02 if role == "gen" else fcy
        ov.plot([d2ix(exd), CARD_X - W_IN / 2 - 0.05], [d2iy(eyd), end_y],
                color=GRAY, lw=0.5, alpha=0.55, zorder=11)
        ty = fcy - CH_IN / 2 - GCT_IN - TAG_IN / 2
        ov.text(CARD_X, ty, tag, fontsize=6.0, color=col, va="center",
                ha="center", fontweight="bold", zorder=13.5)
        sy = ty - TAG_IN / 2 - GTS_IN - SUB_IN / 2
        yc = sy - SUB_IN / 2 - GBLK_IN

    axs.set_xlim(0.55, XMAX)
    axs.set_ylim(YLO, YHI)
    axs.set_xticks([1, 2, 4, 6, 8])
    if STRETCH:
        axs.set_yticks(Y([0, 0.5, 0.9]), ["0.0", "0.5", "0.9"])
    else:
        axs.set_yticks([0, 0.5, 1.0])
    axs.set_xlabel("stream time (GOPs)", fontsize=6.5, labelpad=1.5)
    # centre the x-label under the DATA span, not the axes+lane
    axs.xaxis.set_label_coords((4.5 - 0.55) / (11.3 - 0.55), -0.115)
    axs.set_ylabel("running max $M_t$", fontsize=6.5, labelpad=1.5)
    axs.tick_params(labelsize=6.0, length=2, pad=1.5, color=GRAY)
    for sp in ("top", "right"):
        axs.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        axs.spines[sp].set_color(GRAY)
    axs.spines["bottom"].set_bounds(0.55, 8.45)

    # line-style legend BELOW the graph, centred under the plotted data span
    ly = 0.135
    LC = 0.38 + (4.5 - 0.55) / (XMAX - 0.55) * (RIGHT - 0.38)
    x0 = LC - 0.83
    fig.add_artist(Line2D([TX(x0, ly)[0], TX(x0 + 0.17, ly)[0]],
                          [TX(x0, ly)[1]] * 2, transform=fig.transFigure,
                          color=INK, lw=2.0, solid_capstyle="round"))
    fig.text(*TX(x0 + 0.215, ly), "running max $M_t$", fontsize=6.3,
             color=INK, va="center", ha="left")
    x1 = LC + 0.10
    fig.add_artist(Line2D([TX(x1, ly)[0], TX(x1 + 0.17, ly)[0]],
                          [TX(x1, ly)[1]] * 2, transform=fig.transFigure,
                          color=INK, lw=1.2, ls=(0, (2.4, 1.5)), alpha=0.85))
    fig.text(*TX(x1 + 0.215, ly), "per-GOP score $s_t$", fontsize=6.3,
             color=GRAY, va="center", ha="left")


def main():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
    bottom1 = strip_row(fig)
    bottom2 = mv_row(fig, bottom1)
    chart_row(fig, bottom2)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=240)
    print("wrote", OUT_PDF, "and preview")


if __name__ == "__main__":
    main()
