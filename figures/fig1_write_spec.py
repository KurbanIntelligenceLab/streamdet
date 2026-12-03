"""Write fig1_clips.json for the camera-ready teaser.

The exemplars were picked on visual content from candidates in the cogvideo fold of the
corrected stage-1 scores (generated clips keyed generator::video_id). This script records
them with their real per-GOP scores, running maxima, and the fold's end-calibrated
threshold tau (split-conformal order statistic, alpha = 0.05), all recomputed from the
score table, so the figure carries no typed-in number.

Run from the repo root: python figures/fig1_write_spec.py [--scores results/stream-scores/sh_0000.csv]
"""
import argparse
import json
import math

import numpy as np
import pandas as pd

FOLD, ALPHA, WIDTH = "cogvideo", 0.05, 0.10
MAX_GOPS = 9   # the chart shows 8 GOPs; unc1 runs 11, and its running max is flat after GOP 8
CLIPS = [  # (role, video_id)
    ("gen1", "cogvideo::05524___the sun is shining through the window of a car"),
    ("gen2", "cogvideo::03710___a red lawn mower sitting on top of a table"),
    ("gen3", "cogvideo::01812___a blurry image of a football team running on a field"),
    ("gen4", "cogvideo::02830___a river surrounded by trees and rocks"),
    ("gen5", "cogvideo::04517___a large white boat sitting on top of a dock"),
    ("gen6", "cogvideo::06568___a large green bridge over a body of water"),
    ("gen7", "cogvideo::10706___a fighter jet flying over a body of water"),
    ("gen8", "cogvideo::03326___two planes are flying in the sky side by side"),
    ("real4", "-0T8xWzJ_IY-Scene-008"),
    ("unc1", "-0fnGi9g4ho-Scene-005"),
]
OUT = "figures/fig1_clips.json"


def running(df):
    piv = df.pivot_table(index="video_id", columns="gop_idx", values="score").sort_index(axis=1)
    return piv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", default="results/stream-scores/sh_0000.csv")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    df = pd.read_csv(args.scores)
    df = df[df.held_generator == FOLD]
    cal = running(df[df.split == "calib"]).to_numpy()
    finals = np.sort(np.nanmax(cal, axis=1))
    n = len(finals)
    tau = float(finals[math.ceil((n + 1) * (1 - ALPHA)) - 1])
    te = running(df[df.split == "test"])
    clips = []
    for role, vid in CLIPS:
        s = te.loc[vid].dropna().to_numpy()[:MAX_GOPS]
        m = np.maximum.accumulate(s)
        clips.append({"video_id": vid, "role": role,
                      "scores": [round(float(x), 4) for x in s],
                      "running_max": [round(float(x), 4) for x in m]})
        print(f"{role} gops={len(s)} final_max={m[-1]:.4f} vid={vid[:50]}")
    spec = {"tau": round(tau, 4), "width": WIDTH, "fold": FOLD,
            "protocol": "camera-ready: generator::video_id ids (uid-check)", "clips": clips}
    with open(args.out, "w") as f:
        json.dump(spec, f, indent=1)
    print(f"wrote {args.out} tau={tau:.4f} n_cal={n}")


if __name__ == "__main__":
    main()
