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
    # nature scenes that cross tau (gen9-gen12 at GOP 1, gen13-gen15 at GOP 2)
    ("gen9", "cogvideo::08698___a field with trees in the background"),
    ("gen10", "cogvideo::03254___a group of red fish swimming in an aquarium"),
    ("gen11", "cogvideo::01885___a close up of a large green plant"),
    ("gen12", "cogvideo::05833___a bird sitting on a branch in a tree"),
    ("gen13", "cogvideo::10358___a bunch of pink flowers on a tree"),
    ("gen14", "cogvideo::06612___a bird is sitting on a tree branch"),
    ("gen15", "cogvideo::03605___a fish in a tank with a plant in it"),
    ("real4", "-0T8xWzJ_IY-Scene-008"),
    ("unc1", "-0fnGi9g4ho-Scene-005"),
]
OUT = "figures/fig1_clips.json"
# Pika candidates: the only generator whose clips reach 4+ GOPs (so the strip needs no "clip ends"
# slot). Scored in the pika fold, with the real and uncertain exemplars rescored there too.
# pk1 is the only long Pika clip whose running max crosses the pika-fold tau; pk2-pk6 end in the band.
CLIPS_PIKA = [
    ("pk1", "pika::pika-2ea78880-d032-5150-8df0-af66979a0507"),
    ("pk2", "pika::pika-c0a7a4b8-085a-5884-87dc-2c8b9c36d5a8"),
    ("pk3", "pika::pika-fa5df3f8-4683-5cbf-b81c-ced876e9b029"),
    ("pk4", "pika::pika-647a50b8-c210-52b1-8d31-bdcd4a204b76"),
    ("pk5", "pika::pika-1629caba-387f-53fe-9b22-b0fa2a3568fb"),
    ("pk6", "pika::pika-9471becc-e6ca-5ce0-93ff-cb85408d88a3"),
    ("real4", "-0T8xWzJ_IY-Scene-008"),
    ("unc1", "-0fnGi9g4ho-Scene-005"),
]


def running(df):
    piv = df.pivot_table(index="video_id", columns="gop_idx", values="score").sort_index(axis=1)
    return piv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", default="results/stream-scores/sh_0000.csv")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--fold", default=FOLD, help="held-out generator whose model and tau to use")
    args = ap.parse_args(argv)
    fold = args.fold
    clip_list = CLIPS_PIKA if fold == "pika" else CLIPS
    df = pd.read_csv(args.scores)
    df = df[df.held_generator == fold]
    cal = running(df[df.split == "calib"]).to_numpy()
    finals = np.sort(np.nanmax(cal, axis=1))
    n = len(finals)
    tau = float(finals[math.ceil((n + 1) * (1 - ALPHA)) - 1])
    te = running(df[df.split == "test"])
    clips = []
    for role, vid in clip_list:
        s = te.loc[vid].dropna().to_numpy()[:MAX_GOPS]
        m = np.maximum.accumulate(s)
        clips.append({"video_id": vid, "role": role,
                      "scores": [round(float(x), 4) for x in s],
                      "running_max": [round(float(x), 4) for x in m]})
        print(f"{role} gops={len(s)} final_max={m[-1]:.4f} vid={vid[:50]}")
    spec = {"tau": round(tau, 4), "width": WIDTH, "fold": fold,
            "protocol": "camera-ready: generator::video_id ids (uid-check)", "clips": clips}
    with open(args.out, "w") as f:
        json.dump(spec, f, indent=1)
    print(f"wrote {args.out} tau={tau:.4f} n_cal={n}")


if __name__ == "__main__":
    main()
