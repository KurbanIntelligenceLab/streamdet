# Figure tooling

Everything in the paper's Figure 1 is real data. These scripts reproduce it, from the repo root:

1. `fig1_pick.py` lists candidate exemplars from the stream-scores table: an early-exiting
   generated clip, a low real clip, and a deferred clip. `fig1_write_spec.py` records the
   chosen clips (cogvideo fold) with their per-GOP scores, running maxima, and the fold's
   end-calibrated threshold, all recomputed from the score table, in `fig1_clips.json`.
   Generated clips are named `generator::video_id`, as in the score tables.
2. `fig1_data.py` (cluster or offline): extracts GOP-aligned frames (JPEG) and the
   per-macroblock codec motion-vector field (npz) for the chosen clips via PyAV's side-data
   export.
3. `fig1_portrait.py` composes the single-column teaser: frame strips, the generated-vs-real
   motion-vector pair (both panels drawn with one rule: the mean vector per grid cell, length
   proportional to displacement, clipped at 1.6 cells), and the running-score chart with the
   threshold and deferral band. The chart's y axis plots each score at -log10(1 - M), with ticks
   in score units, so the step over the threshold is legible; the values are unchanged.
   `FIG1_STRETCH=0` draws a linear axis, `FIG1_GEN=<role>` picks another exemplar from the spec,
   and `FIG1_OUT=<path>` writes somewhere other than `figures/fig1_teaser`.
