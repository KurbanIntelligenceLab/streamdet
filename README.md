<h3 align="center">Detect Early, Escalate Rarely:<br>Anytime Detection of AI-Generated Video from the Compressed Bitstream</h3>

<p align="center">
  <b>Mert Onur Cakiroglu</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Mehmet M. Dalkilic</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Hasan Kurban</b><sup>2</sup>
  <br>
  <sup>1</sup>Indiana University Bloomington &nbsp;&nbsp;
  <sup>2</sup>Hamad Bin Khalifa University
  <br>
  <sub>AAAI 2027 &nbsp;·&nbsp; Kurban Intelligence Lab</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.19476"><img alt="Paper" src="https://img.shields.io/badge/arXiv-2607.19476-B31B1B?style=flat-square&logo=arxiv&logoColor=white"></a>
  <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-1F4E79?style=flat-square">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-0A7BBB?style=flat-square"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Stage 1 runs on CPU" src="https://img.shields.io/badge/stage%201-CPU%20only-2E7D32?style=flat-square">
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#data"><b>Data</b></a> &nbsp;·&nbsp;
  <a href="#reproducing-the-paper"><b>Reproduce</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

<br>

Detectors of AI-generated video usually score whole clips offline, after decoding them to pixels,
and increasingly with large vision-language models. Deployed video arrives as a stream.
**streamdet** treats detection as streaming perception. It scores the motion field that the encoder
already wrote into the bitstream, one group of pictures (GOP) at a time, which costs a parse rather
than a neural forward pass. It raises an alarm as soon as the evidence is strong, and it sends only
the clips that end near the threshold to a heavier detector.

<p align="center">
  <img alt="A generated, a real and an uncertain clip scored one GOP at a time" src="docs/assets/teaser.png" width="62%">
</p>

<sub>A generated clip crosses the threshold at its second GOP. A real clip ends far below it and is
called real. A clip that ends inside the band below the threshold is deferred to the GPU stage.</sub>

## Highlights

- **Cheap and early.** The codec stage reaches an AUC of 0.85 from the first GOP. A pixel model
  reaches 0.84, at five orders of magnitude more compute per GOP.
- **One threshold for every stopping time.** The running maximum of the per-GOP scores never
  decreases, so a single threshold calibrated at stream end controls the false-positive rate at
  whatever prefix the detector stops. Recalibrating at each prefix does not.
- **Escalate rarely.** Deferring 16% of clips to the pixel model raises accuracy from 0.68 to 0.71.
  That matches running the pixel model on every GOP, at 7x less compute.
- **A frontier, not a single point.** A closed form maps each compute budget to one point on a
  compute-accuracy frontier, and the code measures that frontier end to end.

## Quick start

You need [conda](https://docs.conda.io/) and `git`. Stage 1 runs on CPU. A GPU is needed only for
the stage-2 arms (pixel model, VLM).

```bash
git clone https://github.com/KurbanIntelligenceLab/streamdet.git
cd streamdet
conda env create -f environment.yml
conda activate streamdet
export VIDAUDIT_PATH=/path/to/vidaudit      # companion toolkit, see below
```

Two checks that need no data:

```bash
# End to end on synthesized clips: the full stage-1 pipeline, about a minute on CPU.
PYTHONPATH="$PWD" python tests/smoke_local.py

# The theory, by assertion on synthetic data (NumPy only):
# anytime validity, cascade compute and the budget frontier.
PYTHONPATH="$PWD" python -m streamdet.metrics    # prints ALL SMOKE TESTS PASSED
```

### How it works

| | Stage 1: codec | Stage 2: escalation |
|---|---|---|
| **Input** | Codec motion vectors per 16-frame chunk, read from the bitstream | Decoded frames of a deferred clip |
| **Model** | 13-d motion and spectral features with VidAudit's audited readout | CLIP ViT-B/32 embeddings with a linear readout, or Ivy-xDetector (Qwen2.5-VL-3B) |
| **Compute** | About 10<sup>5</sup> MACs per chunk, CPU only | About 1.8 x 10<sup>10</sup> MACs per chunk (pixel model) |
| **Decision** | Alarm when the running max reaches the threshold; defer when it ends in the band below it | The final label for a deferred clip |

The threshold is set by split conformal calibration on held-out real clips (1,200 per fold), at a
false-positive level of 0.05. The deferral band has width 0.10 by default.

## Results

Leave-one-generator-out over seven generators on the matched GenVidBench cell (about 27k clips).
Decision accuracy carries clip-level 95% bootstrap intervals. GPU share is the fraction of clips
that reach a GPU stage. Cascades emit decisions, not scores (n/a).

| System | AUC at full length | AUC at first GOP | Decision accuracy | GPU share | MACs per clip |
|:---|:---:|:---:|:---:|:---:|:---:|
| Codec stage 1 (anytime) | 0.61 | **0.85** | 0.68 [0.68, 0.69] | **0%** | **1.8 x 10<sup>6</sup>** |
| Pixel model on every chunk | 0.72 | 0.84 | 0.71 [0.71, 0.72] | 100% | 3.3 x 10<sup>11</sup> |
| ReStraV (offline, whole clip) | **0.94** | n/a | **0.89** [0.89, 0.90] | 100% | ~1.4 x 10<sup>11</sup> |
| **Codec, deferring to the pixel model** | n/a | n/a | 0.71 [0.70, 0.72] | 16% | 4.8 x 10<sup>10</sup> |
| **Codec, deferring to ReStraV** | n/a | n/a | 0.74 [0.73, 0.75] | 16% | 2.3 x 10<sup>10</sup> |

The codec stage is most informative on the first GOP, where it matches the pixel model. ReStraV
sets the accuracy ceiling, offline and on whole clips. Deferring the same 16% of clips to it reaches
0.74, at 6x less compute than running it alone. ReStraV MACs are an order-of-magnitude estimate.

<p align="center">
  <img alt="Decision accuracy against expected compute per clip" src="docs/assets/frontier.png" width="70%">
</p>

The paper also escalates to a small VLM on a balanced 2,154-clip subsample, and replicates the
results on AIGVDBench and GenVideo-Val.

## Companion toolkits

Two of our toolkits are used but not vendored here. Install them from their repositories.

| Toolkit | What this repository uses it for | Required |
|---|---|---|
| [**VidAudit**](https://github.com/KurbanIntelligenceLab/vidaudit) ([arXiv:2606.31004](https://arxiv.org/abs/2606.31004)) | The codec motion-vector feature extractor (13-d features over a 16 x 16 macroblock grid), the audited leave-one-generator-out protocol with its splits and seeds, the canonical H.264 re-encode, and the detector zoo (CLIP ViT-B/32, Ivy-xDetector) | Yes |
| [**mv-extractor**](https://github.com/KurbanIntelligenceLab/mv-extractor) | Batch extraction of per-clip `[T, H_mb, W_mb, 5]` motion-vector arrays (plus `frame_types.txt`) for the `--npy-path` input of `features/gop_features.py`. Needed only if you precompute arrays instead of decoding mp4 files directly | Optional |

## Data

We do not redistribute source clips. Bring your own:

| Dataset | Role in the paper |
|---|---|
| **GenVidBench** | The matched cell: seven generators and two real sources |
| **AIGVDBench** | Cross-dataset replication: seven generators and one real source |
| **GenVideo-Val** | A second replication |

Prepare each through VidAudit's canonical H.264 re-encode (`crf 23`, closed GOP of 16). It
normalizes the codec fingerprints that the motion-vector features read. It also writes the matched
subset CSV and the clip-level feature table that the positive control reproduces.

```bash
export DATA_DIR=/path/to/data                          # contains GenVidBench/, aigvdbench/
export VIDAUDIT_RESULTS=/path/to/vidaudit/results      # subset CSVs and feature tables
export REPO_ROOT=$PWD
```

## Reproducing the paper

Every stage writes one CSV to `$OUT`, so each stage runs as
`OUT=results/<stage>/sh_0000.csv bash scripts/<group>/<stage>.sh`. Array stages shard by clip: set
`NUM_SHARDS` and `TASK_ID` (0-based) and run one process per shard. Stages are ordered, and later
ones read earlier outputs from `results/<stage>/`.

| Paper section | Stages (`scripts/<group>/`), in order | Produces |
|---|---|---|
| Positive control | `e1_control/`: `e1_readout`; `e1_refeat`, then `e1_refeat_readout` | The published codec-MV AUC, reproduced under the audited protocol |
| Latency-accuracy frontier | `e2_latency_accuracy/`: `gopfeat_27k`, then `stream_scores`; `pixel_27k`, then `pixel_scores`; `bench_latency` | Anytime AUC(t) per system; per-chunk milliseconds and MACs |
| Compute-accuracy frontier and VLM escalation | `e3e4_compute_accuracy/`: `cascade_pixel`; `cascade_restrav`; `manifest_vlm`, then `vlm_scores`, then `vlm_analysis`; `deferral_rule` | The deferral sweep, its operating point, and pixel against VLM escalation |
| How early can we decide | `e5_earliness/`: `manifest_longform`, then `gopfeat_longform`, then `stream_scores_longform` | The length-matched anytime curve and the stopping-time FPR |
| Cross-dataset replication | `e6_cross_dataset/`: `manifest_aigvd`, then `gopfeat_aigvd`, then `stream_scores_aigvd` | The AIGVDBench replication |
| Ablations | `e7_ablations/`: `gopfeat_27k_gop{8,32}`, then `stream_scores_gop{8,32}`; `ablate_featureset`; `motionbias` | Chunk size, feature set and the motion-bias control |
| Baselines and statistics | `e8_baselines/`: `restrav_feat`, then `restrav_readout`; `vv_scores`; `significance` | ReStraV and VideoVeritas as whole-clip points; bootstrap CIs and McNemar tests on every operating point |

`common/survey_cell.sh` is a cheap read-only census of a cell. Once the stages have run, one
command recomputes every number the paper cites:

```bash
PYTHONPATH="$PWD" python -m streamdet.analysis.paper_numbers --results results
```

Figure 1 is rebuilt from [`figures/`](figures/README.md).

## Repository layout

```
streamdet/              the package; every stage runs with `python -m`
  metrics.py              streaming metrics, plus a synthetic check of Propositions 1-3 and Corollary 1
  features/               clips to per-chunk features (codec MVs, CLIP embeddings, ReStraV)
  scoring/                leave-one-generator-out readouts
  escalation/             stage-2 VLM scoring (Ivy-xDetector, VideoVeritas)
  analysis/               anytime AUC, calibration, cascade accounting, statistics, paper numbers
  data/                   cells, manifests and censuses
  bench/                  per-chunk wall-clock and MACs, codec against pixel
scripts/                one shell script per stage, grouped by paper section
figures/                Figure 1: clip spec, frame and MV extraction, rendering
tests/                  end-to-end smoke test on synthesized clips
docs/assets/            README figures
```

## Changes since the preprint

- **Clip identity.** GenVidBench reuses prompts, so one `video_id` can name clips from several
  generators (593 ids are shared across four generators). The preprint code keyed clips by
  `video_id` alone, which merged distinct generated clips. Generated clips are now keyed by
  `generator::video_id`; real clips keep their `video_id`.
- **One shared split.** The codec, pixel and ReStraV stages score one clip table with an identical
  leave-one-generator-out split (`--order-from`, `--seed 42`), so every cascade compares paired
  clips. The analysis modules that join per-clip tables apply the same keying.
- **Prefixes without evidence.** A prefix with no scorable chunk counts as no evidence, not as a
  missing value.

The corrected numbers are those in the AAAI-27 paper and its supplement. `--no-uid-generator`
restores the preprint's keying, for reproducing the preprint numbers only.

## Notes

- **Motion vectors and decoding.** The scorer runs no pixel-domain forward pass. Reading the motion
  field is a bitstream parse in principle; this implementation reads it through the decoder's
  `export_mvs` side data, which pays a full frame decode. We therefore report the parse-and-score as
  the compute the stage adds, and treat the decode as a shared cost.
- **Clips without motion.** A clip whose chunks are all low-motion can yield no scorable chunk. It
  abstains with a floor score instead of being dropped, so the evaluated population stays the
  audited cell.
- **Frame-count leakage.** The 13-d feature is pinned to a fixed number of motion frames
  (`--target-frames`). Without it, clip length leaks into the readout and inflates AUC.
- **Chunks and GOPs.** The arrival unit is a fixed 16-frame chunk. It coincides with an encoder GOP
  only under the canonical re-encode; a clip in the wild may carry a single I-frame.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{cakiroglu2027detectearly,
  title     = {Detect Early, Escalate Rarely: Anytime Detection of {AI}-Generated Video
               from the Compressed Bitstream},
  author    = {Cakiroglu, Mert Onur and Dalkilic, Mehmet M. and Kurban, Hasan},
  booktitle = {Proceedings of the {AAAI} Conference on Artificial Intelligence},
  year      = {2027}
}
```

The preprint is [arXiv:2607.19476](https://arxiv.org/abs/2607.19476):

```bibtex
@misc{cakiroglu2026detectearly,
  title         = {Detect Early, Escalate Rarely: Anytime Detection of {AI}-Generated Video
                   from the Compressed Bitstream},
  author        = {Cakiroglu, Mert Onur and Dalkilic, Mehmet M. and Kurban, Hasan},
  year          = {2026},
  eprint        = {2607.19476},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2607.19476}
}
```

## License

The code is released under the [MIT License](LICENSE), as are the two companion toolkits. The
stage-2 checkpoints keep their own licenses: CLIP ViT-B/32 (OpenAI) and Ivy-xDetector
(Qwen2.5-VL-3B base, Qwen Research License, non-commercial).

## Acknowledgements

We thank the authors of GenVidBench, AIGVDBench and GenVideo-Val for their benchmarks, and the
authors of ReStraV, VideoVeritas and Ivy-xDetector for making their code and models available.
