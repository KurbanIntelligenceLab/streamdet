<h1 align="center">Detect Early, Escalate Rarely</h1>

<p align="center">
  <b>Anytime detection of AI-generated video from the compressed bitstream.</b><br>
  Official code for the AAAI 2027 paper.
</p>

<p align="center">
  Mert Onur Cakiroglu<sup>1</sup> &nbsp;·&nbsp; Mehmet M. Dalkilic<sup>1</sup> &nbsp;·&nbsp; Hasan Kurban<sup>2</sup>
  <br>
  <sub><sup>1</sup>Indiana University Bloomington &nbsp;&nbsp; <sup>2</sup>Hamad Bin Khalifa University &nbsp;&nbsp;·&nbsp;&nbsp; Kurban Intelligence Lab</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.19476"><img alt="arXiv 2607.19476" src="https://img.shields.io/badge/arXiv-2607.19476-B31B1B?style=flat-square&logo=arxiv&logoColor=white"></a>
  <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-1F4E79?style=flat-square">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-0A7BBB?style=flat-square"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#get-started">Get started</a> &nbsp;·&nbsp;
  <a href="#reproduce-the-paper">Reproduce</a> &nbsp;·&nbsp;
  <a href="#faq">FAQ</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<br>

**streamdet** detects AI-generated video while it streams. Instead of decoding every frame and running
a large neural network, it reads the **codec motion vectors** that the H.264 encoder already wrote into
the compressed bitstream, scores them one group of pictures (GOP) at a time on a CPU, and stops as soon
as the evidence is strong. Only the few clips that end near the decision threshold are escalated to a
pixel model or a vision-language model (VLM) on a GPU.

<p align="center">
  <img alt="Figure 1: a generated, a real and an uncertain clip scored one GOP at a time from codec motion vectors; the generated clip is flagged at GOP 2, the real clip is cleared at stream end, and the uncertain clip is deferred to a GPU detector" src="docs/assets/teaser.png" width="60%">
</p>

<br>

<table align="center">
  <tr>
    <td align="center" width="33%"><h2>0.85</h2>AUC from the first GOP alone</td>
    <td align="center" width="33%"><h2>10<sup>5</sup>&times;</h2>less compute per GOP than a pixel model, at the same first-GOP AUC</td>
    <td align="center" width="33%"><h2>16%</h2>of clips reach a GPU, matching pixel-model accuracy at 7&times; less compute</td>
  </tr>
</table>

## How it works

1. **Read.** For each 16-frame chunk, parse the codec motion vectors and compute 13 motion and
   spectral features. No pixel-domain forward pass; about 10<sup>5</sup> multiply-accumulates per chunk.
2. **Decide.** Track the running maximum of the per-chunk scores. One threshold, set by split-conformal
   calibration on held-out real clips, raises an alarm the moment the maximum crosses it. Because the
   running maximum never decreases, this single threshold controls the false-positive rate at every
   stopping time. Recalibrating at each prefix does not.
3. **Escalate.** A clip whose maximum ends in a narrow band just below the threshold goes to a
   heavier detector: a CLIP ViT-B/32 pixel model, ReStraV, or a VLM such as Ivy-xDetector. A closed
   form maps each compute budget to one point on a compute-accuracy frontier.

## Results

Leave-one-generator-out evaluation over seven text-to-video and image-to-video generators (CogVideo,
Mora, ModelScope, MuseV, Pika, Stable Video Diffusion, VideoCrafter2) on a matched GenVidBench cell of
about 27,000 clips. Intervals are clip-level 95% bootstrap CIs.

| System | AUC, full clip | AUC, first GOP | Decision accuracy | Clips on GPU | MACs per clip |
|:---|:---:|:---:|:---:|:---:|:---:|
| Codec stage alone (CPU) | 0.61 | **0.85** | 0.68 [0.68, 0.69] | **0%** | **1.8 &times; 10<sup>6</sup>** |
| Pixel model on every chunk | 0.72 | 0.84 | 0.71 [0.71, 0.72] | 100% | 3.3 &times; 10<sup>11</sup> |
| ReStraV, offline on the whole clip | **0.94** | n/a | **0.89** [0.89, 0.90] | 100% | ~1.4 &times; 10<sup>11</sup> |
| **Codec, deferring to the pixel model** | n/a | n/a | 0.71 [0.70, 0.72] | 16% | 4.8 &times; 10<sup>10</sup> |
| **Codec, deferring to ReStraV** | n/a | n/a | 0.74 [0.73, 0.75] | 16% | 2.3 &times; 10<sup>10</sup> |

<p align="center">
  <img alt="Compute-accuracy frontier: decision accuracy against expected compute per clip for the codec stage, the codec-to-pixel cascade at several band widths, the pixel model on every chunk, ReStraV, and the codec-to-ReStraV cascade" src="docs/assets/frontier.png" width="68%">
</p>

The codec stage is most informative on the first GOP, where it matches the pixel model. ReStraV sets
the accuracy ceiling but needs the whole clip; deferring the same 16% of clips to it reaches 0.74 at
6&times; less compute than running it alone. Over six random splits the deferral gain is
+0.026 &plusmn; 0.005 and positive on every split. The results replicate on AIGVDBench and GenVideo-Val.

## Get started

```bash
git clone https://github.com/KurbanIntelligenceLab/streamdet.git && cd streamdet
conda env create -f environment.yml && conda activate streamdet
export VIDAUDIT_PATH=/path/to/vidaudit
```

[VidAudit](https://github.com/KurbanIntelligenceLab/vidaudit) supplies the motion-vector feature
extractor, the audited evaluation protocol and the detector zoo.
[mv-extractor](https://github.com/KurbanIntelligenceLab/mv-extractor) is optional, for precomputing
motion-vector arrays. A GPU is needed only for the escalation stage.

Two checks run without any data:

```bash
PYTHONPATH="$PWD" python tests/smoke_local.py      # full stage-1 pipeline on synthetic clips, ~1 min on CPU
PYTHONPATH="$PWD" python -m streamdet.metrics      # the propositions, checked by assertion
```

## Reproduce the paper

```
scripts/
  1_positive_control/    2_latency_accuracy/    3_compute_accuracy/    4_vlm_escalation/
  5_earliness/           6_cross_dataset/       7_ablations/           8_statistics/
```

Each folder is one section of the paper. Run the folders in order, and the scripts inside each folder
in numeric order. Every script writes one CSV to `$OUT`, and later scripts read earlier results from
`results/<stage>/`. Then recompute every number the paper cites:

```bash
PYTHONPATH="$PWD" python -m streamdet.analysis.paper_numbers --results results
```

We do not redistribute video. Download GenVidBench, AIGVDBench and GenVideo-Val, prepare them with
VidAudit's canonical H.264 re-encode (CRF 23, closed GOP of 16), and point `DATA_DIR` at them and
`VIDAUDIT_RESULTS` at VidAudit's results directory. Figure 1 is rebuilt from [`figures/`](figures/README.md).

## FAQ

<details>
<summary><b>Is this a deepfake detector?</b></summary>
<br>
It targets fully synthetic video, the kind produced by text-to-video and image-to-video generators
such as Sora, Veo, Kling, CogVideo or Pika. It is not designed for face swaps or lip-sync
manipulation of real footage, which face-deepfake detectors address.
</details>

<details>
<summary><b>Does it need a GPU, or to decode the video?</b></summary>
<br>
The always-on stage runs on a CPU and runs no neural network on pixels. Reading motion vectors is a
bitstream parse in principle. This implementation reads them through the decoder's
<code>export_mvs</code> side data, which pays a frame decode, so we count the parse and score as the
compute the stage adds and treat decoding as a cost the player pays anyway. A GPU is used only for
the clips that are escalated.
</details>

<details>
<summary><b>How does it compare with VLM detectors and ReStraV?</b></summary>
<br>
Large VLM detectors (Ivy-xDetector, VideoVeritas) and offline detectors (ReStraV) are more accurate
on whole clips, at 10<sup>11</sup> to 10<sup>13</sup> MACs per clip. streamdet is a front end for
them: it decides most clips early and cheaply and sends the rest to the stronger model. Deferring 16%
of clips to ReStraV reaches 0.74 accuracy at 6&times; less compute than ReStraV alone.
</details>

<details>
<summary><b>Why is the false-positive rate valid at any stopping time?</b></summary>
<br>
The detector alarms when the running maximum of its scores crosses the threshold, and a running
maximum can only grow. So the stream is flagged at some prefix exactly when its final maximum is above
the threshold, and calibrating on final maxima of real clips bounds the false-positive rate at every
prefix at once (Proposition 2). Choosing a fresh threshold for each prefix inflates it by 1.9 to
2.8&times; in our measurements.
</details>

<details>
<summary><b>What are the limitations?</b></summary>
<br>
A new source of real video needs a recalibrated threshold; a few dozen real clips from that source
restore control. The motion-vector features assume the canonical re-encode, and the 13-d feature is
pinned to a fixed number of motion frames so that clip length cannot leak into the score. A clip with
no scorable chunk abstains with a floor score rather than being dropped.
</details>

<details>
<summary><b>What changed since the preprint?</b></summary>
<br>
GenVidBench reuses prompts, so one <code>video_id</code> can name clips from several generators; the
preprint code merged them. Generated clips are now keyed by <code>generator::video_id</code>, and the
codec, pixel and ReStraV stages share one leave-one-generator-out split, so every cascade compares
paired clips. The corrected numbers are those in the AAAI paper and its supplement.
<code>--no-uid-generator</code> restores the preprint's keying.
</details>

## Citation

```bibtex
@inproceedings{cakiroglu2027detectearly,
  title     = {Detect Early, Escalate Rarely: Anytime Detection of {AI}-Generated Video
               from the Compressed Bitstream},
  author    = {Cakiroglu, Mert Onur and Dalkilic, Mehmet M. and Kurban, Hasan},
  booktitle = {Proceedings of the {AAAI} Conference on Artificial Intelligence},
  year      = {2027}
}
```

<details>
<summary>Preprint (arXiv:2607.19476)</summary>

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
</details>

## License

MIT, as are VidAudit and mv-extractor. Escalation checkpoints keep their own licenses: CLIP ViT-B/32
(OpenAI) and Ivy-xDetector (Qwen2.5-VL-3B base, Qwen Research License, non-commercial).
