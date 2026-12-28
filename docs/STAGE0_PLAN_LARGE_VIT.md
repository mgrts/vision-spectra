# Stage 0 plan: weight spectra of ViT-S and ViT-B at realistic resolution

Status: proposal, 29 December 2026. Nothing here is frozen. The protocol
(`docs/PROTOCOL_LARGE_VIT.md`) is written in Stage 2 and committed before the main runs.
No code has been written for this study.

Repository state: branch `study/large-vit`, cut from `d52d708`. That commit carries the tags
`v0.1.7` and `published-technologies-14-888` (local, not pushed).

Every external fact below was read at its source on 28-29 December 2026; the sources are
listed in section 9. Items that could not be checked are marked `[VERIFY]`.

## 1. What the published article leaves open

The article (Technologies 2026, 14(12), 888) states its result for ViTs of width up to 384 on
28 x 28 inputs. Its sections 6.7 and 6.8 name the conditions that would weaken it. Three of
them are addressed here:

- larger widths and larger inputs (ViT-S/16 and ViT-B/16 at 224 pixels);
- the regime of large-scale pretraining (public checkpoints, Track A);
- the required-rank probe truncated the fused query/key/value matrix as one matrix, and its
  tolerance and the equivalence margins were chosen at analysis time (Track B fixes both in
  the protocol and splits the matrix).

Not addressed: a graded family of tasks, convolutional networks, learning rates outside a
fourfold range.

## 2. Literature update

Checked by identifier and title on arXiv; abstracts read; full text read only where stated.

- **Liu, "The Spectral Lifecycle of Transformer Training" (arXiv 2604.22778, April 2026).**
  Full text read. GPT-2-style language models of 30M to 285M parameters trained on one text
  corpus with one AdamW recipe for up to 10,000 steps, singular values of every matrix every
  25 or 50 steps, four seeds; plus public GPT-2 and Pythia checkpoints. Findings concern depth:
  a compression wave across layers, a depth profile of the exponent, and a difference between
  query/key and value/output matrices. Its exponent is the slope of log sigma_i against log i
  over the top 20 % of ranks. That is a rank-decay slope, the same kind of quantity as our
  `alpha_exponent` with a different window, and not the Hill tail index of the spectral
  density. The two must not be compared numerically.
  What this study adds beyond it: vision models; two data sets trained for the same number of
  steps under one recipe; the step budget and the learning rate varied with the data held
  fixed; SGD as a second optimiser; probes of what the spectrum is used for; paired seeds with
  intervals and an equivalence margin; sensitivity of the tail index to the estimator. Liu's
  design has one data set and one learning rate, so it cannot separate data from recipe.
- **Yunis et al., "Approaching Deep Learning through the Spectral Dynamics of Weights"
  (arXiv 2408.11804).** Singular-value dynamics across several architectures and tasks, with
  an effect of weight decay beyond norm control. Not cited in the published article; should
  be cited here.
- **Olsen et al., "From SGD to Spectra" (arXiv 2507.12709)** and **Lauditi et al., "Spectral
  Dynamics in Deep Networks" (arXiv 2605.07870).** Theory for singular-value dynamics under
  SGD (a matrix SDE; a mean-field treatment of bulk and outliers). Relevant to the SGD cells
  and to the spike-growth description. Abstracts only.
- **Zhang et al., "Spectral Signatures of Large Language Models" (arXiv 2607.03377).** Uses
  the shape of the spectral density as a signature of public language models. Closest prior
  work to Track A in method; language models, no recipe table. Abstract only.
- **Kapil et al., "Transformer Geometry Observatory TGO-I" (arXiv 2606.19249).** ViT-S/16 on
  ImageNet-100, spectra of representations during training. Representations, not weights.
  Abstract only.
- **Martin et al., "SETOL" (arXiv 2507.17912)**, the current theoretical statement of
  heavy-tailed self-regularisation. Abstract only `[VERIFY: whether it makes a prediction
  about training length that Track B can test]`.
- **Steiner et al., "How to train your ViT?" (arXiv 2106.10270, TMLR 05/2022).** Sections 3.3
  to 3.5 and Table 4 read. Source of the Track A checkpoints (section 3 below).
- **Doerrich et al., evaluation of MedMNIST+ across resolutions and models.** Mentioned in the
  MedMNIST readme (update of 13 May 2024). `[VERIFY: reference and numbers]`; needed as the
  accuracy baseline for ViT at 224 on these data.

## 3. Track A: public checkpoints (MacBook)

### 3.1 The AugReg collection is a designed experiment

`gs://vit_models/augreg/index.csv` is still served (15.9 MB, 51,509 rows). The code repository
is Apache-2.0 and timm tags its AugReg ports Apache-2.0. The index lists 759 pre-trained
checkpoints; the other rows are fine-tunings of them. For each of S/16 and B/16 (also Ti/16,
S/32, B/32, L/16) there are 84 pre-trained checkpoints in a balanced grid:

| Factor | Levels |
|---|---|
| Data and length | ImageNet-1k x 300 epochs; ImageNet-21k x 30 epochs; ImageNet-21k x 300 epochs |
| Augmentation | none, light0, light1, medium1, medium2, strong1, strong2 |
| Weight decay | 0.03, 0.1 |
| Dropout and stochastic depth | both 0, both 0.1 |

That is 3 x 28. Everything else is constant (paper, section 3.4): Adam with beta1 0.9 and
beta2 0.999, batch 4096, peak learning rate 0.001, linear warm-up of 10k steps, cosine decay,
gradient clipping at norm 1, weight decay decoupled and multiplied by the learning rate,
224 pixels. The authors chose 300 epochs on ImageNet-1k and 30 on ImageNet-21k to keep total
compute roughly constant (the paper gives 1.3M and 13M images). At batch 4096 that is about
94k steps for ImageNet-1k x 300 `[VERIFY: exact ImageNet-21k training-set size, to compute its
step count]`.

So the collection contains the two contrasts of H1, each on 28 matched recipes per
architecture:

- data swapped at about equal steps: ImageNet-21k x 30 against ImageNet-1k x 300;
- steps changed tenfold on the same data: ImageNet-21k x 300 against ImageNet-21k x 30.

Two sample files were checked and are served: an S/16 checkpoint of 88 MB and a B/16
checkpoint of 346 MB. The full S/16 and B/16 grids are about 7.4 GB and 29 GB.

Limits to state in the paper: one checkpoint per recipe, so the 28 pairs are recipes and not
seeds; one optimiser and one learning rate; ImageNet-1k is a subset of ImageNet-21k; the
data-swap pair differs tenfold in the number of passes over each image; natural images only.

### 3.2 Second tier: checkpoints across families

ViT-S/16 and ViT-B/16 (or /14) from timm on the Hugging Face hub, licence tags as listed
there: DeiT and DeiT III (Apache-2.0), DINO (Apache-2.0), DINOv2 (Apache-2.0), original ViT
ImageNet-21k (Apache-2.0), SAM-trained ViT-B (Apache-2.0), OpenAI CLIP and LAION-2B CLIP ViT-B
(Apache-2.0 tags), MAE ViT-B (CC BY-NC 4.0), EVA-02 (MIT). DINOv3 is under a custom licence
and is left out unless you decide otherwise.

For each: steps, batch size, learning rate, weight decay, optimiser, data set, resolution,
patch size, each with a source, empty where not published. This tier is observational. Data,
objective and recipe are confounded across families; the design matrix is shown and no causal
wording is used. Families differ in ways that touch the matrices (LayerScale in DeiT III and
DINOv2, no class head in MAE, a different activation in CLIP), which is recorded per
checkpoint.

### 3.3 Descriptors and estimator rules

- Hill tail index (`pl_alpha_hill`) and stable rank relative to an untrained control, per
  matrix family. The rank-decay slope (`alpha_exponent`) is reported only as a secondary
  column, under its own name.
- Query, key and value are split from the fused matrix before analysis.
- Only equal shapes are compared: ViT-S with ViT-S (384 x 384 and 384 x 1536), ViT-B with
  ViT-B. The untrained control has the same shapes: Gaussian matrices and the framework's own
  initialisation.
- Sensitivity to the tail fraction: 5 %, 10 %, 20 % of the rank and fixed counts, plus the
  maximum-likelihood fit used in the article.

### 3.4 Analysis for H2

On the AugReg grid, per architecture and matrix family: paired differences over the 28
recipes for the data contrast and for the step contrast, with BCa intervals, and a variance
decomposition over data-and-length, augmentation, weight decay and dropout. On the second
tier: descriptors against the recorded recipe variables, descriptive.

### 3.5 Cost on the MacBook (M5 Pro, 24 GB, 277 GB free)

About 37 GB of downloads for the two AugReg grids and about 5 GB for the second tier,
processed one file at a time; only singular values are kept. Time is dominated by the
download. The first checkpoint is timed before the rest are fetched and the projected total
is shown to you.

## 4. Track B: controlled training (rented GPU)

### 4.1 Proposed cells

ViT-S/16 at 224 pixels, patch 16, built by timm with no pretrained weights, so the block
matrices have the shapes of the public ViT-S checkpoints.

Data: **PathMNIST and OCTMNIST at 224** from MedMNIST+ (Zenodo record 10519652, version 3.0,
CC BY 4.0). Reasons: both have source images of at least 224 pixels (PathMNIST 224 uses the
source images directly; OCT sources are cropped to a short edge of 277 to 512 pixels before
resizing), and their training sets
are close in size (89,996 and 97,477), so equal steps means nearly equal passes over the data.
The article needed extra cells to control for that. TissueMNIST is excluded because its 224
version is upsampled from 32 x 32; ChestMNIST is multi-label; DermaMNIST is CC BY-NC and small.
OCTMNIST is grey-scale with a test split of 1000 images, which limits the precision of its
accuracy.

Recipe: the published one, fixed in advance and identical for both data sets (AdamW, learning
rate 1e-4, weight decay 0.05, warm-up then cosine decay, clipping at norm 1, batch 64,
stochastic depth 0.1). No tuning per data set. A short pilot on validation data checks only
that both data sets train.

Reference budget S = 70,000 steps, the step count of the published reference cells.

| ID | Cells | Runs |
|---|---|---|
| B1 | 2 data sets x S, 5 seeds | 10 |
| B2 | 2 data sets x {S/4, 4S}, 5 seeds | 20 |
| B3 | 2 data sets x {half, double learning rate} at S, 5 seeds | 20 |
| B4 | 2 data sets x SGD with momentum at S, 5 seeds | 10 |
| B5 | truncation on the final models of B1 to B4 | no training |
| B6 | ViT-B/16, 2 data sets at S, 1 seed | 2 |

Singular values are stored on one grid of optimiser steps for every cell (0, 250, 500, 1k,
2k, ... doubling, and the last step), so cells with different budgets can also be compared
at equal steps along the way.

### 4.2 Statistics, to be frozen in the protocol

- Replicates are paired by seed: the same initial block weights, the same subsample and the
  same generator for the batch order in every cell of a replicate.
- Primary descriptors: Hill tail index at a tail fraction of 10 % and relative change of the
  stable rank, model means and per matrix family.
- H1: per seed, the data effect at S (PathMNIST minus OCTMNIST) and the step effect (4S minus
  S/4 on the same data). Reported as mean paired differences with BCa 95 % intervals and
  exact sign-flip p-values, and as the ratio of the two effects. Proposed margins: the data
  effect counts as small if it is below a quarter of the step effect, and the relative stable
  ranks count as equivalent within 0.03 of the initial value. Both numbers are proposals for
  you to change before the runs.
- H3: required number of singular directions per matrix family (query, key and value
  separately) at a tolerance fixed in the protocol, and the accuracy lost when the leading
  direction of each family is removed; paired difference between data sets at S.
- Families for Holm correction: (1) H1 contrasts; (2) learning-rate contrasts; (3) optimiser
  contrasts; (4) H3 contrasts.
- With 5 seeds the smallest two-sided sign-flip p-value is 0.0625. Proposal: 8 seeds for B1
  and for the S/4 cells of B2 (smallest p 0.0078), 5 seeds elsewhere. This adds about 9 % to
  the compute.

### 4.3 What must change in the code (Stage 2, after approval)

All additive; existing cells, metrics and figures keep their numerical behaviour and the
current tests stay as they are.

- `run_spectral_analysis.py` fixes the input at 28 pixels and patch 4 as module constants,
  and logs spectra at epochs. The new set needs resolution and patch size per cell and a
  step grid. These become new optional fields with defaults equal to today's behaviour.
- A new set `largevit` in `build_study_set`, with its own builder.
- MedMNIST loader: the `size` argument of medmnist 3.0.2 (already in the lock file) and
  memory-mapped arrays; PathMNIST at 224 is 12.6 GB on disk and about 16 GB as raw uint8
  over its three splits.
- Resume and skip-if-finished keyed on a hash of the full config; git commit, dirty flag,
  data hash, device and wall time logged per run.
- A statistics module with BCa bootstrap and exact sign-flip permutation, ported from
  `skewed-sequences/skewed_sequences/stats.py` with a parity test.
- The head-drop probe already splits query, key and value; the required-rank probe does not
  and gets a split variant under a new name.
- The published runs are full precision; the runner has no mixed precision. Whether Track B
  uses it is decision 5.

## 5. Venues

Verified on the official pages:

| Venue | Paper deadline | Notes |
|---|---|---|
| ICML 2027 | 22 Jan 2027 | too early |
| UAI 2027 | 26 Feb 2027 | too early |
| ICCV 2027 | 11 Mar 2027 (enrolment 4 Mar) | needs Track B in February |
| ECML PKDD 2027, research track | 12 Mar 2027 (abstract 5 Mar) | Eindhoven, 30 Aug to 3 Sep 2027 |
| ICANN 2027 | 16 Mar 2027 | Linkoping, 24-27 Aug 2027; Springer LNCS |
| BMVC 2027 | not published | Bath, 13-16 Sep 2027; in 2026 the dates were 22 and 29 May |
| NeurIPS 2027 | not published | in 2026: abstract 4 May, paper 6 May |
| WACV 2028 | not published | for WACV 2027 round 1 closed 26 Jun 2026, round 2 on 28 Aug 2026 |
| CPAL 2028 | not published | the 2027 proceedings track is closed; closest in topic (low-dimensional structure) |

With Stages 0 and 1 only until 1 February, Track B results cannot exist before late March.
The March deadlines are therefore out unless Track B starts in January. Proposal: **BMVC 2027
as the target, NeurIPS 2027 as the more selective option with a similar date, WACV 2028
round 1 as the fallback.** All three dates are unpublished and are re-checked at the end of
Stage 1. Rankings of the venues have not been checked `[VERIFY]`. The paper reports new
experiments and cites the journal article as prior work; each venue's rule on overlap with
the journal article and the MATH4AI poster is checked before submission.

## 6. GPU cost estimate

This is an estimate from published throughput. The timing run in Stage 2 replaces it.

- Work: one reference run is 70,000 x 64 = 4.48M images. B1 to B6 amount to about 88
  reference runs of ViT-S (the 4S cells are 40 of them; ViT-B counted at 2.7 times ViT-S from
  the timm benchmark), about 394M images. With the extra seeds of section 4.2, about 95.
- Throughput: timm reports 1053 images/s for training ViT-S/16 at 224 with mixed precision
  on an RTX 3090 (PyTorch 1.12), and inference on an RTX 4090 at 1.8 times the 3090. Assumed:
  about 1900 images/s on a 4090 for the model alone, 60 % of that end to end, half again in
  full precision.
- Result with a 30 % reserve for the pilot, timing and reruns: about **130 GPU-hours with
  mixed precision, about 260 in full precision**, on one RTX 4090. At 128 pixels roughly a
  third of that.
- Price: secondary sources from August and September 2026 give 0.34 to 0.74 USD per hour for
  a rented RTX 4090 and 1.4 to 2.5 for an A100. That is **about 45 to 100 USD with mixed
  precision and 90 to 200 USD in full precision** on a 4090. Prices are checked on the
  provider's page at rental time.
- Wall time on one GPU: 5 to 11 days; two GPUs halve it.

## 7. Timeline

| Period | Work |
|---|---|
| January 2027 | Stage 1 (Track A), fitted around the dissertation and articles 1 and 2 |
| from 1 February | Stage 2: loaders, cells, tests, timing run, protocol |
| after your approval | Stage 3: runs, about one to two weeks of GPU wall time |
| April to May | Stage 4: paper for the chosen venue |

## 8. Decisions needed

1. Track A scope: both AugReg grids (S/16 and B/16, 168 checkpoints, about 37 GB of
   downloads) plus the second tier. Alternative: S/16 only first.
2. Track B data sets: PathMNIST and OCTMNIST at 224. Alternative: BloodMNIST in place of
   OCTMNIST for continuity with the article, at the cost of unequal passes over the data.
3. Resolution: 224 (same architecture as the public checkpoints). Alternative: 128 at a
   third of the cost.
4. Seeds: 8 for B1 and the S/4 cells, 5 elsewhere. Alternative: 5 everywhere, conclusions
   from intervals only.
5. Precision: full precision as in the article, or mixed precision at half the cost with
   one full-precision control pair.
6. Venue: BMVC 2027, NeurIPS 2027 or WACV 2028.
7. DINOv3 checkpoints (custom licence): include or leave out.

## 9. Sources

- Published article: `references/manuscript/technologies/published/technologies-14-00888.pdf`
- arXiv records: <https://arxiv.org/abs/2604.22778>, 2408.11804, 2507.12709, 2605.07870,
  2607.03377, 2606.19249, 2507.17912, 2106.10270
- AugReg index and checkpoints: <https://storage.googleapis.com/vit_models/augreg/index.csv> ;
  <https://github.com/google-research/vision_transformer> (README, licence)
- timm models and licence tags: <https://huggingface.co/timm>
- timm benchmarks: <https://github.com/huggingface/pytorch-image-models/tree/main/results>
  (`benchmark-train-amp-nchw-pt112-cu113-rtx3090.csv`,
  `benchmark-infer-amp-nchw-pt240-cu124-rtx3090.csv`,
  `benchmark-infer-amp-nchw-pt291-cu128-4090.csv`)
- MedMNIST+: <https://zenodo.org/records/10519652> ; <https://github.com/MedMNIST/MedMNIST>
  (README, `on_medmnist_plus.md`); split sizes from `medmnist.INFO`, version 3.0.2
- Venues: <https://icml.cc/Conferences/2027/Dates> ; <https://www.auai.org/uai2027/call_for_papers> ;
  <https://iccv.thecvf.com/Conferences/2027/Dates> ;
  <https://ecmlpkdd.org/2027/submissions-research-track/> ;
  <https://e-nns.org/icann2027/call-for-papers/> ; <https://bmvc2027.bmva.org/> ;
  <https://bmvc2026.bmva.org/calls/call-for-papers/> ; <https://neurips.cc/Conferences/2026/Dates> ;
  <https://wacv.thecvf.com/Conferences/2027/AuthorGuides> ; <https://cpal.cc/>
- GPU prices (secondary, not checked on provider pages):
  <https://www.runpod.io/gpu-cloud/pricing> ; <https://d-central.tech/cloud-gpu-pricing/> ;
  <https://www.hostinger.com/tutorials/cloud-gpu-pricing/>
