# Protocol: weight spectra of ViT-S and ViT-B

This file fixes the analysis before results exist. The Track A part is frozen by the commit
that adds this file, which precedes the first spectrum computed on a public checkpoint.
The Track B part (section 8) is frozen by the commit of 30 December 2026 that records the
author's decisions on its three open items; that commit precedes the pilot and every run of
the set `largevit`. Later changes are logged in the dated "Deviations" section at the end
and never made silently.

Design and sources: `docs/STAGE0_PLAN_LARGE_VIT.md`.

## 1. Hypotheses

- **H1.** For ViT-S under AdamW, two data sets trained for equal steps differ less in tail
  index and relative stable rank than one data set trained for two different step budgets.
- **H2.** Across public checkpoints, recipe variables explain more variance in spectral
  descriptors than the training data set does.
- **H3.** The number of singular directions needed for accuracy depends on the data set even
  where the spectra match.

Track A addresses H2, and H1 in observational form (Adam, not AdamW, on the AugReg grid).
H3 needs trained models with their data and is addressed by Track B only.

## 2. Descriptors

Computed in double precision from the singular values of each matrix. Six matrix families
per block: query, key, value (split from the fused matrix where it is stored fused),
attention output, and the two MLP matrices.

Primary:

- **P1, Hill tail index** (`pl_alpha_hill`): on the `k = max(5, floor(0.1 r))` largest
  squared singular values, `r` the number of singular values. Same definition as in the
  published article.
- **P2, relative stable rank**: stable rank divided by the mean stable rank of untrained
  Gaussian matrices of the same shape (section 4), minus one. The published article divides
  by the model's own initial value; public checkpoints do not come with it.

Both are reported as the model mean over all blocks and families, and per family.

Secondary, reported under their own names and never mixed with the primary ones:

- rank-decay slope (`alpha_exponent`, ranks 10 % to 60 %);
- spectral entropy divided by `log r`;
- Hill index at tail fractions 5 % and 20 %, and at fixed counts `k` = 5, 10, 19, 38.

Rules:

- Only matrices of equal shape are compared. ViT-S and ViT-B are analysed separately and no
  statement compares tail indices across the two.
- The fixed band [2, 6] from the heavy-tailed self-regularisation literature is not used to
  classify any matrix or model.
- The maximum-likelihood tail fit of the article is not part of Track A. If it is added
  later, it is recorded under Deviations.

## 3. Track A, part 1: the AugReg grid

### 3.1 Units

All pre-trained checkpoints listed in `gs://vit_models/augreg/index.csv` for the
architectures S/16 and B/16: 84 each, a balanced grid of 3 (data and length) x 7
(augmentation) x 2 (weight decay) x 2 (dropout and stochastic depth). A recipe is one
combination of augmentation, weight decay and dropout; there are 28. One checkpoint exists
per cell, so the 28 recipes are the replicates. They are matched settings, not random seeds,
and every interval below describes this grid, not a population of training runs.

### 3.2 Contrasts

For each architecture, each primary descriptor and each recipe:

- `C_data` = value(ImageNet-21k x 30 epochs) - value(ImageNet-1k x 300 epochs). About equal
  optimiser steps, different data. The two cells also differ tenfold in the number of passes
  over each image.
- `C_steps` = value(ImageNet-21k x 300 epochs) - value(ImageNet-21k x 30 epochs). Same data,
  ten times the steps.
- `C_both` = value(ImageNet-21k x 300 epochs) - value(ImageNet-1k x 300 epochs). Data and
  steps both differ; reported, not interpreted.

For each contrast: the mean paired difference over the 28 recipes, a BCa bootstrap 95 %
interval (10,000 resamples, fixed seed) and the exact two-sided sign-flip p-value.

H1 in observational form is judged by the ratio `R = |mean C_data| / |mean C_steps|`, with
a percentile bootstrap 95 % interval obtained by resampling recipes (both contrasts of a
recipe are resampled together). It is supported for a descriptor and architecture if the
upper end of the interval is below 1. The data effect is called small if the upper end is
below 0.25. The number of recipes with `|C_data| < |C_steps|` is reported alongside.

### 3.3 Variance shares for H2

Two balanced sub-designs of 56 checkpoints per architecture, main effects only:

- data sub-design: {ImageNet-1k x 300, ImageNet-21k x 30} x augmentation x weight decay x
  dropout;
- steps sub-design: {ImageNet-21k x 30, ImageNet-21k x 300} x augmentation x weight decay x
  dropout.

For each, the sum of squares of every factor and its share of the total. Augmentation,
weight decay, dropout and training length count as recipe variables; the data set counts as
data. H2 is supported on this grid for a descriptor and architecture if, in the data
sub-design, the summed sum of squares of augmentation, weight decay and dropout exceeds that
of the data set, and the sum of squares of training length in the steps sub-design exceeds
that of the data set in the data sub-design. The two conditions are reported separately.
No p-values are attached to the shares.

### 3.4 Multiplicity

- Family A1: `C_data` and `C_steps` for 2 architectures x 2 primary descriptors, model
  means. Eight p-values, Holm-corrected.
- Family A2: the same contrasts per matrix family (six families). 48 p-values, Holm-corrected, reported as
  secondary.

`C_both` and all secondary descriptors are reported with intervals and without p-values.

## 4. Untrained control

For every matrix shape analysed, ten Gaussian matrices with independent standard normal
entries (seeds 20261229 to 20261238). The control gives the value each estimator returns on
a spectrum without structure, at every tail fraction used. Tail index and relative stable
rank do not depend on the scale of the entries.

## 5. Track A, part 2: checkpoints across families

A fixed list of ViT-S and ViT-B checkpoints from other training methods, in
`configs/large_vit/second_tier.yaml`, with steps, batch size, learning rate, weight decay,
optimiser, data set, resolution and patch size, each with a source, empty where not
published. The list is committed before the spectra of these checkpoints are computed.

This part is descriptive. Data, objective and recipe are confounded across families, so
there are no tests, no intervals across checkpoints and no causal wording. The design matrix
is shown and what it cannot separate is stated.

## 6. Exclusions and stopping

- The sets are fixed: all 168 AugReg checkpoints and the committed second-tier list.
- A checkpoint is excluded only if its file cannot be obtained or read, or its block
  matrices do not have the shapes of the architecture. Every exclusion is listed with its
  reason. No checkpoint is excluded because of its spectrum.
- Nothing is added or removed after results are seen without an entry under Deviations.

## 7. Reporting

- Null and negative results are reported with the same prominence as positive ones.
- Every table and figure is rebuilt from the logged runs by one command; no number is typed
  by hand.
- The spectra are computed on CPU in double precision. Results on Apple Silicon are not
  claimed to be bit-reproducible on other hardware.

## 8. Track B: controlled training

Proposed on 30 December 2026, before any training run at 224 pixels, with three items left
open for the author: the precision, the margins and the number of seeds of B3 and B4. The
author decided them on the same day (single precision; the margins as proposed; five seeds),
and the commit that records the decisions freezes this section. Before that commit only
timing and smoke runs of at most 200 steps were made, on training and validation data. The
pilot (section 8.8) and every run of the set `largevit` come after it. The numbers of the
timing runs and of the pilot are not results.

### 8.1 Design

| Block | Cells | Steps | Optimiser, learning rate | Seeds |
| --- | --- | --- | --- | --- |
| B1 | `s16_path_s`, `s16_oct_s` | S = 70,000 | AdamW, 1e-4 | 8 |
| B2 | `s16_path_quarter`, `s16_oct_quarter` | S/4 = 17,500 | AdamW, 1e-4 | 8 |
| B2 | `s16_path_4s`, `s16_oct_4s` | 4S = 280,000 | AdamW, 1e-4 | 5 |
| B3 | `s16_{path,oct}_lrhalf`, `s16_{path,oct}_lrdouble` | S | AdamW, 5e-5 and 2e-4 | 5 |
| B4 | `s16_path_sgd`, `s16_oct_sgd` | S | SGD with momentum 0.9, 0.05 | 5 |
| B6 | `b16_path_s`, `b16_oct_s` | S | AdamW, 1e-4 | 1 |

14 cells and 74 runs. B5 is the probe of section 8.6 on the final models. The seeds are 42,
142, 242, 342, 442, 542, 642 and 742; a cell with five seeds uses the first five and a cell
with one seed uses 42. The cells are the entries of
`run_spectral_analysis.build_largevit_configs`.

- **Model.** timm `vit_small_patch16_224` (width 384, depth 12, 6 heads) and
  `vit_base_patch16_224` (width 768, depth 12, 12 heads), 224 pixels, patch 16, no
  pre-trained weights, stochastic depth 0.1, no dropout.
- **Data.** PathMNIST and OCTMNIST at 224 pixels from MedMNIST+ (Zenodo record 10519652,
  version 3.0), each file checked against the MD5 in `medmnist.INFO`. The official splits
  are used. PathMNIST has 89,996 training images and OCTMNIST 97,477; every run trains on
  89,996 images, all of PathMNIST or a subset of OCTMNIST drawn without replacement from a
  generator that depends on the seed only. Grey-scale images are repeated over three
  channels. Inputs of both data sets are scaled to [-1, 1].
- **Augmentation.** Horizontal flip, rotation within 15 degrees, a shift of up to 10 % of
  the image side on each axis (applied in the frame of the input image, before the rotation
  and the scaling), scale 0.9 to 1.1, brightness and contrast within 20 %. This is the
  family of transforms of the published article applied to the whole batch on the training
  device. It is not the same implementation, and saturation is not changed, so that one
  recipe serves colour and grey-scale images.
- **Recipe.** AdamW with betas 0.9 and 0.999, learning rate 1e-4, weight decay 0.05 on all
  parameters, linear warm-up over the first tenth of the steps, cosine decay to zero,
  gradient norm clipped at 1, batch 64, cross-entropy. The SGD cells use momentum 0.9, no
  weight decay and learning rate 0.05, with the same schedule and clipping. These are the
  values of the published article, where the warm-up was 5 of 50 epochs and the cosine ended
  at a learning rate of 1e-6 instead of zero.
- **Precision.** Single precision in every run, as in the published article (decided on
  30 December 2026). Mixed precision is not used, so no control pair in single precision is
  needed.

### 8.2 Pairing

A replicate is a seed. Within a replicate all cells have:

- the same initial weights in every layer but the classifier, which has a different size for
  the two data sets and is drawn from its own generator;
- the same positions in the training subset at every optimiser step, a function of the seed
  and the step;
- the same augmentation parameters at every step, drawn on the CPU from a generator seeded
  by the seed and the step;
- the same seed of the device generator at every step, which fixes the stochastic-depth
  draws on one device.

Cells with different budgets or learning rates share all of this and differ in the schedule
only. A run that is interrupted continues from a checkpoint with the same sequence. Runs on
MPS and CUDA are not bit-reproducible, and no claim of that kind is made.

### 8.3 What is stored

The singular values of the 72 block matrices of a model (12 blocks, six each), computed on the
CPU in double precision, at optimiser steps 0, 250, 500, 1,000 and then doubling, at 17,500,
70,000 and 280,000 where the budget reaches them, and at the last step. Validation accuracy
and loss are stored at the same steps. The grid is in optimiser steps and is the same for
every cell, so cells of different budgets can be read at equal steps.

### 8.4 Descriptors

Measured on the model after the last step. There is no selection of a best checkpoint.

- **P1**, the Hill tail index of section 2.
- **P2 for Track B**, the relative change of the stable rank: the stable rank of a matrix
  divided by its value at step 0 of the same run, minus one. This is the definition of the
  published article; the cells of a replicate share step 0. The version of section 2, with
  the Gaussian control of the same shape, is reported as secondary.

Both are model means over the 72 matrices and are also given per family. The secondary
descriptors of section 2 are reported under their own names. The tail-fraction sensitivity
(5 %, 20 %, fixed counts) is shown for the contrasts of family B-H1. Step 0 and the Gaussian
control of section 4 give the values of every estimator without training.

### 8.5 Contrasts and families

The unit is the seed. `d(data, cell)` is a descriptor of the final model.

- `C_data(b) = d(path, b) - d(oct, b)` for a budget or variant `b`.
- `C_steps = mean over the two data sets of [d(., S) - d(., S/4)]`, also given per data set.
- `C_long = mean over the two data sets of [d(., 4S) - d(., S)]`.
- `R = |mean C_data(S)| / |mean C_steps|`, with the bootstrap interval of section 3.2 over
  seeds.

Each contrast is reported as the mean paired difference with a 95 % BCa bootstrap interval
and the exact two-sided sign-flip p-value.

**H1** is supported for a descriptor if the upper end of the 95 % interval of `R` is below 1.
The data effect is called small if it is below 0.25. Separately, the two data sets are
called equivalent in relative stable rank if the 90 % interval of `C_data(S)` for P2 lies
within plus or minus 0.03. The margins 0.25 and 0.03 were fixed on 30 December 2026, before
any run of the main set.

Families, Holm-corrected each:

- **B-H1** (8 seeds): `C_data(S)` and `C_steps` for P1 and P2. Four p-values.
- **B-LR** (5 seeds): `d(., lrhalf) - d(., S)` and `d(., lrdouble) - d(., S)` for each data
  set and P1, P2. Eight p-values.
- **B-OPT** (5 seeds): `d(., sgd) - d(., S)` for each data set and P1, P2. Four p-values.
- **B-H3** (8 seeds): the required-rank contrast of section 8.6 for all matrices together
  and for each of the six families. Seven p-values; the one for all matrices is primary.

Reported with intervals and without a family: `C_long`, `C_data` at S/4, 4S, both changed
learning rates and SGD, the ratio `R` with `C_long` in the denominator, every contrast per
matrix family, and every secondary descriptor.

With five seeds the exact sign-flip test cannot return a p-value below 2/32 = 0.0625. No
contrast of B-LR or B-OPT can therefore be significant at 0.05, before or after correction;
these two families are read from their intervals, and this is stated wherever they are
shown. B3 and B4 keep five seeds (decided on 30 December 2026): eight would add 18 runs, and
B-LR, with eight p-values, could still not reach 0.05 after correction. With eight seeds the
smallest p-value is 2/256, and 0.031 after correction in a family of four.

### 8.6 Probe B5: directions needed for the accuracy

On the final models of B1 and, without tests, of B6. Every block matrix is decomposed once,
the fused attention matrix split into query, key and value. For one family at a time, and
for all families together, the matrices of every block are replaced by their best
approximation of rank `r`, for `r` in 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256 and 384
(and 512, 768 for ViT-B). Accuracy is measured on 4,000 validation images, a subset fixed in
advance (seed 20270101) and the same for every model of a data set.

The **required rank** is the smallest `r` of the grid from which the accuracy is never more
than 1 percentage point below the accuracy of the unchanged model on the same images (the
tolerance was fixed on 30 December 2026 with the other margins). The rule is one-sided: an
accuracy above that of the unchanged model counts as reached. The contrast is `log2 r(path) - log2 r(oct)` at S. The grid is
coarse, so the contrast can be zero in every seed; the exact sign-flip p-value is then 1.

**H3** concerns this contrast where the spectra match. It is reported next to `C_data(S)`:
if the data effect on the spectra is small or equivalent under section 8.5 and the interval
of the required-rank contrast excludes zero, H3 is supported. If the spectra do not match,
the contrast is reported and H3 is stated as not tested in the form in which it was posed.

Removing the `n` largest singular values (`n` = 1, 2, 4, 8) is reported as the share that
remains of the accuracy above a constant prediction (the share of the largest class among
the 4,000 images). It is descriptive: the two data sets have 9 and 4 classes and different
class balance.

### 8.7 ViT-B

One seed per data set at S. The descriptors are shown beside the ViT-S values of the same
seed. There is no test, and tail indices are not compared across the two architectures
(section 2).

### 8.8 Tuning, pilot and test split

- No hyperparameter is tuned per data set, and none is tuned on these data at all unless the
  pilot fails. The values of section 8.1 were fixed before any run at 224 pixels.
- The pilot set `largevit-pilot` uses seed 7, which is not a replicate seed, 2,000 steps
  with the full shape of the schedule, both data sets, and three recipes: ViT-S with AdamW,
  ViT-S with SGD and ViT-B with AdamW. It reads training and validation data only. It
  answers one question: does the recipe train, that is, does the loss stay finite and the
  validation accuracy after 2,000 steps exceed, on both data sets, the share of the largest
  class in the validation split (the accuracy of a constant prediction; the classes of
  OCTMNIST are not balanced).
- The pilot is run after the freeze and before a GPU is rented, on the author's laptop
  (Apple MPS, single precision). The main set runs on another kind of device, which this
  pilot does not test. The same six runs are therefore repeated on the rented machine before
  the main set. If a recipe that passed on the laptop fails there, the main set is not
  started and the outcome is an entry under Deviations.
- If a recipe fails the pilot, the learning rate of its optimiser is chosen among three
  values (AdamW: 5e-5, 1e-4, 2e-4; SGD: 0.025, 0.05, 0.1) by the mean validation accuracy
  over the two data sets after 2,000 steps. The other optimiser then gets the same search
  with the same budget, and the outcome is an entry under Deviations.
- The test split is read once per run, after the last step of a run of the main set.
  Nothing is chosen with it. The pilot, the timing runs and the probe of section 8.6 do not
  read it.

### 8.9 Exclusions and stopping

- The design is fixed at the 74 runs of section 8.1. The report can be built at any time
  and is marked partial until every run is finished or excluded; no interim result changes
  the design.
- Order of running: first B1 and the S/4 cells, then B3, B4 and B6, then the 4S cells;
  within each of the three groups replicate by replicate. If the budget ends early, the
  replicates that are complete are analysed and the missing ones are stated.
- A run is excluded only if its training loss becomes non-finite. It is recorded with the
  step, not repeated and listed in the report. A contrast uses the seeds for which every run
  it needs is finished, and each table gives that number. If more than half of the seeds of
  a cell are excluded, the contrasts of that cell are not computed and the cell is reported
  as failed.
- A run that stops for a technical reason (interruption, memory) is continued or repeated.
  This is not an exclusion. A run that stops during its last evaluation repeats that
  evaluation on the same final model; a test accuracy that is already logged is not
  measured again.
- A finished run counts for a cell only if the hash of its configuration is that of the cell
  as the frozen code defines it. All runs of the main set are made on one kind of device, a
  run is continued only on the kind of device it was started on, and the report stays
  partial if the finished runs come from more than one.
- No seed and no data set is dropped because of its result.

### 8.10 Reporting

Section 7 applies. `vision-spectra largevit report` rebuilds every table and figure of
Track B from the logged runs. The device, the precision and the code version of every run
are logged with it.

## Deviations

### 29 December 2026: clarifications after a code review, before the collection was complete

Made when 4 of the 168 AugReg checkpoints had been processed and no contrast could yet be
computed. None changes a definition in sections 2 to 4.

1. Missing cells (section 3.2, on which the text was silent). A contrast uses every recipe
   that has both of its cells; the ratio `R` uses the recipes that have all three. With the
   full collection both are the 28 recipes. If a file has to be excluded under section 6,
   the number of recipes behind each row is in the table.
2. Ties in the sign-flip test. A sign pattern counts as at least as extreme as the observed
   one within `1e-9 * sum(|d|)`. The code first used `1e-9` relative to the observed sum,
   which fails when that sum is zero (true p-value 1). The two rules agree otherwise.
3. Ratio bootstrap. A resample whose mean `C_steps` is exactly zero counts as an infinite
   ratio (it was dropped before), and the interval ends are order statistics, the upper one
   rounded up. This can only widen the interval.
4. Means over matrices. The model mean and the family means are defined only if every
   matrix has a value; a missing value is not skipped. A report is marked complete only with
   all listed checkpoints, 28 recipes in every primary contrast, 8 and 48 p-values in
   families A1 and A2 and balanced sub-designs. Runs of checkpoints outside the inventory
   are ignored and counted.
5. Second tier. OpenAI CLIP and EVA-02 were left out of the list before it was committed
   (no file in the layout the extraction reads; reasons under `not_included` in the YAML).
   Six listed checkpoints (DeiT III, DINOv2) have LayerScale: their spectra are those of the
   stored matrices, without the learned scale per channel that follows the output
   projection and the second MLP layer. This is stated wherever they are shown.

### 29 December 2026, second entry: published checkpoints with non-finite weights

Made when 74 of the 168 AugReg checkpoints had a finished run. The report had last been built
on 6 of them, so no contrast on the grid had been computed.

1. What "cannot be read" covers (section 6). Two published ViT-S files hold only NaN values:
   `S_16-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.1-sd_0.1` and
   `S_16-i1k-300ep-lr_0.001-aug_medium2-wd_0.03-do_0.0-sd_0.0`. The archives pass their
   checksums, and the AugReg index gives these two runs a final validation accuracy of 0.000
   and 0.0006 against a best of 0.368 and 0.745: training diverged and the diverged state is
   what was published. A file in which any block matrix has a non-finite entry counts as
   unreadable and its checkpoint is excluded. The rule reads the weights and nothing else;
   such a file has no spectrum. The index gives a final validation accuracy of 0.000 to one
   more checkpoint, `B_16-i21k-300ep-lr_0.001-aug_none-wd_0.03-do_0.1-sd_0.1`, which had not
   been downloaded when this was written. It is excluded only if its file fails the same
   check.
2. No replacement. The index does not offer another file for these runs, and none is
   substituted from another source.
3. Contrasts and ratio. As in item 1 of the first entry: a contrast uses the recipes that
   have both of its cells, the ratio those that have all three. The tables give the number.
4. Variance shares (section 3.3 assumed 56 checkpoints). A sub-design uses the recipes that
   have both of its cells, so the cell factor stays orthogonal to the recipe. With a recipe
   missing, augmentation, weight decay and dropout are no longer exactly balanced against
   each other; their sums of squares are computed from the level means as before, each
   without adjustment for the other two, and the between-recipe sum of squares, which does
   not depend on that balance and includes the interactions of the three, is reported
   beside them. The two conditions of H2 are evaluated as written.
5. Completeness. A report is complete when every listed checkpoint has a finished run or is
   excluded under item 1, every contrast and sub-design has the recipes that remain, and
   families A1 and A2 hold 8 and 48 p-values. This replaces the "28 recipes" and "balanced"
   conditions of item 4 of the first entry.

### 30 December 2026: the third AugReg checkpoint with non-finite weights

Recorded with the freeze of section 8; it changes no rule. The file
`B_16-i21k-300ep-lr_0.001-aug_none-wd_0.03-do_0.1-sd_0.1`, left open in item 1 of the second
entry of 29 December, was downloaded and failed the same check: all 72 block matrices hold
non-finite entries. It is excluded under that item, which makes three excluded checkpoints of
168 (two ViT-S, one ViT-B). The author accepted the three exclusions on 30 December 2026.
The downloaded AugReg files were then deleted from the laptop; their spectra are in the
store, and a file can be obtained again from the public bucket with the size and MD5 check.
