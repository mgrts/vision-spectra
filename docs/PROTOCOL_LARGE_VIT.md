# Protocol: weight spectra of ViT-S and ViT-B

This file fixes the analysis before results exist. The Track A part is frozen by the commit
that adds this file, which precedes the first spectrum computed on a public checkpoint.
The Track B part is a draft and is frozen in Stage 2, before the main runs. Later changes
are logged in the dated "Deviations" section at the end and never made silently.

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

## 8. Track B (draft, frozen in Stage 2)

Cells, statistics, margins and families as proposed in section 4 of
`docs/STAGE0_PLAN_LARGE_VIT.md`. Replicates are paired by seed. Hyperparameters are fixed in
advance and identical for both data sets; validation data only is used before the
configuration is frozen, and the test set is opened once after that.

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
