# CLAUDE.md — vision-spectra

Research codebase studying **how network capacity and data complexity shape the weight
spectra of Vision Transformers**. It trains small ViTs (timm) for image classification on
synthetic geometric shapes and MedMNIST, and tracks spectral properties of the weight
matrices (Q/K/V/MLP) — spectral entropy, stable rank, a rank-decay slope (`alpha_exponent`)
and a Hill ESD tail exponent (`pl_alpha_hill`) — across a capacity × complexity grid
(six scenarios A–F). Experiments are logged to MLflow under `mlruns/` and turned into
figures/tables/stats by `vision_spectra/analysis/publication_figures.py`. Everything is
driven through the `vision-spectra` Typer CLI (`vision_spectra/cli.py`).

> **Results status:** the committed numbers under `references/figures/` were produced under
> a *previous* configuration (a degenerate 1-patch ViT; scenarios A/B silently ran at 12
> layers). Both are fixed (`patch_size=4` → a real 49-patch grid; depth is enforced). The
> committed result numbers are stale and must be regenerated before they are cited — see
> the methodology note at the top of `README.md`.

## Package map

- `vision_spectra/cli.py` — Typer entry point (`vision-spectra`). Commands: `train-cls`,
  `pretrain-mim`, `finetune`, `train-mtl`, `eval`, `download-data`, `info`, plus sub-apps
  `experiments` (loss comparison), `figures` (publication figures), `spectral` (6-scenario
  study + `run-study` capacity×complexity sweep), `synthetic`, `lora` (downstream adaptation of
  the study checkpoints).
- `vision_spectra/settings.py` — Pydantic config (single source of truth). `_StrictModel`
  base gives every config `extra="forbid"` + `validate_assignment`. Canonical `set_seed`
  and `resolve_device` live here (re-exported by `utils`).
- `vision_spectra/models/` — `vit.py` (`ViTClassifier` timm wrapper + `create_vit_classifier`),
  `mim.py` (`MIMModel`, `MIMDecoder`, MAE-style masking), `multitask.py` (`MultitaskViT`).
- `vision_spectra/losses/` — `classification.py` (CE/focal/label-smoothing/class-balanced/
  asymmetric), `reconstruction.py` (MSE/L1/SmoothL1/Huber/Cauchy/SGT/Tukey), `registry.py`
  (`get_loss`, `LOSS_REGISTRY`, `MIM_LOSS_REGISTRY`).
- `vision_spectra/metrics/` — `spectral.py` (the spectral math + `SpectralTracker`),
  `extraction.py` (weight-matrix extraction from timm models), `statistical.py` (t-tests,
  Cohen's d, CIs), `plotting.py` (CCDF/log-log/heatmap), `gradient_alignment.py` (cosine of
  the data gradient with the rank-reducing `U Vᵀ` flow) and `tail_truncation.py` (Eckart-Young
  bulk/head truncation) — **now wired into the spectral runner** (logged as `alignment/*`,
  `truncation/*`).
- `vision_spectra/training/` — `base.py` (`BaseTrainer` + the shared `build_optimizer` /
  `build_scheduler` / `warmup_factor` recipe), `classification.py`, `mim.py`, `finetune.py`,
  `multitask.py`.
- `vision_spectra/data/` — `base.py` (`get_dataset`, `BaseDataset`), `medmnist.py`,
  `synthetic.py`, `transforms.py`.
- `vision_spectra/experiments/` — `run_spectral_analysis.py` (the headline 6-scenario study +
  the `run-study` capacity×complexity sweep; `SCENARIO_CONFIGS`, `build_study_configs`,
  `build_followup_configs` / `build_study_set` (Sept-2026 controls: `--set followup`; Nov-2026 adds the
  PathMNIST steps-only cell `w192_pathlong1k`: the `w192_pathshort` 1k subsample × 2268 epochs @ bs 32 ≈ 70.3k steps; 9 Nov: `w192_synlong_wd0`, the AdamW wd-0 comparator for `w192_synlong_sgd`, and `w192_path_m5`, identical to `w192_path` as a hardware/backend control, M5 vs L4, both fp32),
  `build_optimizer_configs` (Oct-2026 optimizer-dependence cells `w192_path_sgd`, `w192_synlong_sgd`:
  SGD(0.9), weight decay 0, `--set optimizer`; `ScenarioConfig.optimizer` / `.momentum`),
  `build_updatenorm_configs` (Oct-2026 update-norm diagnostic `w192_synlong_upd` / `w192_synlong_sgd_upd`:
  one seed, `ScenarioConfig.log_update_norm` logs `update/{grad_norm,step_norm,cum_step_norm,lr}` every
  `update_log_every` optimizer steps against the global step; `--set updatenorm`),
  `build_revision_configs` (Nov-2026 journal-review controls, `--set revision`, all at ≈70k steps with the
  pinned seeds 42/142/242: `w192_{synlong,path}_{lrhalf,lrdouble}` = AdamW at 5e-5 / 2e-4,
  `w192_{synlong,path}_sgd_{lrhalf,lrdouble}` = SGD at 0.025 / 0.1, `w192_{synlong,path}_const` = AdamW with
  the rate held constant after warm-up via `ScenarioConfig.scheduler` ("cosine" | "none", logged as a run
  param), and `w192_bloodlong` / `w192_dermalong` = BloodMNIST × 378 and DermaMNIST × 645 epochs),
  `create_model_for_scenario`, `run_scenario_experiment`, `record_gradient_alignment`,
  `run_truncation_analysis`, `_run_study_parallel` (`--workers N` spawned lanes)),
  `run_lora_adaptation.py` (the `lora run` sub-app: adapts the saved `model/final.pt` checkpoints of study
  cells to a downstream MedMNIST task with a linear probe, LoRA of rank r on `attn.qkv` (fused), `attn.proj`,
  `mlp.fc1`, `mlp.fc2` of every block, or full fine-tuning; `LoRALinear`, `prepare_for_adaptation`,
  `update_statistics` = stable rank, relative norm and head-block energy enrichment of ΔW in the singular basis
  of the frozen matrix; logs `lora_{base}_{dataset}` MLflow experiments and appends to a resumable CSV; it has
  its OWN per-step warm-up + cosine AdamW loop, not `BaseTrainer`, and reports final-model val and test accuracy),
  `run_classification_experiments.py` (loss comparison), `run_synthetic_experiments.py`.
- `vision_spectra/analysis/publication_figures.py` — reads MLflow → A-F figures/tables/stats;
  `study_figures.py` — reads the `spectral_*` sweep cells → width-sweep / alignment /
  truncation figures (`figures study`, folded into `figures all`).
- `vision_spectra/utils/` — `reproducibility.py` (re-exports canonical seed/device +
  `count_parameters`), `checkpointing.py`, `logging.py`, `visualization.py`, `provenance.py`
  (`git_state`, `config_hash`, `file_sha256` for resumable runs).
- **Large-ViT study (branch `study/large-vit`, Dec 2026; Track A = public checkpoints, no
  training).** `experiments/run_checkpoint_spectra.py` is the `checkpoints` sub-app
  (`inventory` / `run` / `report`): it reads the AugReg index (84 pre-trained checkpoints per
  architecture for S/16 and B/16: 3 data-and-length cells x 28 recipes) and
  `configs/large_vit/second_tier.yaml` (other training methods, every recipe value with its
  source), extracts the six block matrices per block from `vit_jax` `.npz` or timm
  safetensors files, and logs the float64 singular values to MLflow experiments
  `checkpoints_{augreg,second_tier,control}`. `metrics/spectrum_descriptors.py` computes the
  descriptors from stored singular values; `metrics/paired.py` holds the paired statistics
  (BCa interval, exact sign-flip test, Holm, ratio bootstrap; ported from
  mgrts/skewed-sequences); `analysis/checkpoint_report.py` rebuilds every Track A table and
  figure. The analysis is frozen in `docs/PROTOCOL_LARGE_VIT.md`; the plan and the stage
  rules are in `docs/STAGE0_PLAN_LARGE_VIT.md`.
- **Large-ViT study, Track B (controlled training at 224 px; design frozen 30 Dec 2026, no
  main run yet).** The cells are `ScenarioConfig` entries of the sets `largevit` (14 cells, 74 runs:
  `s16_{path,oct}_{s,quarter,4s,lrhalf,lrdouble,sgd}`, `b16_{path,oct}_s`) and
  `largevit-pilot`, built by `build_largevit_configs` / `build_largevit_pilot_configs` in
  `run_spectral_analysis.py`. They are STEP-based (`ScenarioConfig.total_steps`,
  `warmup_steps`, `log_steps`, `timm_model`, `image_size`, `patch_size`, `precision`,
  `group`; the defaults are the 28-px study) and have their own runner,
  `experiments/run_largevit.py` = the `largevit` sub-app (`cells` / `prepare-data` / `time` /
  `run` / `truncate` / `report`): timm `vit_small_patch16_224` / `vit_base_patch16_224`
  without pre-trained weights, per-step warm-up and cosine, AdamW or SGD from
  `build_optimizer`, spectra of the 72 block matrices stored as float64 singular values at
  a fixed grid of optimiser steps, MLflow experiments `largevit_{cell}` and
  `largevit_truncation`. `data/medmnist_large.py` turns the MedMNIST+ 224-px archives into
  memory-mapped arrays (MD5 checked) and defines the batch order as a function of
  (seed, step); `data/batch_augment.py` augments whole batches on the device with
  parameters drawn from a CPU generator seeded by (seed, step);
  `metrics/split_truncation.py` is probe B5 (rank truncation per matrix family, fused QKV
  split, one SVD per matrix); `analysis/largevit_report.py` rebuilds every Track B table
  and figure. The analysis is section 8 of `docs/PROTOCOL_LARGE_VIT.md`; the steps on a
  rented GPU are in `docs/TRACK_B_RUNBOOK.md`.
- `tests/` — `test_data.py`, `test_losses.py`, `test_metrics.py`, `test_training.py`,
  `test_spectral_study.py`, `test_lora_adaptation.py`, `test_paired.py`, `test_checkpoint_spectra.py`,
  `test_checkpoint_report.py`, `test_largevit.py`, `test_split_truncation.py`,
  `test_largevit_report.py` (helpers in `largevit_helpers.py`), `test_version.py` (plain pytest, **309 tests**; get the live count with
  `poetry run pytest --collect-only -q`).

## How to run

```bash
poetry install
vision-spectra --help

vision-spectra train-cls --dataset synthetic --epochs 2 --batch-size 8 --smoke-test
vision-spectra spectral run-all --num-seeds 10        # the 6-scenario study (≥10 seeds)
vision-spectra spectral run-study --set followup --num-seeds 10 --workers 4 --device cuda  # Sept-2026 controls
vision-spectra spectral run-study --set optimizer --num-seeds 5 --workers 2 --device cuda   # Oct-2026 SGD cells
vision-spectra spectral run-study --set updatenorm --workers 2 --device mps            # ‖ΔW‖ vs ‖∇L‖ per step; the set pins seed 42 (run-study takes a set's own seed list only when every cell agrees; otherwise 10 seeds, or pass --seeds)
vision-spectra spectral run-study --set revision --workers 2 --device mps              # Nov-2026 review controls (36 runs, 65-80 min each on an M5)
vision-spectra lora run --bases w192_synlong,w192_path --datasets bloodmnist --ranks 0,1,4,16 --epochs 10 --device mps  # downstream adaptation of saved checkpoints
vision-spectra figures all                            # MLflow -> figures/tables/stats
vision-spectra checkpoints run --set control          # Gaussian reference spectra (Track A)
vision-spectra checkpoints run --set augreg           # 168 AugReg checkpoints, one at a time, resumable (about 42 GB)
vision-spectra checkpoints run --set second_tier      # the list in configs/large_vit/second_tier.yaml
vision-spectra checkpoints verify                     # local AugReg files against the bucket (size and MD5)
vision-spectra checkpoints report                     # every Track A table and figure -> references/figures/large_vit/track_a
vision-spectra largevit prepare-data                  # MedMNIST+ at 224 px: download, MD5, memory-mappable arrays (about 38 GB)
vision-spectra largevit time --steps 300              # throughput on this machine and the projected time of the main set
vision-spectra largevit run --set largevit-pilot      # six 2,000-step runs, seed 7, validation only
vision-spectra largevit run --set largevit            # the 74 runs of Track B (rented GPU; resumable, finished runs skipped)
vision-spectra largevit truncate                      # probe B5 on the final models of B1 and B6
vision-spectra largevit report                        # every Track B table and figure -> references/figures/large_vit/track_b
vision-spectra experiments run --losses cross_entropy focal   # loss comparison
```

No Makefile. Tooling is invoked directly:
`poetry run pytest` · `poetry run ruff check vision_spectra tests` ·
`poetry run ruff format vision_spectra tests` · `poetry run mypy vision_spectra` ·
`poetry run pre-commit run --all-files`.

## CRITICAL invariants (these break silently — pytest stays green)

1. **Real-ViT architecture (`patch_size=4`).** With 28px inputs, `patch16` collapses to a
   single 1×1 patch token (a non-spatial "ViT"). All experiments now pass `patch_size=4`
   (→ a 7×7 = 49-patch grid). `create_model_for_scenario` routes ALL six scenarios through
   ONE parameterized `timm.create_model(..., patch_size=PATCH_SIZE, embed_dim, depth,
   num_heads)` and asserts `len(model.blocks) == config.depth` (A/B previously ran at timm's
   default 12 layers, not the documented 6). `ModelConfig.patch_size` threads through
   `create_vit_classifier`. Do not revert to patch16 at 28px or branch the scenario builder.
2. **Spectral metrics are two DIFFERENT quantities.** `alpha_exponent` is a RANK-DECAY slope
   (OLS of `log σ_i` vs `log rank`, bulk indices 10–60 %), values ~0.2–1.0 here.
   `power_law_alpha_hill` is the ESD/Hill tail index — the Martin & Mahoney "heavy-tail α"
   (the `α∈[2,6]` band applies ONLY to it). The headline `Δα = alpha_exponent_final −
   alpha_exponent_init`; the Hill metric is surfaced alongside (`pl_alpha_hill`). Never
   relabel the rank slope as the M&M α or apply the `[2,6]` band to it. SVD is float64 on CPU;
   `aggregate_spectral_metrics` NaN-filters and uses `ddof=1`; `SpectralTracker.load`
   normalizes cumulative variance by `Σσ²` (not `(Σσ)²`).
3. **MLflow ⇄ figures contract.** Scenario experiments are named `spectral_scenario_{A–F}`.
   `publication_figures.extract_scenario_metrics` reads metric HISTORIES
   `spectral/alpha_exponent_mean`, `spectral/stable_rank_mean`, `spectral/pl_alpha_hill_mean`
   (taking step-0 = init and the last step = final, so `Δ = last − first`), plus run-level
   `final/test_accuracy` (preferred) → `final/val_accuracy` (fallback). Renaming a logged key,
   or not logging the FINAL epoch's spectral metric, silently corrupts Δα. The stats
   (`perform_statistical_tests`) are Holm-Bonferroni corrected and **descriptive at n=3**.
4. **Training contract (`BaseTrainer`).** Every `torch.load` passes `weights_only=False`
   (checkpoints embed the Pydantic config = Path/enum objects; torch ≥ 2.6 default fails).
   The one exception is the spectral runner's `model/final.pt`, a plain payload (state_dict +
   rebuild fields) that `run_lora_adaptation` loads with `weights_only=True`.
   AMP runs only when `self.use_amp` (CUDA) via `torch.amp` (scaler is `None` otherwise).
   Warmup is 0-based (callers pass `current_epoch - 1`), scales each param group off its own
   base LR, and hands off to the scheduler at `epoch >= warmup_epochs`; the optimizer /
   scheduler / warmup are defined ONCE in `build_optimizer` / `build_scheduler` /
   `warmup_factor` and reused (incl. by the spectral runner). `train()` restores the best
   checkpoint before returning, selects on a direction-aware `monitor` (loss = lower-better;
   accuracy/auroc/f1 = higher-better), and returns
   `{best_val_metric, best_epoch, best_checkpoint, best_checkpoint_uri, final_epoch,
   stopped_early, mlflow_run_id, spectral_tracker}`. `best_val_*` come from the post-train
   re-validation of the restored model.
5. **Held-out test reporting.** Runners evaluate the TEST split and report `test_*` (the
   unbiased estimate); validation is for model selection only. The spectral runner logs
   `final/test_accuracy`. Do not reintroduce best-of-K validation accuracy as the headline.
6. **Loss conventions.** Classification losses are `forward(logits, targets)`; build via
   `get_loss(loss_config, samples_per_class)`. `FocalLoss` with a SCALAR `alpha` is a global
   scale only (per-class balancing needs a tensor `alpha`). `AsymmetricLoss` is a multi-label
   sigmoid/BCE loss (it one-hots single-label targets) — NOT a clean peer of the softmax
   losses; flag any "loss → spectra" comparison that treats it as one. Reconstruction losses
   take an optional patch mask and divide by `mask.sum().clamp(min=1)`. `MIM_LOSS_REGISTRY`
   includes `huber`/`cauchy`/`tukey`; `MIMLossName` lists them.
7. **MIM / multitask / finetune.** `MIMModel`/`MultitaskViT.__init__` assert
   `image_size % patch_size == 0`; `random_masking` keeps `num_keep = max(1, min(N-1, …))`;
   both define `patchify`/`unpatchify`; the masked encoder reaches `encoder.encoder.*` timm
   internals. `FinetuneTrainer._load_pretrained` strips the MIM double-prefix
   (`encoder.encoder.X` → `encoder.X`) and skips ONLY the classification head via
   `_is_head_param` (head ≠ block `mlp.fc1/fc2`), with a `matched == 0` guard. These paths
   run via the CLI + tests but NOT in the reported 6-scenario study (which is cross-entropy
   only) — a "loss → spectra" or "MIM vs supervised" comparison is scaffolded, not yet run.
8. **Config is strict and single-source.** Every config inherits `_StrictModel`
   (`extra="forbid"` + `validate_assignment`), so a misspelled/misplaced YAML key or an
   out-of-range assignment fails fast. The CLI `--config` path overlays only flags the user
   explicitly passed, via `_passed(ctx, param)` (precedence CLI > YAML > defaults). Edit
   `settings.py`, not inline copies; `resolve_device`/`set_seed` are canonical there.
9. **Reproducibility reality.** `set_seed` seeds `random` + `numpy` + `torch` (+cuda) and
   enables `torch.use_deterministic_algorithms(warn_only=True)` on CPU/MPS too (not CUDA-
   gated). On Apple Silicon runs are not bit-reproducible — don't claim strict determinism.

10. **Checkpoint study (Track A) contract.** (a) The published state is tagged
    `published-technologies-14-888`; the study adds modules and never changes the numerics
    of `metrics/spectral.py`, of existing cells or of existing figures. (b) The descriptors in
    `spectrum_descriptors.py` repeat the definitions of `spectral.py` on stored singular
    values; `tests/test_checkpoint_spectra.py::TestDescriptorParity` holds the two together,
    so a change to one side must be made on both or not at all (the equality covers float64
    input and a tail count between 2 and the number of positive eigenvalues; outside it
    `hill_alpha_sv` returns NaN). `hill*` is the Hill tail
    index, `rank_decay_slope` is `alpha_exponent`; they stay under separate names. (c) Runs
    live in `checkpoints_*` experiments, apart from `spectral_*`, so the figure readers of
    the training study never see them. A run is skipped when a FINISHED run has the same
    `config_hash` (the hash of `CheckpointSpec.run_config()`): adding a field to
    `run_config` or bumping `EXTRACTION_VERSION` makes every checkpoint run again. (d) Only
    matrices of equal shape are compared; ViT-S and ViT-B are analysed separately; the
    relative stable rank divides by the mean stable rank of the Gaussian control of the same
    shape (seeds 20261229 to 20261238), which must be logged before `report`. (e) The 28
    AugReg recipes are matched settings, not seeds; the analysis (contrasts, ratio, variance
    shares, Holm families A1 = 8 and A2 = 48 p-values) is frozen in
    `docs/PROTOCOL_LARGE_VIT.md`, and any change to it goes under "Deviations" there with a
    date. (f) `report` prints PARTIAL, with the reasons, until every listed checkpoint has a
    finished run or is excluded, every primary contrast and sub-design has the recipes that
    remain and families A1 and A2 hold 8 and 48 p-values; nothing from a partial report is a
    result. A checkpoint is excluded only by the runner, when a block matrix of the published
    file has a non-finite entry (two ViT-S runs diverged upstream): the run stays FAILED with
    the tag `exclusion`, is not retried, and its recipe leaves the contrasts and the
    sub-design that need its cell (protocol, Deviations, second entry of 29 December 2026).
    Only listed checkpoints enter the analysis, a mean over matrices is NaN if one
    matrix has no value, and an architecture without a Gaussian control is an error.
    A download becomes a file only when its size and MD5 match the remote object. (g) No number in a table or in the text is
    typed by hand: `summary.md` is written from the same tables.

11. **Track B contract (step-based runs at 224 px).** (a) A cell with `total_steps` is run
    only by `largevit run`; `run_scenario_experiment` and `spectral run-study` refuse it,
    and no existing cell changes: every new `ScenarioConfig` field has the old behaviour as
    its default. Runs live in `largevit_*` experiments, which the readers of `spectral_*`
    and `checkpoints_*` never open. (b) Pairing is the design: within a seed every cell has
    the same initial weights outside the classifier (`create_model` builds the backbone
    with `num_classes=0` under the seed and draws the classifier from its own generator),
    the same training positions per step (`batch_positions(seed, step, ...)` over a subset
    of one common size, 89,996), the same augmentation parameters per step and the same
    device-RNG seed per step (`torch.manual_seed(step_seed(seed, step))` before every
    update). A change that makes any of these depend on the data set, on the number of
    loader workers or on whether the run was resumed breaks the paired statistics without
    failing a test of shapes. (c) A run is identified by `config_hash(run_config(...))`; a
    FINISHED run with that hash is skipped, a run tagged `exclusion=diverged` is not
    repeated, an interrupted run continues from `runs/largevit/.../resume.pt` in the same
    MLflow run (the resume file is written before anything is logged, holds the last
    validation result and the device, and a run is never continued on another kind of
    device or in another store). The readers (`latest_finished_runs`, the report, the
    probe) take a finished run for a cell only if `matches_design` rebuilds its hash from
    the present cell, so a run of an older recipe under the same name is never analysed.
    The hash covers the augmentation constants and the Adam betas and leaves out the label
    `group`. Adding a field to `run_config` or bumping `RUNNER_VERSION` makes every run
    start again. (d) The descriptors are measured on the model after the LAST step (no
    best-checkpoint selection); P2 in Track B is the relative change of the stable rank
    against step 0 of the same run, the Gaussian-control version is secondary; `hill` and
    `rank_decay_slope` stay separate names. (e) The test split is read once, by the last
    step of a run of the set `largevit` (`run_cell` derives this from `study_set`; a test
    accuracy already logged is not measured again after a stop); the pilot, `time` and
    `truncate` read training and validation data only, and labels are loaded per split on
    first use. (f) The design, contrasts, margins and the Holm families
    B-H1 (4 p-values), B-LR (8), B-OPT (4) and B-H3 (7) are section 8 of the protocol;
    `report` prints PARTIAL with its reasons until all 74 runs are finished or excluded.
    With five seeds the exact sign-flip p-value cannot be below 0.0625, so B-LR and B-OPT
    are read from their intervals. (g) Section 8 is frozen (30 Dec 2026: single
    precision, margins 0.25 / 0.03 / 1 percentage point, five seeds for B3 and B4); any
    change to a cell, a margin, a family or `LARGEVIT_PRECISION` is a dated entry under
    "Deviations" first. The `amp` path exists for CUDA only and is not used by the design.

## Dev workflow

- **ruff** (line-length 99) is the linter AND formatter; `ruff format --check` is enforced
  in CI, so run `ruff format` after edits (the `auto_format` hook does this on every saved
  `.py`). **mypy** is advisory (CI `continue-on-error`); the codebase carries many torch
  `Tensor | Module` false positives — don't chase them unless they reflect a real runtime bug.
- Tests are plain pytest (`Test<Thing>` classes, `parametrize`); they mostly assert
  shape/finiteness and use tiny models — so wrong spectral math, a broken MLflow key, or a
  reverted training contract can pass. A new source module gets a matching `test_<module>.py`.
- Datasets are 28×28 (synthetic generated on the fly; MedMNIST native); with `patch_size=4`
  the ViT tokenizes a 7×7 grid. ImageNet mean/std normalization is applied (a known caveat
  for these from-scratch medical/synthetic models).

## Repo-specific gotchas

- The 6-scenario `run_spectral_analysis.py` reports best-of-K val accuracy historically but
  now also logs `final/test_accuracy`; it trains a FIXED epoch budget (no early stopping) so
  Δα is measured at a common endpoint across scenarios — that's deliberate.
- `gradient_alignment.py` and `tail_truncation.py` are wired into `run_scenario_experiment`
  / `run-study` (logged as `alignment/*` and `truncation/*`); they are still NOT used by the
  loss/MIM experiment families. **Alignment has two probes from one SVD:** the legacy
  `cos_sim_mean` = cos(∇L, U Vᵀ) is bounded by 1/√rank and was ≈ 0 in every June-2026 cell
  (a null by construction — do not present it as a finding); the informative one is the
  subspace probe: `cos_head_mean` (>0 ⇔ the SGD step grows the top-k σ), `cos_tail_mean`
  (>0 ⇔ the step shrinks the tail = rank-reducing), `*_energy_enrichment_mean` (1 = no
  preference) and per-type `{q,k,v,proj,fc1,fc2}_cos_*`; the fused `attn.qkv` is split into
  Q/K/V to match the extraction (so `cos_sim_mean` values from runs after 2026-09-12 are not
  numerically comparable with the June-2026 store). `tail_truncation` has THREE probes: `bulk` (Eckart-Young,
  removes the SMALLEST σ — effective-rank probe), `head` by ratio (removes the LARGEST 10 %+;
  too coarse — collapses every model at its first grid point) and **head-drop** (absolute
  top-`n` σ per matrix, Q/K/V split; `truncation/headn_acc` step = n, per-group
  `headn_{qkv,proj,mlp}_acc`). `bulk` is not heavy-tail ablation; `head`/`headn` are.
- **Re-running a cell appends runs to the same MLflow experiment.** Both figure readers
  (`publication_figures.extract_scenario_metrics`, `study_figures.extract_study_cell`) keep the
  LATEST run per `params.seed` (`select_latest_run_per_seed`), so a rerun replaces, never
  double-counts. Run params now include `steps_per_epoch` / `total_steps` / `weight_decay` /
  `train_subsample`; follow-up runs log `model/final.pt` (state_dict + rebuild fields) and no
  histogram PNGs (`ScenarioConfig.log_histograms`, default off; SV JSON keeps everything).
- **Step-count confound.** PathMNIST ≈ 70k optimizer steps vs synthetic ≈ 1k; Blood/Derma sit
  between and the Hill ordering follows steps exactly, and cosine-to-zero LR forces a plateau at
  every run's end. `--set optimizer` re-runs the two 70k-step reference cells with SGD+momentum
  (weight decay 0, so `w192_path_sgd` vs `w192_path_wd0` isolates the optimizer); the probe also
  logs `alignment/grad_norm_{mean,total}` (probe batch = first VAL batch, eval mode) so a
  trajectory shows whether the loss gradient shrinks while the spectrum keeps moving. Measured at
  the final checkpoints (`references/manuscript/v2/analysis/grad_at_checkpoints.py`): on the
  synthetic 70k cells ‖∇L‖ is 3–4 orders of magnitude below init (val batch 0.0003, augmented
  train batch 0.006) while the spikes keep growing under AdamW; on PathMNIST it stays ≈ init.
  `--set followup` holds the step-matched controls (`w192_synlong`,
  `w192_pathshort` via `DatasetConfig.train_subsample`, TRAIN-only), the wd-ablation cells and
  the width-sweep rerun. Synthetic images are rendered once into a uint8 cache
  (`SyntheticImageDataset(cache=True)`, identical tensors) — the June run was data-path bound,
  not SVD bound.
- `publication_figures.py` is a single ~1.2k-line module (MLflow extraction + stats +
  plotting + LaTeX + CLI). Splitting it is desirable but deferred; when editing, keep the
  metric-key reads in `extract_scenario_metrics` in sync with what the runners log.
- Cross-scenario accuracy mixes 3-class synthetic with 9-class PathMNIST (different chance
  levels); Δα-vs-accuracy is observational/confounded by capacity — keep the language
  correlational, never causal.
- **λ_decay reverses the width ordering.** Its 10–60 % fit window reaches into the tail of a
  48-dim spectrum, so it says "narrower = steeper" while α_Hill / relative Δr_s say "wider =
  heavier / more collapsed". The A–F `delta_alpha_bar` / `statistical_tests.json` still headline
  Δλ; treat them as secondary until switched to Δα_Hill / rel Δr_s (`EXPERIMENT_PLAN_V2` §9).

## What NOT to commit

`.gitignore` excludes `data/`, `runs/`, `mlruns/*`, `*.pt`, `*.pth`, `references/`,
notebooks. Datasets/model weights/MLflow artifacts must stay out of git — the
`block_large_secret` hook additionally blocks staging anything under `data/ runs/ mlruns/`,
binary/model/dataset extensions (`.pt`/`.pth`/`.npz`/`.npy`/`.pkl`/`.ckpt`/…), secrets, and
files > 10 MB. **Never `git add -f`** these (the hook blocks it). Pre-commit enforces
`check-added-large-files` (maxkb=1000) and `detect-private-key`. The package version lives
under `[tool.poetry]` in `pyproject.toml` (poetry-core backend) and is **patch-bumped on every
`/commit-push`** (`poetry version patch`; `--minor`/`--major`/`--no-bump` override).
`vision_spectra.__version__` reads the installed metadata (`importlib.metadata`), so never
hand-edit a version literal; `tests/test_version.py` asserts pyproject ⇄ `__version__` ⇄
`vision-spectra --version` agree (run `poetry install --only-root` after a bump).

## Claude Code setup in this repo

- **Skills** (`.claude/skills/`): `/code-review` (read-only review of the working tree
  against the invariants above; delegates to the subagents below) and `/commit-push` (gated
  review → tests → pre-commit → **patch version bump on every commit** → Conventional-Commits
  commit with a `Version: OLD -> NEW` line → push to `main`; `--release` adds a `v<version>` tag).
- **Subagents** (`.claude/agents/`): `spectral-metric-reviewer`,
  `experiment-reproducibility-auditor`, `training-contract-reviewer`, `loss-correctness-reviewer`.
- **Hooks** (`.claude/settings.json` → `.claude/hooks/`): auto-format edited `.py` with ruff;
  guard against destructive git (force-push, `reset --hard`, `--no-verify`, deleting `main`,
  AND any Claude/AI commit attribution — this project never lists Claude as an author); block
  staging large/secret/artifact files; run pytest on stop when source changed. Disable any
  hook by editing `.claude/settings.json`.
