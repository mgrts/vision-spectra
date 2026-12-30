# Track B runbook

How to run the controlled-training part of the large-ViT study on a rented GPU and bring
the results back. The design, the statistics and the rules are in
`docs/PROTOCOL_LARGE_VIT.md`, section 8, frozen on 30 December 2026; this file only lists
the steps. The machine runs the code of the branch as it is, at the freeze commit or later.

## Machine

- One GPU with at least 24 GB of memory. ViT-S/16 at batch 64 needs far less; ViT-B/16 is
  the larger of the two models.
- 32 GB of RAM or more, so that the 13.5 GB training array of PathMNIST stays in the page
  cache.
- 100 GB of disk: 38 GB of data (22 GB once the two archives are deleted after
  `prepare-data`), about 8 GB of final models and spectra, and working space.
- Python 3.11 and Poetry.

## Setup

```bash
git clone https://github.com/mgrts/vision-spectra.git && cd vision-spectra
git checkout study/large-vit        # the commit that freezes section 8 of the protocol
poetry install
poetry run vision-spectra largevit cells
```

The branch has to be pushed first; that is done only on request. Do not edit code on the
machine: every run logs the git commit and a dirty flag.

## Steps

```bash
# 1. Data: download from Zenodo, check the MD5, unpack to memory-mappable arrays.
poetry run vision-spectra largevit prepare-data

# 2. Throughput and the projected time of the whole set (about 10 minutes, validation only).
poetry run vision-spectra largevit time --steps 300

# 3. Pilot on this machine: six runs of 2,000 steps with seed 7 (validation only). The pilot
#    of the protocol was run on the laptop; this repeats it on the GPU (section 8.8). If a
#    recipe fails here, stop: the main set is not started.
poetry run vision-spectra largevit run --set largevit-pilot

# 4. Main set: 74 runs in the order of the protocol. Safe to stop and to start again.
nohup poetry run vision-spectra largevit run --set largevit > runs/largevit.log 2>&1 &

# 5. Probe B5 on the final models of B1 and B6 (validation images only).
poetry run vision-spectra largevit truncate
```

The frozen design is single precision. `LARGEVIT_PRECISION` stays `"fp32"`; the precision
is part of the hash of every run and is not a command-line option of `run`.

## Stopping and continuing

- A finished run is never repeated: it is recognised by the hash of its configuration.
- An interrupted run continues from `runs/largevit/<cell>/seed_<n>_<hash>/resume.pt`, written
  at every step of the spectra grid and at least every 10 minutes, in the same MLflow run.
- A run whose loss becomes non-finite is recorded as excluded and not repeated.
- `--cells` and `--seeds` restrict a call to part of the set, for example to split the work
  between two GPUs: `--seeds 42,142,242,342` on one and `--seeds 442,542,642,742` on the
  other. Two processes must not be given the same run.

## Bringing the results back

The experiments of Track B are the folders of the store whose `meta.yaml` names
`largevit_*`. Copy the store into the one on the laptop, without the default experiment:

```bash
rsync -a --exclude '/0/' --exclude '/.trash/' --exclude '/models/' <machine>:vision-spectra/mlruns/ mlruns/
```

Experiment folders have random 18-digit names, so they do not collide with those already
there. The report resolves artifacts relative to the store, so the absolute paths recorded
on the rented machine do not matter. Then, on the laptop, where the Gaussian control of
Track A is already logged:

```bash
poetry run vision-spectra largevit report
```

The final models (`model/final.pt`, 87 MB for ViT-S and 343 MB for ViT-B) are needed only
for the probe. If the probe has been run on the machine, they can be left out of the copy
with `--exclude 'final.pt'`.

## What is never done on the machine

- No hyperparameter is changed and no cell is added or removed.
- The test split is not read by anything but the last step of a run of the main set.
- No data other than the two public MedMNIST+ files is placed there.
