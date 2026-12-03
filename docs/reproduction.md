# Reproduce and verify

## Artifact and metric verification

```bash
git clone https://github.com/TONGResearch/mlperf-tiny-toycar-reproduction.git
cd mlperf-tiny-toycar-reproduction
python3 campaign/verify_campaign.py --package campaign --output ../toycar-review.json
```

Python 3.9+ standard library only. Output must be a new path. The check verifies public payload hashes, all 118,032 designated predictions, recomputed per-run metrics/aggregate means/SD, recording-level split separation, calibration provenance and the three final training/model records. It does not run model inference or restore audio. The public manifest is deliberately distinct from the original local 557-file manifest; see [export provenance](export_manifest.json).

## Model inference

Create a separate Python 3.12 environment and use [the recorded direct requirements](../campaign/project/environment/requirements-mac-compat.txt). The exact original Mac installed lock is also retained; do not copy a Mac virtual environment to another operating system.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r campaign/project/environment/requirements-mac-compat.txt
.venv/bin/python scripts/infer_recording.py --audio /path/to/official/ToyCar/test/normal_id_01_00000000.wav --seed 17 --output ../toycar-one-recording.json
```

This entry point hashes the supplied recording, requires it to be one of the 2,459 official manifest entries, verifies paired model hashes against the frozen campaign index, and computes FP32/INT8 scores through the archived feature/integer implementation. It refuses to overwrite a receipt. A single-recording replay is not a new full-set AUC evaluation, cross-platform equivalence claim or MCU result. The output includes comparison with the archived original-condition recording scores.

## Restore data

Obtain only the authorized ToyCar archives from [development 3678171](https://zenodo.org/records/3678171) and [additional training 3727685](https://zenodo.org/records/3727685). Verify MD5/SHA256 from `campaign/data_provenance/full_training_archives.json` before extraction. The development test and full training manifests identify every recording and raw SHA256. The original data license is CC BY-NC-SA 4.0; cite the three requested dataset/task papers. No original audio is redistributed here.

## Full training replay

The executed implementation is in `campaign/project/scripts/`, dependencies and protocols in `campaign/project/environment/`. These archived scripts derive a workspace root from their location and contain historical validation/run-ID guards. They are **not** a generic one-command retraining API. A full replay requires an isolated separate workspace with:

1. The actual MLCommons/tiny Git checkout at `4addd0fa08d216e20637637874e084895f289da4`, under `upstream_tiny/`; selected text snapshots here do not satisfy Git HEAD checks.
2. Restored audio archives and a verified FP32 feature cache under `data/` using `build_training_cache.py`.
3. Successful fit, Adam-state and checkpoint-next-update loader checks through `validate_streaming.py` and `validate_resident.py`. Their exact guarded validation IDs and helper fingerprints are retained in the training script and saved protocols.
4. A planned set of unique run IDs that cannot overwrite archived results. The historical campaign drivers must be reviewed for their fixed dependencies/IDs before a new campaign is scheduled.
5. Normal-only batch size 512, final epoch 100 for every retained seed, the original tail-split rule, and no test selection. Recalibration, altered validation or different training order must be reported as changes.

Three final H5 models and complete histories are published. Native optimizer checkpoints and the 3.5 GB logical feature cache remain in the local evidence archive, so a mid-training checkpoint continuation is not promised from this Git checkout alone. Historical checkpoint references are retained as provenance, not a claim that every referenced binary is shipped.

The report-building script originally used a managed ReportLab runtime; rebuilding that PDF is separate from numerical metric verification. The already reviewed report is provided unchanged. The original archival protocol hashes may refer to pre-normalization metadata; public transfer hashes and source/public mappings are explicit.

## Checks

```bash
python3 -m unittest discover -s campaign/project/scripts -p test_metrics.py -v
# In the recorded ML environment, also run the paired-interface and legacy RNG checks:
.venv/bin/python -m unittest discover -s campaign/project/scripts -p 'test_*.py' -v
```

Synthetic unit fixtures test numerical/protocol behavior and are not experimental results. GitHub CI performs the standard-library artifact/metric review and metric unit checks, not training or hardware validation.
