# MLPerf Tiny ToyCar reproduction

**A documented compatibility reproduction, numerical conversion audit, and paired FP32/INT8 study.**

[中文导览](README.zh-CN.md) · [Technical report](reports/ToyCar_Report_EN.pdf) · [Methods](docs/methods.md) · [Reproduce and verify](docs/reproduction.md) · [Evidence index](docs/evidence.md)

This repository documents the ToyCar autoencoder reference pipeline from **MLPerf Tiny** in a modern Apple Silicon CPU environment. Three models were trained from scratch for 100 fixed epochs. Paired FP32 and INT8 deployment graphs were evaluated on 2,459 development recordings under original and additional Gaussian-noise conditions. Historical failures and subsequent numerical-reference changes are retained.

This is a **reproduction study and exploratory extension**, not a new detector, an official MLPerf submission, or a completed microcontroller deployment. Implementation, execution, diagnostics, and documentation were assisted by Codex/AI tools. See [contributions and tool use](docs/contributions.md).

## Status

| Component | Evidence status |
|---|---|
| Reference pretrained evaluation control | Completed; per-ID metrics match supplied reference logs |
| From-scratch training | Completed; seeds 17, 18, 19, 100 epochs each |
| Paired deployment-graph evaluation | Completed; 118,032 designated predictions, zero failures |
| Numerical conversion and integer-interface audits | Completed; original failed checks remain failed |
| Added-noise and calibration sensitivity | Completed; exploratory follow-up |
| STM32F407 board deployment | **Not completed**; hardware identified, no verified chip read, flash or MCU inference |
| MCU memory, latency, microphone pipeline and energy | **Not measured** |

The computational campaign completed on 26 November 2026; its report and local evidence package were reviewed on 29 November. This public snapshot was prepared on 1 December 2026. Windows preflight is not evidence of scientific inference and is not required for these results.

## Main findings

| Condition | FP32 macro AUC | INT8 macro AUC | FP32 standardized pAUC | INT8 standardized pAUC |
|---|---:|---:|---:|---:|
| Original recordings | 0.8669 ± 0.0207 | 0.8558 ± 0.0010 | 0.7514 ± 0.0090 | 0.7468 ± 0.0095 |
| Additional 20 dB Gaussian noise | 0.7241 ± 0.0137 | 0.7490 ± 0.0219 | 0.6083 ± 0.0025 | 0.6160 ± 0.0170 |
| Additional 10 dB Gaussian noise | 0.6448 ± 0.0172 | 0.6482 ± 0.0309 | 0.5237 ± 0.0113 | 0.5295 ± 0.0197 |

Values are mean ± sample SD across three training seeds. Noisy-condition metrics are averaged over three noise realizations **within each training seed** before aggregation. pAUC is standardized at `max_fpr=0.1`. Scores are not averaged into an ensemble. Original recordings already contain environmental noise.

![Paired FP32 and INT8 results with training-seed standard deviations](figures/main_results.png)

Original-condition INT8 mean AUC is 0.0111 below paired FP32. Both models degrade under added noise. The relative ordering under the tested perturbations does **not** establish a general robustness benefit or its mechanism. Full [per-ID and per-seed tables](campaign/analysis/) and [conditional paired intervals](campaign/analysis/paired_conditional_intervals.csv) accompany these summaries.

## What was reproduced and what changed

The reference is pinned to MLCommons/tiny commit `4addd0fa08d216e20637637874e084895f289da4`. The model, feature definition, normal-only learning objective, batch size and fixed epoch count are preserved. Python 3.12 / TensorFlow 2.16, CPU execution, explicit PCG64 epoch ordering, a lossless compact feature loader and calibration subsampling are documented compatibility differences. This does not restore the original TensorFlow 2.3 binary stack.

A Dense/BatchNorm bias-folding omission in the pinned snapshot was corrected separately from unchanged upstream source. Initial FP32 checks failed. A separately disclosed, training-diagnostic-informed FP64-reference audit passed without relabeling those failures. Final integer preprocessing uses the installed TFLite native QUANTIZE operator after a mismatch was found in the initial custom rounding implementation. [Read the numerical audit](docs/numerical-audit.md).

## Verify the published evidence

Python 3.9+ and its standard library are sufficient; no TensorFlow, audio download or GPU is needed for this check:

```bash
git clone https://github.com/TONGResearch/mlperf-tiny-toycar-reproduction.git
cd mlperf-tiny-toycar-reproduction
python3 campaign/verify_campaign.py --package campaign --output ../toycar-review.json
python3 -m unittest discover -s campaign/project/scripts -p test_metrics.py -v
```

Use a new receipt path on each invocation. The verifier checks published file hashes, 15 final prediction runs, all 118,032 designated predictions, per-run metrics, aggregate means/SD, training/validation/test separation, nine calibration manifests, and three final 100-epoch model records. It **does not generate new predictions**, restore audio, rerun training, or validate MCU behavior. One optional sklearn cross-check skips if sklearn is absent.

For new model inference on an official recording, see [the inference command](docs/reproduction.md#model-inference). Archived campaign scripts record the executed workflow and its historical run-ID guards; they are not a generic one-command retraining interface.

## Repository map

```text
reports/                   Six-page technical report
figures/                   Main results and calibration sensitivity
docs/                      Methods, audit, results, provenance and limitations
scripts/                   New read-only inference entry point
campaign/analysis/         Complete summary tables and run index
campaign/results/          Predictions, protocols, conversion models and audits
campaign/models_and_training/  Three final H5 models, configs and training histories
campaign/legacy_integer_v1/    Superseded results, excluded from final summaries
campaign/data_provenance/      Recording identities, archive hashes and split evidence
campaign/project/          Executed scripts and pinned compatibility requirements
campaign/reference_source/    Unmodified selected upstream code and attribution
```

Large audio archives, feature caches, local environments, native optimizer checkpoints, private coordination, shopping photos, application documents and raw host logs are excluded. Selected host paths in public metadata are normalized; [the export manifest](docs/export_manifest.json) records source/public hashes and exclusions. The original local archive is unchanged. Historical embedded hashes may refer to original records; `campaign/MANIFEST_SHA256.json` verifies the public files.

## Interpretation boundaries

- The 118,032 predictions reuse **2,459 source test recordings**; perturbations and windows do not create independent recordings.
- Validation follows the reference sorted-array tail rule and contains ID07 only; it is not a random stratified split.
- Bootstrap intervals are conditional on these trained models, fixed IDs and perturbations. Session dependence and unseen-machine uncertainty are not modeled.
- Three training, noise and calibration seeds provide limited descriptive coverage. The follow-up was specified after initial seed-17 observations and remains exploratory.
- File size and M2 runtime API-call timing are not MCU RAM, whole-recording application latency, power or energy.
- Only ToyCar is evaluated. Synthetic Gaussian perturbations do not demonstrate real industrial-domain or adversarial-security performance.

## Sources and attribution

Start with [MLPerf Tiny Benchmark](https://arxiv.org/abs/2106.07597), the [fixed reference code](https://github.com/mlcommons/tiny/tree/4addd0fa08d216e20637637874e084895f289da4/benchmark/training/anomaly_detection), and the [DCASE2020 Task 2 description](https://arxiv.org/abs/2006.05822). The dataset releases request attribution to ToyADMOS, MIMII and DCASE2020 Task 2; this repository evaluates ToyCar only. See [references](docs/references.md), [BibTeX](references.bib), [license scope](LICENSE_SCOPE.md), and [third-party notices](NOTICE.md).

To reference this project use [CITATION.cff](CITATION.cff). It identifies a software/research-artifact snapshot, not a peer-reviewed publication. No DOI or venue acceptance is claimed.
