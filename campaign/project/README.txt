ToyCar anomaly detection - completed Mac-only compatibility reproduction

Status reviewed for delivery: 2026-11-29. Computation completed 2026-11-26.
Primary host: Apple M2 CPU, macOS 14.6.1, 8 GiB RAM. Windows is optional
for independent artifact/metric review and is not needed for these results.

Completed scientific scope
- Three from-scratch seeds 17, 18 and 19, each fixed at 100 epochs; no test
  checkpoint selection, early stopping or best-seed selection.
- 7000 normal source recordings: 6300 training, 700 validation. Preserve the
  reference sorted-array final-10-percent rule; validation is ID07 only.
- 2459 distinct development-test recordings, IDs01-04. Original audio SHA256
  sets are unique within and disjoint across train/validation/test partitions.
- Main same-folded-graph FP32/INT8 comparison: original plus extra20/10dB
  Gaussian noise, with three fixed noise realizations. Main calibration seed
  17202611; two additional calibration samples are original-condition INT8
  sensitivity checks. Every sample is normal training data only.
- 103278 main +14754 sensitivity =118032 final designated predictions;
  zero failed predictions. Repeated conditions do not add independent sounds.

Main results (mean over training seeds; +/- is sample SD across those seeds)
Noisy-condition metrics are first averaged over three noise seeds within each
training seed. pAUC is standardized at max_fpr=0.1. Metrics are not computed
from an ensemble of averaged scores.
original: FP32 AUC 0.86688779 +/- 0.02074041; INT8 AUC 0.85581157 +/- 0.00103890; pAUC 0.75136560 / 0.74677718
extra_awgn_20db: FP32 AUC 0.72407296 +/- 0.01366154; INT8 AUC 0.74901929 +/- 0.02189512; pAUC 0.60827505 / 0.61600121
extra_awgn_10db: FP32 AUC 0.64482724 +/- 0.01723587; INT8 AUC 0.64820672 +/- 0.03091722; pAUC 0.52366628 / 0.52946258

Uncertainty is descriptive. The 1000 paired bootstraps resample recordings
within fixed ID/class strata and share indices across every fixed model and
perturbation. Intervals condition on these models, IDs and realizations;
they are not total training-seed or unseen-machine uncertainty. Session-level
dependence is not modeled. All individual seeds and per-ID metrics remain.

Numerical and interface audit
- Provided-model control: macro AUC .8643974312 / pAUC .7468649647; each
  per-ID metric matched supplied official prediction logs. Maximum recording
  score difference was 2.41885e-5 for the identical H5 model.
- The fixed upstream Dense/BatchNorm fold omits Dense bias. Corrected formula:
  scale=gamma/sqrt(variance+epsilon), Wf=W*scale,
  bf=beta+(bias-moving_mean)*scale. Upstream source remains unchanged.
- Initial self-imposed strict FP32 elementwise checks failed and are preserved.
  The seed17 Keras-FP32 task/output check failed on3/6300 output-L2 cases;
  all recording-score limits passed. These are project engineering checks,
  not official MLPerf acceptance rules.
- Outlier diagnosis showed original Keras FP32 itself differs from FP64 and
  across batch sizes. A separately declared training-informed FP64-reference
  qualification passed for all three models on6300train+700validation each.
  Score-absolute<=1e-3, score-relative<=1e-4, output-relative-L2<=1e-5;
  FP64 folded/unfolded algebra<=1e-8. Reference change is explicit, and old
  failures were not relabeled as passes. No test inputs enter qualification.
- Initial custom nearest-even integer preprocessing differed from the native
  QUANTIZE operator on10/1756160 training-probe elements. Final runs uniformly
  use installed TFLite builtin QUANTIZE v2 without default delegates for the
  external conversion. Seed17 evaluations were repeated with suffix02; original
  suffix01 evidence is retained. Native-oracle mismatches are now zero and all
  20 unit checks passed. No model float fallback is used.
- Quantization range coverage counts features outside representable floating
  grid endpoints and actual int8 endpoint counts separately. External float
  feature/quantization preprocessing is not described as integer-only.

Environment and known deviations
Python3.12.10, TensorFlow2.16.2, tf-keras2.16.0, NumPy1.26.4,
librosa0.10.2.post1, isolated .venv. Exact direct requirements and installed
lock are in environment/. Original TF2.3 dependencies are not restored.
The thread-local legacy-Keras integer-bound seed adapter preserves RNG state
without changing installed files or global random functions.

Reference model, feature code and data are fixed. Explicit PCG64 epoch order,
one fit call per epoch with retained Adam, CPU thread settings and modern
libraries are compatibility differences. Training threads=2, evaluation=1.
Lossless compact Mel-frame storage is716800000 bytes versus3512320000 bytes
for the canonical FP32 feature cache. Every reconstructed window and controlled
fit/Adam/checkpoint-next-update equivalence was validated. Seed17 retained native
optimizer state across loader changes after epochs28/29; later seeds start with
the validated compact implementation.

Calibration differs from the reference every-fifth-vector generator:32 normal
training recordings from each of seven IDs,8 distinct windows each (224/1792), balanced
ID coverage, with validation/test excluded. Main selection stays fixed regardless
of sensitivity results. Added noise is defined by whole-recording empirical
power; no waveform clipping, peak normalization, retraining or recalibration.
Original recordings already contain environmental noise.

This is full development-set evaluation, not an official MLPerf submission,
original-stack bitwise restoration, new detector, MCU/energy, adversarial-security
or real-industrial validation. Follow-up design was specified after initial
seed17 observations and is exploratory.

Source and data restoration
upstream_tiny is pinned to4addd0fa08d216e20637637874e084895f289da4, clean sparse
checkout of anomaly_detection and evaluation/datasets. Data archive MD5/SHA256,
individual WAV SHA256, model Git blob/MD5/SHA256 and cache provenance are retained.
Code.bundle in the result package preserves local implementation history.

Audio, large caches and machine-specific .venv remain local and are excluded
from the transfer package. A selected text source snapshot is not a Git checkout;
obtain and verify actual fixed upstream HEAD when scripts enforce it. Restore
archives from data/full_training_archives.json and verify their checksums first.
Use isolated platform-appropriate dependencies and the supplied lock; never copy
the Mac .venv to Windows. Numerical loader validation must pass for the exact
helper fingerprints before full training. Completed run IDs are never reused.

Component entry points
1. build_training_cache.py: verify official archives, build/resume canonical data.
2. validate_streaming.py and validate_resident.py: fit/optimizer/resume controls.
   The training guards use their fixed validated IDs recorded in source/protocol.
3. train_full_streamed.py --run-id <new-id> --seed <seed> --resident-cache
   --compact-cache: fixed100epochs; --resume requires exact code/data/env/seed.
4. evaluate_retrained.py: accepts only completed final-epoch100 models.
5. check_retrained_conversion.py, diagnose_retrained_precision.py,
   qualify_float_scores.py, audit_high_precision.py: distinct numerical records.
6. convert_paired_diagnostic.py: same audited graph, training-only calibration.
7. evaluate_paired.py: --include-noise or --noise-only, explicit --noise-seed;
   --variants int8 supports original-condition calibration sensitivity.
8. summarize_campaign.py: frozen three-seed aggregation and conditional intervals.
9. benchmark_paired.py: warmed runtime API calls, external processing excluded.
10. build_campaign_report.py: bundled ReportLab/pypdf runtime, project plot helper.
11. review_campaign.py: portable standard-library package/metric verification.

The campaign drivers use fixed IDs for this completed campaign. They are evidence
of executed stages, not a command to overwrite existing results. For a fresh
replay, use a separate authorized workspace, restore fixed sources/data and
validation evidence, and assign new unique IDs or retain IDs only when absent.

Current canonical result locations
runs/20261125_mac-a_campaign_summary_01/      final aggregate tables and plots
runs/20261125_mac-a_full_train_s17_03/        complete seed17 training
runs/20261125_mac-a_full_train_s18_01/        complete seed18 training
runs/20261125_mac-a_full_train_s19_01/        complete seed19 training
runs/20261125_mac-a_paired_noise_s17_02/      native-interface main seed17 matrix
runs/20261125_mac-a_paired_noise_s18_01/      native-interface main seed18 matrix
runs/20261125_mac-a_paired_noise_s19_01/      native-interface main seed19 matrix
runs/20261126_mac-a_integer_runtime_oracle_01/ initial mismatch evidence
runs/20261126_mac-a_integer_runtime_oracle_02/ native-interface confirmation
Additional noise/calibration runs are indexed by campaign_index.json.

Computational work is complete. Remaining personal work: understand the methods,
review actual tool-assisted participation, confirm application information and
choose target advisors/labs. Windows review is optional, with no unverified
cross-device synchronization or Windows inference claim.
