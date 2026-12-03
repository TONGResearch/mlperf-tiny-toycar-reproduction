# Results and their limits

The main table and plot are on the [repository front page](../README.md). Full precision, per-ID values, training/noise realizations and calibration sensitivity are in [campaign/analysis](../campaign/analysis/).

## Evaluation control

The unchanged supplied `ad01.h5` was first evaluated on 2459 recordings with zero failures. Macro AUC was 0.8643974311851671 and standardized pAUC 0.7468649647274275. Per-ID metrics matched the supplied reference-log metrics; the maximum recording-score difference was2.41885e-5. This control is separate from the three newly trained models.

## Variation and paired intervals

The report uses sampleSD across training seeds, after within-training-seed noise-metric averaging. It does not average prediction scores into an ensemble. The1,000 percentile bootstrap resamples whole recordings within each fixedID/class stratum, with shared indices across every model and perturbation.

| Condition | Mean INT8 minus FP32 AUC | Conditional95% interval |
|---|---:|---|
|Original|−0.01108|[−0.01479,−0.00724]|
|Additional20dB|+0.02495|[+0.02073,+0.02934]|
|Additional10dB|+0.00338|[−0.00047,+0.00716]|

Intervals condition on the trained models, four observed IDs and fixed perturbations. Within-ID/class exchangeability is assumed; session dependence is not modeled. These are not total uncertainty intervals over training seeds or unseen machines. The follow-up was specified after initial seed 17 observations and is exploratory.

A macro average can conceal variation: original FP32 mean AUC is about 0.7139 on ID03 and0.9478 on ID04. At 20 dB, ID01 INT8 pAUC is lower than FP32 despite the favorable macro contrast. The largest original-condition AUC range across three calibration samples within one training seed is0.0121. No best calibration sample replaces the fixed main selection.

![Calibration sensitivity](../figures/calibration_sensitivity.png)

## Host runtime measurements

| Seed | FP32 median/p95 μs | INT8 median/p95 μs |
|---|---:|---:|
|17|18.33 /19.54|7.38 /7.92|
|18|18.46 /19.54|7.42 /7.96|
|19|19.29 /20.38|7.75 /8.21|

FP32 and INT8 files contain 1067876 and 276296 bytes respectively, a file-size ratio around 3.86. The host is Apple M2, macOS 14.6.1,8 GiB RAM, one-thread TFLite with defaultXNNPACK where available and batch 1. Each variant has 200 warmups and 5000 measured `set_tensor + invoke + get_tensor` calls, including Python/copy overhead, in alternating blocks without concurrent campaign training/evaluation.

Feature extraction, external quantization/dequantization and scoring are excluded. Different dtype kernels are part of this host/runtime comparison. These measurements establish neither MCU timing nor whole-recording application latency, memory/energy savings, or successful deployment.
