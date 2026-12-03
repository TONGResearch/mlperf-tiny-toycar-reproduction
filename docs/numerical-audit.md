# Numerical conversion and integer-interface audit

## Dense and BatchNorm folding

The pinned upstream conversion reads Dense bias but omits it from folded bias. The unchanged upstream file is retained separately. With `s = gamma / sqrt(moving_variance + epsilon)`, the corrected parameters are:

```text
W_fold = W * s
b_fold = beta + (dense_bias - moving_mean) * s
```

The omission produced output errors around6.14 on seed 17 normal-training probes. The main quantization contrast is therefore INT8 versus the paired corrected FP32 graph; the entire original-Keras-to-INT8 difference is not attributed to quantization.

## Historical failures and changed reference

The initial self-imposed elementwise FP32 comparison (`atol=1e-4`, `rtol=1e-5`) failed. A later Keras-FP32-reference task/output check also retained failures; seed 17 had3/6300 training recordings over the output-relative-L2 limit while all score limits passed. These are project engineering checks, not official MLPerf acceptance criteria.

Training-side diagnosis found finite-precision and operation-order differences in original Keras FP32, including changes with batch size. A separately disclosed, training-diagnostic-informed audit then used the original architecture inFP64 on the exact trainedFP32 weights and inputs. It kept the task/output limits: absolute score error≤1e-3, relative score error≤1e-4, relative outputL2≤1e-5; folded/unfoldedFP64 algebra had to agree within1e-8.

| Training seed | New FP64-reference audit | Worst relative outputL2 | Worst absolute score error |
|---|---|---:|---:|
|17|Pass|7.98e-6|3.72e-5|
|18|Pass|5.65e-6|2.45e-5|
|19|Pass|8.10e-6|2.57e-5|

Each row covers6300 training plus700 held-out normal validation recordings. Test inputs do not enter qualification. This changed reference is **not a retroactive pass** of the original checks. The report discloses timing and motivation; all distinct audit records remain in `campaign/results/`.

## Integer preprocessing correction

The initial custom float64 nearest-even rounding differed from installed TFLite native QUANTIZE on10 of1756160 training-probe elements, by one integer unit. Final evaluation uses native built-in QUANTIZEv2 without default delegates for external conversion. Affected seed 17 evaluations were repeated under distinct suffix02 run IDs. The original suffix01 records remain in `campaign/legacy_integer_v1/` and are excluded from final aggregation.

Both model interfaces areint8, and the deployment graph has no float fallback. Output uses its own scale/zero_point for dequantization before MSE against original floating features. Coverage outside representable floating grid endpoints and actual integer endpoint counts are reported separately. External audio features and input conversion operate on floating data; the whole application is not described as integer-only.

See `campaign/analysis/integer_interface_revision_comparison.csv`, the archived `paired_core.py`, native oracle records in `campaign/results/`, and report page3. No historical failure is silently dropped or turned into a zero score.
