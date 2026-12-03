# Evidence index

| Claim or question | Published location |
|---|---|
| Mean/SD and all machine IDs | `campaign/analysis/aggregate_metrics.csv` |
| Every training/noise condition | `campaign/analysis/all_seed_condition_metrics.csv` |
| Per-training-seed values | `campaign/analysis/per_training_seed.csv` |
| Paired conditional intervals | `campaign/analysis/paired_conditional_intervals.csv` |
| Calibration samples | `campaign/analysis/calibration_sensitivity.csv` and nine conversion manifests |
| Final prediction runs | `campaign/analysis/campaign_index.json` and `campaign/results/*/predictions.csv` |
| Native integer correction | `campaign/analysis/integer_interface_revision_comparison.csv` and oracle records |
| Superseded integer evaluation | `campaign/legacy_integer_v1/` (excluded from final summaries) |
| Numerical audits and historical failures | `campaign/results/*float_gate*`, `*float_score_audit*`, `*precision*`, `*high_precision_audit*` |
| Training histories and final models | `campaign/models_and_training/` |
| Audio/source identity and split | `campaign/data_provenance/` |
| Executed code and fixed dependencies | `campaign/project/` |
| Unchanged selected upstream source | `campaign/reference_source/` |
| Public file integrity | `campaign/MANIFEST_SHA256.json` |
| Public export versus local archive | `docs/export_manifest.json` |

The portable verifier checks published contents and metrics; the result is a transfer/metric review, not independent new inference. Host-specific paths have been normalized and host logs omitted. Original raw audio, cache and native checkpoint binaries are not in this checkout. Source/public hashes disclose these changes; the local completed evidence package is not rewritten.
