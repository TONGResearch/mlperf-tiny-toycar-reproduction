# Methods and experimental protocol

## Questions

1. Can the fixed reference evaluation and normal-only training pipeline be reconstructed in a documented modern environment?
2. After numerical conversion auditing, how do paired FP32 and INT8 graphs differ on the original and additional Gaussian-noise conditions?
3. How much variation is observed across the retained training seeds, noise realizations, calibration samples and machine IDs?

The second and third questions are exploratory extensions. They do not establish a new detector or a robustness mechanism.

## Data and split

Only ToyCar from the DCASE2020 development and additional-normal-training releases is evaluated. The official archive sources and MD5/SHA256 values are in [the archive manifest](../campaign/data_provenance/full_training_archives.json). Audio is not redistributed.

| Partition | Recordings | Composition |
|---|---:|---|
| Training | 6,300 normal | IDs01–06: 1,000 each; ID07: first 300 |
| Validation | 700 normal | ID07: final 700 |
| Development test | 2,459 | IDs01–04; 1,400 normal, 1,059 anomalous |

Validation preserves the final 10% of the sorted concatenated reference feature array. Equal 196-window recording lengths make the split coincide with recording boundaries; it is not a balanced random split. Raw-audio SHA256 sets are disjoint within this partitioning. Test recordings are excluded from fitting, calibration, stopping, checkpoint and best-seed selection.

## Feature and score

```mermaid
flowchart LR
 A[16 kHz mono recording] --> B[128-bin Mel power spectrum]
 B --> C[Log energy and columns 50 to 249]
 C --> D[196 overlapping five-frame windows]
 D --> E[640-dimensional autoencoder input]
 E --> F[Reconstructed features]
 F --> G[Mean squared reconstruction error]
 G --> H[One score per recording]
```

FFT size is 1024, hop is 512 and Mel power is 2. The original epsilon, crop and feature order are retained. There are 200 cropped frames; `200 - 5 + 1 = 196` windows and `128 * 5 = 640` features per window. A recording score averages reconstruction MSE across features and windows. It is not a probability. Features of every original test recording were compared with the fixed extractor.

## Network and training

Dense widths: `640–128–128–128–128–8–128–128–128–128–640`. The first nine Dense layers have BatchNorm and ReLU; output is linear. Training uses normal-only MSE, legacy Adam, batch size 512 and final epoch 100. Each final optimizer counter is 241200. Seeds17,18,19 are all retained.

Python 3.12.10, TensorFlow 2.16.2, tf-keras 2.16.0, NumPy 1.26.4 and librosa 0.10.2.post1 are compatibility replacements, not the original TF 2.3 stack. Training uses two CPU threads, one fit call per epoch with retained Adam and explicit PCG64 epoch permutations. A thread-local legacy-Keras integer-bound adapter preserves its RNG state without modifying installed files.

Lossless compact Mel-frame storage uses716800000 bytes instead of3512320000 bytes for the logical FP32 window cache. All reconstructed windows and controlled parameter/Adam/checkpoint-next-update equivalence were checked. Seed17 retained optimizer state across loader changes after epochs28/29; seeds 18/19 started with the validated compact loader.

## Paired conversion and calibration

INT8 is compared with its paired corrected folded FP32 graph. Calibration uses32 normal training recordings from each of7 IDs and8 distinct windows per recording:224 recordings and1792 vectors. This differs from the reference every-fifth-source-vector generator and excludes held-out validation and test recordings.

The main calibration seed is 17202611. Seeds17202612 and17202613 are sensitivity checks on original-condition INT8 only, not best-calibration candidates. The same selected samples are shared across training seeds. Numeric checks and integer I/O are described in [the audit](numerical-audit.md).

## Added noise and counts

Noise seeds 20261125,20261126,20261127 and each source SHA256 initialize PCG64. Whole-recording empirical powers determine the Gaussian-noise scaling for additional20/10dB SNR. Mixing is inFP64, followed byFP32 casting and achieved-SNR measurement. There is no clipping, peak normalization, retraining or recalibration. Models share perturbed waveforms; noise strengths share direction. Silent inputs have a declared unchanged-waveform policy.

Main predictions: `3 training seeds × 2 graphs × (1 original + 2 strengths × 3 noise seeds) × 2459 = 103278`. Two additional calibration samples add `2 × 3 × 2459 = 14754`; total 118032. These reuse2459 source recordings and do not increase independent sample size.
