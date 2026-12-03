# Research brief

**MLPerf Tiny ToyCar: reproduction and embedded deployment study**  
Jiatong Li · [TONGResearch](https://github.com/TONGResearch) · Updated 3 December 2026

[Report](../reports/ToyCar_Report_EN.pdf) · [Methods](methods.md) · [Results](results.md) · [Evidence](evidence.md) · [Current hardware phase](hardware-roadmap.md)

## Motivation and questions

A small model's reported detection performance is only one part of a reproducible embedded system. Feature construction, data separation, numerical conversion and runtime interfaces also affect what is actually evaluated. This project studies those steps through the ToyCar autoencoder reference from MLPerf Tiny.

The completed host-side work addresses three questions: can the evaluation and training pipeline be reconstructed in a newer environment; do graph conversion and integer inputs preserve the intended computation; and how do paired FP32 and INT8 graphs behave under the tested noise and calibration conditions? The current extension asks whether the frozen INT8 graph can be deployed on an STM32F407 board with documented numerical agreement and measured resource use.

## Completed computational study

The upstream code is fixed at commit `4addd0fa08d216e20637637874e084895f289da4`. A pretrained-model control reproduces the supplied per-ID evaluation metrics. Three models were then trained from scratch with seeds 17, 18 and 19 for 100 fixed epochs each, using normal-only training, the reference tail split and no test-driven checkpoint selection. The newer Apple Silicon CPU environment and other compatibility differences are explicit in the [methods](methods.md).

The numerical audit found a Dense bias omission in the fixed BatchNorm-folding implementation. The project preserves the original failed checks, distinguishes a subsequent diagnostic-informed FP64-reference audit from those checks, and records a native integer-interface correction. Superseded integer results remain available and are excluded from final summaries. This audit trail is a central deliverable, alongside the trained models and results.

## Findings and interpretation

Paired deployment graphs were evaluated on **2,459 source test recordings**. Across the designated conditions, the archive contains **118,032 predictions with zero failures**. These repeated evaluations do not represent 118,032 independent recordings.

| Condition | FP32 macro AUC, mean ± SD | INT8 macro AUC, mean ± SD |
|---|---:|---:|
| Original recordings | 0.8669 ± 0.0207 | 0.8558 ± 0.0010 |
| Additional 20 dB Gaussian noise | 0.7241 ± 0.0137 | 0.7490 ± 0.0219 |
| Additional 10 dB Gaussian noise | 0.6448 ± 0.0172 | 0.6482 ± 0.0309 |

SD is the sample standard deviation over three training seeds. Noise metrics are averaged over three perturbation realizations within each training seed before this aggregation. Original recordings already contain environmental noise. The original-condition INT8 mean AUC is 0.0111 below FP32. Both deteriorate under added noise; the relative ordering under these perturbations is exploratory and does not establish a general robustness advantage from quantization.

The repository also provides standardized pAUC at `max_fpr=0.1`, per-ID values, calibration-sample sensitivity and conditional paired intervals. Three seeds provide limited coverage; the reference validation tail contains ID07 only. Only ToyCar and synthetic Gaussian perturbations are evaluated. Mac runtime call timing and model file size are not MCU latency, RAM or energy measurements.

## Current work: STM32F407 deployment

As of 3 December 2026, the maintainer reports that work is underway on the ALIENTEK Explorer STM32F407ZGT6 board. The planned sequence is probe/board identification and bring-up, frozen-model fixed-vector inference, host/MCU numerical comparison, and measured Flash/RAM and invocation time. Recording-level scoring follows once numerical agreement is established. Microphone acquisition and energy are separate possible extensions.

No chip-read, flashing, MCU inference or resource-measurement result has yet been verified in this public record. The [lab notebook](hardware-lab-notebook.md) records evidence status and the [hardware plan](hardware-roadmap.md) defines acceptance evidence. The completed host-side campaign remains frozen while the hardware study develops separately.

## Deliverables, role and reproducibility

The public artifacts include a six-page report, selected unchanged upstream source, executed scripts and requirements, three final H5 models, conversion graphs, predictions, histories, data provenance and retained failure records. A standard-library verifier checks 446 payload hashes and recomputes the final metrics. [Verification instructions](reproduction.md) distinguish artifact review, fresh model inference and a full training replay.

Jiatong Li initiated and directs the project and provides the computing and hardware resources. Codex/AI tools assisted implementation, execution, diagnostics and writing. [The contribution statement](contributions.md) separates recorded computation from individually demonstrated proficiency. This is a research reproduction and ongoing embedded extension, with no claim of a new algorithm, benchmark certification or accepted publication. Sources and license boundaries are documented in [references](references.md) and the [license scope](../LICENSE_SCOPE.md).
