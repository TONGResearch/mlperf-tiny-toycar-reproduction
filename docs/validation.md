# Publication validation

Local review on 1 December 2026:

- Public payload manifest: 446 files verified.
- Final prediction runs: 15; designated predictions: 118,032.
- Per-run metric maximum absolute difference: 0.0.
- Aggregate mean/SD maximum absolute difference: 2.22e-16.
- Calibration manifests: nine; final 100-epoch model records: three.
- Raw-audio cross-split hash overlap: zero.
- Archived metric, legacy RNG, noise and integer-interface tests: 20 passed.
- New one-recording inference entry point: FP32 and INT8 scores each match the archived original-condition score exactly in the recorded compatibility environment.
- Public-file scan found no home-directory paths, local account name, private account email, WeChat cache identifiers or shopping photos. Markdown links resolve locally. No file exceeds 50 MiB.

[Artifact review receipt](artifact_verification.json) and [single-recording replay receipt](one_recording_replay.json) are supplied. These publication checks do not rerun training, establish cross-platform equivalence or validate a microcontroller. The public workflow performs artifact/metric verification and metric tests; its eventual result is separate from these local checks.

## Research presentation update — 3 December 2026

The English and Chinese entry points, research brief, workflow diagram and hardware lab notebook now distinguish the completed computational campaign from the current STM32F407 phase. This update changes presentation and current activity reporting; it adds no new host metrics or verified board results. The frozen campaign and the original technical report are unchanged.

The [3 December artifact verification receipt](publication-verification-2026-12-03.json) passed with all 446 payload files and 118,032 predictions checked. All 20 archived tests passed again in the recorded ML environment. Local Markdown links resolved and the workflow SVG parsed successfully. These checks do not verify the board.
