# Hardware lab notebook

**Current phase:** STM32F407 deployment in progress.  
**Last status update:** 3 December 2026.

This notebook records what the public evidence supports. An activity reported by the maintainer is a status update, not a measured hardware result. Completed host-side experiments are indexed [separately](evidence.md).

## Milestone register

| Milestone | Status | Evidence or completion requirement |
|---|---|---|
| Target board identification | Identified from supplied physical photographs | ALIENTEK Explorer, STM32F407ZGT6; exact PCB revision still to be checked |
| Board-stage work | In progress, reported by maintainer on 3 December | Current project direction; no specific technical milestone inferred |
| Probe identification and chip access | Pending verified evidence | Probe USB identity, board/probe interface and read-only connection result |
| Minimal firmware and flashing | Pending verified evidence | Build receipt, firmware hash and observable serial/LED test |
| Frozen INT8 fixed-vector inference | Pending verified evidence | Identical input vectors, model hash, outputs, runtime/backend and numerical comparison |
| Recording-level scoring | Pending verified evidence | Recording identities, window aggregation and host/MCU scores |
| Flash, RAM and invocation timing | Pending measurement | Build/map files, memory method, clock, repetitions and timing boundaries |
| Microphone or energy experiment | Possible later extension | A separate protocol and measurement setup |

## Dated entries

### 3 December 2026 — board phase underway

The maintainer reports that the project is now in its development-board phase. Repository presentation has been updated to show this current work and its planned validation sequence. The public record does not yet contain a verified chip-read, firmware build/flash receipt, MCU inference log or measured resource result. No host-side metric is relabeled as a board measurement.

### 1 December 2026 — hardware intake

The supplied photographs show an ALIENTEK Explorer STM32F407ZGT6 board, a 20-pin ribbon and an external programmer. The SWIM wire label alone does not establish the programmer's complete model or its STM32 interface. Board revision, external-memory configuration and a current computer-to-chip connection remain unverified. Private photographs and shopping records are excluded from this public research archive.

## Record a new experiment

Use a new run identifier and preserve the following fields. Add a completed milestone only when its evidence exists.

```text
Date and run identifier:
Question and acceptance rule:
Board model and PCB revision:
Probe, interface and connection method:
Firmware commit and model SHA256:
Runtime/backend, compiler/version, build flags and MCU clock:
Input source/hash, quantization and tensor shape:
Personally performed actions:
Commands or build procedure:
Output artifact paths and checksums:
Observed output and host comparison:
Flash/RAM/timing measurement boundaries, if applicable:
Result, uncertainty and next step:
```

Keep raw evidence immutable, omit personal host paths and credentials, and describe failures as well as successful runs. The [hardware plan](hardware-roadmap.md) gives the comparison stages and evidence requirements.
