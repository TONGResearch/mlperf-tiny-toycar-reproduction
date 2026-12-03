# STM32F407 deployment: current research phase

**Status: in progress, updated 3 December 2026.** The maintainer has moved into the board phase. Its objective is to deploy the frozen INT8 graph and establish numerical and resource evidence on the actual target. The [lab notebook](hardware-lab-notebook.md) distinguishes reported activity, verified results and planned measurements.

## Available evidence

The supplied physical photographs identify an ALIENTEK Explorer board with STM32F407ZGT6. A 20-pin debug ribbon and an external programmer are present. A label describes a 4-wire SWIM interface; that label alone does not identify the complete probe or its STM32 interface. The board revision, external-memory capacity, probe model and current computer-to-chip communication remain unverified in the public evidence.

There is no verified chip read, flashing result, MCU inference, MCU latency, RAM/Flash measurement, microphone pipeline or energy measurement in the completed campaign. Photographs of powered indicators are not evidence of successful inference. Shopping receipts and device photographs are not published.

## Milestones and acceptance evidence

1. Identify the probe from USB/device information and match its STM32 JTAG/SWD interface to the board documentation. Do not map SWIM wire colors to an STM32 SWD connection.
2. Establish a read-only chip connection, then prepare a minimal LED/serial firmware for a personally performed flashing exercise.
3. Run fixed precomputed feature windows through the frozen INT8 graph on the MCU, return outputs to the host, and assess numerical differences under a declared tolerance before a larger recording-level evaluation.
4. Measure Flash, working RAM and MCU invocation timing with clock, compiler, backend, transfer and timing boundaries recorded.
5. Evaluate embedded feature extraction and microphone acquisition separately if the research question needs a complete sensing application.

The INT8 file is 276,296 bytes; the chip's nominal 1 MiB internal Flash does not by itself establish total firmware fit. Its 192 KiB SRAM includes separate regions that must be allocated correctly. Streaming windows avoids assuming that a full recording's feature cache fits in internal RAM. External SRAM is not assumed until the actual revision and schematic are checked.

### Planned comparisons

| Stage | Comparison | Evidence required before a claim is made |
|---|---|---|
| Bring-up | Board/probe identity and host-to-chip access | Device information, board revision and a reproducible connection/flash receipt |
| Fixed-vector inference | Frozen host INT8 graph versus MCU outputs | Model hash, identical quantized inputs, backend/version, output differences and declared acceptance rule |
| Recording-level inference | Identical source recordings and aggregation | Recording hashes, window count, per-recording scores and recomputed per-ID AUC/pAUC |
| Resource measurements | Firmware Flash, memory regions and invocation time | Linker map, tensor-arena/stack measurement method, clock, compiler options, repetitions and measurement boundaries |
| Optional sensing extension | Stored audio/features versus a live microphone pipeline | Acquisition rate, preprocessing definition, buffering, application latency and a separately defined validation protocol |

An inference backend and toolchain will be recorded after a compatible build is established. No CMSIS-NN, TensorFlow Lite Micro, STM32Cube.AI or other backend is claimed as implemented here. A conversion or operator-support issue will be recorded before any model changes; any changed model becomes a separate experiment rather than silently replacing the frozen host graph.

Hardware follows a separate protocol and future run IDs; it will not retrospectively convert the existing M2 measurements into MCU results. Reference: [ST STM32F407ZG](https://www.st.com/en/microcontrollers-microprocessors/stm32f407zg.html), [ST-LINK/V2 manual](https://www.st.com/resource/en/user_manual/dm00026748-st-link-v2-in-circuit-debugger-programmer-for-stm8-and-stm32-stmicroelectronics.pdf), and [ALIENTEK documentation](https://www.openedv.com/docs/boards/stm32/zdyz_stm32f407_explorerV3.html) (revision to be confirmed).
