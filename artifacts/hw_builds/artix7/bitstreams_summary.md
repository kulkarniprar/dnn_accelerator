| design | model | bitstream | est. FPS | est. LUT | LUT (Vivado) | FF | BRAM tiles | DSP | est. BRAM18 | WNS (ns) | power (W) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a_base | simplecnn_int8 | yes | 678 | 20,634 | 23,359 (72%) | 23,306 (36%) | 75 (100%) | 5 (4%) | 117 | +0.419 | 0.454 |
| a_ours | p88488 | yes | 1,356 | 19,733 | 20,809 (64%) | 24,435 (37%) | 62 (82%) | 5 (4%) | 110 | +0.441 | 0.419 |
| a_ours_680 | p88488 | yes | 678 | 15,858 | 15,212 (47%) | 19,707 (30%) | 61 (81%) | 5 (4%) | 85 | +0.378 | 0.385 |

Device: XC7A50T-1FTG256C (EDGE Artix-7). Vivado numbers are post-route and include the host interface (UART, image buffer, displays, ~1.7k LUT). est. = FINN analytical estimate (accelerator only, before FIFO sizing).
