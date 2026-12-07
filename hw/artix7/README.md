# FINN on the EDGE Artix-7 (XC7A50T-1FTG256C)

The Artix-7 has no processor, so a PC talks to the FPGA over the board's USB-UART:

```
PC (artix_host.py / demo.py) --USB-UART 2 Mbaud--> uart_rx -> finn_host_if -> FINN IP (finn_design_0)
                             <-------------------- uart_tx <- result + cycle counter <-+
                                                               LEDs / 7-seg / LCD show the class
```
The neural network itself (convolutions, matrix-vector units, thresholds) is the FINN-generated IP. The files here are the glue around it and the tools to build and test it.

| Path | Runs where | What |
|---|---|---|
| `finn/build_finn_artix.py` | FINN container | applies a folding, places threshold memories, generates and stitches the FINN IP for the XC7A50T |
| `rtl/*.v` | Vivado | top level, MMCM (50 → 100 MHz), UART, host-interface FSM, LCD/7-seg/LED |
| `constraints/edge_artix7.xdc` | Vivado | EDGE Artix-7 pins (clock N11, UART D4/C4, LEDs, LCD, 7-seg) |
| `vivado/build_vivado.tcl` | Vivado 2024.2 (host) | project → bitstream + flash `.bin` + reports + `summary.json` |
| `vivado/collect_report_data.tcl` | Vivado (host) | per-layer placement, hierarchical utilisation/power, timing paths (for floorplans) |
| `vivado/program_fpga.tcl` | Vivado (host) | programs a `.bit` over JTAG |
| `host/artix_host.py` | PC | golden check, accuracy, latency, on-chip throughput |
| `host/find_input_encoding.py` | PC | recovers the image → INT8 input mapping from the golden files (writes `input_encoding.json`) |
| `host/demo.py` | PC | live demo: pick a photo, classify it on the board, show class, latency and resources |
| `host/artix7_eval.ipynb` | PC | the same tests as a notebook with plots |
| `sim/` | Icarus Verilog | pin-level testbench with a mock FINN core (`iverilog -g2012 -DSIM ...`) |

## Build (Stage 9)

`hw/stage9/build_artix.sh` runs the whole flow for the designs listed at its top (baseline `a_base`, ours `a_ours`, ours at the baseline's speed `a_ours_680`):

```bash
# FINN container (hw/finn_shell.sh), repo root
bash hw/stage9/build_artix.sh finn       # source build + FINN IP per design (~1 h each)
ESTIMATE_ONLY=1 bash hw/stage9/build_artix.sh finn   # just the fit table, minutes

# host, Vivado 2024.2 in PATH
bash hw/stage9/build_artix.sh vivado     # bitstream per design (~20-40 min each)
bash hw/stage9/build_artix.sh summary    # FINN estimate vs Vivado, all builds
```

What the FINN phase does per design:
1. An estimate build of the design's FINN-ready model for the XC7A50T (`hw/stage4b/build_dataflow.py --board Artix7-50T`) → `artifacts/hw_builds/artix7/src/<model>/`.
2. `build_finn_artix.py refold`: applies the folding (FINN SetFolding for `fps:<N>`, or a folding JSON from the DSE), then `--style auto` chooses LUT-RAM or BRAM per threshold layer so the design fits 80 % of LUTs and 90 % of BRAM, then HLS/RTL IP generation, FIFO sizing and IP stitching. If the estimate doesn't fit, it stops before the slow steps.

Output per design, `artifacts/hw_builds/artix7/<name>/`: `stitched_ip/`, `artix_io.json` (stream widths, datatypes, model, FINN estimate), `finn_ip.tcl`, `golden/`, `report/`, and after Vivado `vivado/<name>.bit`, `.bin`, `reports/`, `summary.json`.

Manual use of the FINN script (same steps, one design):
```bash
python hw/artix7/finn/build_finn_artix.py refold --style auto \
    --src artifacts/hw_builds/artix7/src/p88488 --name a_ours \
    --candidates artifacts/stage8/joint_Artix7-50T/folding/best_acc_ge_1350fps.json
python hw/artix7/finn/build_finn_artix.py diagnose artifacts/hw_builds/artix7/a_ours   # per-layer estimate
```
Several candidates can be given (fastest first); the first that fits is built. Add `--estimate-only` for the table only. If FIFO sizing fails, try `--fifo characterize` or `--fifo off`.

Vivado for one design: `vivado -mode batch -source hw/artix7/vivado/build_vivado.tcl -tclargs artifacts/hw_builds/artix7/a_ours 8`. Check **WNS ≥ 0** in `summary.json`. The build needs the per-layer IP directories FINN left in `~/finn_builds` (listed in `stitched_ip/*.tcl`), so keep that folder while you may rebuild.

## Program and test (Stage 11, on the host, not in the container)

```bash
# one-time: JTAG drivers and serial-port permission (log out/in afterwards)
sudo /tools/Xilinx/Vivado/2024.2/data/xicom/cable_drivers/lin64/install_script/install_drivers/install_drivers
sudo usermod -aG dialout $USER
pip install pyserial numpy pillow matplotlib

# program (volatile: repeat after power-off) - look for "End of startup status: HIGH"
vivado -mode batch -nojournal -nolog -source hw/artix7/vivado/program_fpga.tcl \
    -tclargs artifacts/hw_builds/artix7/a_ours/vivado/a_ours.bit

# once per build: the image -> INT8 mapping of the trained model (Normalize + input quantizer)
python3 hw/artix7/host/find_input_encoding.py artifacts/hw_builds/artix7/a_base \
    artifacts/hw_builds/artix7/a_ours artifacts/hw_builds/artix7/a_ours_680

# golden check, accuracy, latency, throughput
python3 hw/artix7/host/artix_host.py --build artifacts/hw_builds/artix7/a_ours --port /dev/ttyUSB1 --n 10000

# live demo (photos or random CIFAR-10 test images)
python3 hw/artix7/host/demo.py --build artifacts/hw_builds/artix7/a_ours --port /dev/ttyUSB1 --cifar 10
```

`--build` only tells the PC which design's settings and golden files to use: program the matching bitstream first. `demo.py` warns if the board's cycle count doesn't match the build.

Measured (first 1,000 test images, 100 MHz):

| Design | Model (conv1…fc bits) | Throughput | Latency | Accuracy | Bit-exact vs FINN |
|---|---|---|---|---|---|
| a_base | p88888 (`simplecnn_int8`) | 678.1 FPS | 1.91 ms | 76.6 % | yes |
| a_ours | p88488 (conv3 INT4) | 1,356.2 FPS | 0.99 ms | 75.4 % | yes |
| a_ours_680 | p88488 (conv3 INT4) | 678.1 FPS | 1.95 ms | 75.4 % | yes |

To make a design boot from flash: Hardware Manager → Add Configuration Memory Device (s25fl064l, or s25fl128l on early boards) → program `<name>.bin`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `There is no current hw_target` | Vivado ran inside the FINN container, which can't see USB. Run it on the host. |
| `no board answered on /dev/ttyUSB1 (got 0 bytes)` | FPGA not programmed (no blinking LED) or the port is held by another program (`fuser -v /dev/ttyUSB1`). Program again, press the centre button (reset). |
| `/dev/ttyUSB0` missing | Normal while Vivado's hw_server holds the JTAG channel; the UART is `/dev/ttyUSB1`. |
| Same results for two designs | The board still runs the previous bitstream; program the new one. |
| Accuracy several points low | `input_encoding.json` missing: run `find_input_encoding.py`. |
| `golden: FAIL` but accuracy normal | The golden output in the build is from a different model version. Compare against FINN's model directly: run the build's `step_streamline.onnx` on `golden/golden_input.npy` in the FINN container. |

## Notes
- **Throughput** is measured on chip: the FPGA replays the stored image N times back to back and counts cycles, so the UART doesn't affect it. **Accuracy** runs over the UART at about 31 img/s, about 5-6 min for 10k images.
- The FT2232H has two channels: A for JTAG, B for the UART (`/dev/ttyUSB1`). `--port auto` tries all.
- **Power:** the board has no current sensors. Use Vivado's estimate (`summary.json`) or a USB power meter.
- On the board: the centre button is reset. led[9:0] show the class one-hot, led[15] is a heartbeat, led[14] means the MMCM is locked, led[13] means busy. The 7-seg shows `C  n`, the LCD the class name.
