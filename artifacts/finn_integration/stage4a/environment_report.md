# Stage 4A Environment Report

Date: 2026-11-19
Host: manohara@Victus (native Ubuntu). Container: manohara@finn_dev_manohara.
Scope: read-only verification. No packages were installed or upgraded.

## 1. FINN
| Item | Value |
|---|---|
| FINN version (git describe --tags --always) | v1.0.0-alpha |
| FINN commit (git rev-parse HEAD) | 38c42bf95abbdad493db0b0f5053060074698908 |
| Repo location | /home/manohara/accelerator/finn |

## 2. Docker image
| Item | Value |
|---|---|
| Image:tag | xilinx/finn:v1.0.0-alpha.xrt_202420.2.18.179_22.04-amd64-xrt |
| Image ID | e104f52ae3d3 |
| Size | 16.4 GB (5.74 GB content) |
| Contents (from tag) | XRT 2.18.179, Ubuntu 22.04, amd64 |

## 3. Python and libraries (inside container)
| Package | Version |
|---|---|
| Python | 3.10.12 |
| ONNX | 1.17.0 |
| QONNX | 0.4.0.post1.dev280+gf5c9819.d20261119 |
| Brevitas | 0.12.2.dev51+gaad4d5a2 |
| finn-base | not installed (not required by this FINN version; QONNX is used instead) |

Import check: `import finn, qonnx, onnx, brevitas` succeeded.

## 4. Xilinx tools
- Vivado / Vitis HLS / Vitis: **not accessible**.
- FINN_XILINX_PATH and FINN_XILINX_VERSION are empty; `vivado`, `vitis_hls`, `vitis`
  not found on PATH.
- The image bundles XRT (runtime) only; this does not provide Vivado/Vitis.
- Not required for Stage 4A. Blocks HLS synthesis, RTL simulation, IP stitching,
  floorplanning and bitfile generation in later stages.

## 5. FINN quick verification (./run-docker.sh quicktest)
Command: `./run-docker.sh quicktest 2>&1 | tee .../stage4a/quicktest.log`

Result: **4 failed, 2732 passed, 16 skipped, 5 xfailed, 1 xpassed**, 1438 warnings,
105.08 s.

Failed tests:
1. tests/brevitas/test_brevitas_cnv.py::test_brevitas_cnv_export_exec[1-1]
2. tests/brevitas/test_brevitas_debug.py::test_brevitas_debug[True]
3. tests/brevitas/test_brevitas_fc.py::test_brevitas_fc_onnx_export_and_exec[SFC-1-1]
4. tests/transformation/test_batchnorm_to_affine_bnn_pynq.py::test_batchnorm_to_affine_cnv_w1a1

Cause: all four are network errors (`ConnectionResetError: [Errno 104] Connection reset
by peer`, raised via `urllib.error.URLError`) while downloading pretrained Brevitas
BNN-PYNQ checkpoints from github.com/Xilinx/brevitas/releases:
- cnv_1w1a-758c8fef.pth (bnn_pynq-r0), fetched twice
- tfc_2w2a-6e5623ac.pth (bnn_pynq-r1)
- sfc_1w1a-fa4b2f7f.pth (bnn_pynq-r1)

Test-to-URL pairing is inferred from the order of log lines, not from full tracebacks.
The cause of the connection reset (transient, proxy/firewall, or remote side) is unknown.

Interpretation:
- Not evidence of a broken install: 2,732 other tests passed.
- The four tests failed at the download step and did not reach their export/transform
  logic, so those paths are **not exercised** by this run and are not claimed to pass.
- The 16 skipped tests were not individually reviewed (skip reasons not recorded).
- Stage 4A uses only ModelWrapper loading and onnx.checker, which do not download anything.

Rerun of the four tests: TODO (result / not run).
Verification status: **partially failed (network), not clean.**

## 6. Reproducibility notes
- Container started with: FINN_DOCKER_EXTRA="-v $HOME/accelerator/artifacts:/artifacts"
- `finn_build/` contains leftover pytest outputs from FINN's test suite; it is not part of
  any Stage 4A artifact.
