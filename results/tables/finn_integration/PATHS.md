# Path history
Until 2026-11-23, Stage 4A and the first Stage 4B attempt lived in ~/accelerator/artifacts,
mounted in the FINN container as /artifacts. Reports written then contain /artifacts/... paths:

| old path (inside container)            | new path (project)                                   |
|----------------------------------------|------------------------------------------------------|
| /artifacts/finn_integration/stage4a/   | artifacts/finn_integration/stage4a/ (scripts: hw/stage4a/) |
| /artifacts/finn_integration/stage4a/inputs/*.onnx, /artifacts/stage4b/inputs/*.onnx | artifacts/finn_export/exported_models/ (byte-identical, same SHA256) |
| /artifacts/stage4b/finn_conversion/    | artifacts/finn_integration/stage4b/attempt1_phase_e/ |
| /artifacts/stage4b/phase_e_convert.py  | hw/stage4b/legacy/phase_e_convert.py                 |

From now on the project is mounted at its own absolute path (hw/finn_shell.sh).
FINN stays at ~/accelerator/finn (commit 38c42bf95abbdad493db0b0f5053060074698908).
| /home/manohara/accelerator/finn (FINN repo) | third_party/finn (git submodule, same commit 38c42bf) |
