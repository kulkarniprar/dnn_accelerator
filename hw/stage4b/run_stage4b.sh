#!/usr/bin/env bash
# Stage 4B end-to-end: patch -> validate -> FINN estimate-only build -> analysis.
# Run INSIDE the FINN container started with hw/finn_shell.sh (project mounted at the same path).
#
#   bash hw/stage4b/run_stage4b.sh                    # full validation (5000 images)
#   LIMIT=500 bash hw/stage4b/run_stage4b.sh          # quick pass first
#   TARGET_FPS=1000 bash hw/stage4b/run_stage4b.sh    # also build a SetFolding variant
#   INPUT_BITS=9 bash hw/stage4b/run_stage4b.sh       # finer input quantisation (T3)
# Target: BOARD (default Artix7-50T = EDGE Artix-7, XC7A50T). Builds go to build/<model>_<BOARD>_baseline.
set -uo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # <project>/hw/stage4b
PROJ="${PROJ:-$(cd "$KIT/../.." && pwd)}"                     # <project>
IN=${IN:-$PROJ/artifacts/finn_export/exported_models}
OUT=$PROJ/artifacts/finn_integration/stage4b
PATCHED=$OUT/patched
BUILD=$OUT/build
CIFAR=${CIFAR:-$PROJ/data/cifar10/cifar-10-batches-py}
MANIFEST=${MANIFEST:-$PROJ/artifacts/split_manifest.json}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
INPUT_BITS=${INPUT_BITS:-8}
BOARD=${BOARD:-Artix7-50T}
mkdir -p "$PATCHED" "$BUILD" "$OUT/logs"
LOG=$OUT/logs/run_stage4b_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

echo "==> Stage 4B  $(date '+%Y-%m-%d %H:%M')  input bits: $INPUT_BITS  board: $BOARD"
echo "    Project  $PROJ ($(git -C "$PROJ" rev-parse --short HEAD 2>/dev/null || echo no-git))"
echo "    FINN     ${FINN_ROOT:-?} ($(git -C "${FINN_ROOT:-.}" rev-parse HEAD 2>/dev/null || echo unknown))"
for f in "$CIFAR" "$MANIFEST" "$IN/simplecnn_int8.onnx" "$IN/simplecnn_mixed_conv4_int4.onnx"; do
  [ -e "$f" ] || { echo "missing input: $f"; exit 2; }
done

overall=0
for M in simplecnn_int8 simplecnn_mixed_conv4_int4; do
  echo; echo "==> $M"

  echo "  - 4B.1 patch graph for FINN"
  python "$KIT/patch_for_finn.py" --model "$IN/$M.onnx" --out-dir "$PATCHED" --input-bits "$INPUT_BITS" || { overall=1; continue; }

  echo "  - 4B.2 validate patch (CIFAR-10 validation split)"
  python "$KIT/validate_patch.py" --original "$IN/$M.onnx" --patched-dir "$PATCHED" \
      --cifar-dir "$CIFAR" --manifest "$MANIFEST" $LIMIT_ARG \
      --out "$PATCHED/${M}_validation.json" \
    || { echo "    validation gate FAILED for $M (continuing to build the graph)"; overall=1; }

  echo "  - 4B.3 FINN build (PE=SIMD=1)"
  python "$KIT/build_dataflow.py" --board "$BOARD" --model "$PATCHED/${M}_finn_ready.onnx" \
      --golden-dir "$PATCHED" --out "$BUILD/${M}_${BOARD}_baseline" --force || overall=1

  echo "  - 4B.4 analysis"
  python "$KIT/analyze_build.py" --build "$BUILD/${M}_${BOARD}_baseline" --golden-dir "$PATCHED" --stem "$M" || overall=1

  if [ -n "${TARGET_FPS:-}" ]; then
    echo "  - 4B.3b FINN build (SetFolding, target $TARGET_FPS FPS)"
    python "$KIT/build_dataflow.py" --board "$BOARD" --model "$PATCHED/${M}_finn_ready.onnx" \
        --golden-dir "$PATCHED" --out "$BUILD/${M}_${BOARD}_fps${TARGET_FPS}" --target-fps "$TARGET_FPS" --force || overall=1
    python "$KIT/analyze_build.py" --build "$BUILD/${M}_${BOARD}_fps${TARGET_FPS}" --golden-dir "$PATCHED" --stem "$M" || overall=1
  fi
done

echo; echo "==> Done: $([ $overall = 0 ] && echo all OK || echo some steps FAILED)"
echo "    Validation  $PATCHED/*_validation.json"
echo "    Builds      $BUILD/*/ (report/, stage4b_analysis/)"
echo "    Log         $LOG"
exit $overall
