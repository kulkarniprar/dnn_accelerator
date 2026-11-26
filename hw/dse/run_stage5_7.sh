#!/usr/bin/env bash
# Stages 5-7: hardware graph analysis -> configuration space -> optimisation -> validation.
# Run INSIDE the FINN container (hw/finn_shell.sh). No Vivado needed.
#
#   bash hw/dse/run_stage5_7.sh                         # both models, PYNQ-Z2
#   BOARDS="ZCU104 Pynq-Z2" bash hw/dse/run_stage5_7.sh  # also ZCU104
#   VALIDATE=0 bash hw/dse/run_stage5_7.sh              # skip the validation builds
set -uo pipefail

DSE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${PROJ:-$(cd "$DSE/../.." && pwd)}"
S4=$PROJ/artifacts/finn_integration/stage4b
OUT=$PROJ/artifacts/dse
BOARDS=${BOARDS:-Pynq-Z2}
MODELS=${MODELS:-"simplecnn_int8 simplecnn_mixed_conv4_int4"}
VALIDATE=${VALIDATE:-1}
VAL_DESIGNS=${VAL_DESIGNS:-"min_resources min_lut_ge_1000fps max_fps_within_budget"}
mkdir -p "$OUT/logs"
LOG=$OUT/logs/run_stage5_7_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
echo "==> Stages 5-7  $(date '+%Y-%m-%d %H:%M')  commit $(git -C "$PROJ" rev-parse --short HEAD 2>/dev/null)"

rc_all=0
for M in $MODELS; do
  for B in $BOARDS; do
    echo; echo "==> $M on $B"
    if [ "$B" = "ZCU104" ]; then BUILD=$S4/build/${M}_baseline; else BUILD=$S4/build/${M}_${B}_baseline; fi
    if [ ! -f "$BUILD/intermediate_models/step_generate_estimate_reports.onnx" ]; then
      echo "  - Stage 4B build (estimates only)"
      python "$PROJ/hw/stage4b/build_dataflow.py" --board "$B" --force \
          --model "$S4/patched/${M}_finn_ready.onnx" --golden-dir "$S4/patched" --out "$BUILD" || { rc_all=1; continue; }
    fi
    echo "  - Stage 5: hardware graph analysis"
    python "$DSE/stage5_analyze.py" --build "$BUILD" --board "$B" --out "$OUT/stage5/${M}_${B}" || rc_all=1
    echo "  - Stage 6: configuration space"
    python "$DSE/stage6_config_space.py" --build "$BUILD" --board "$B" \
        --out "$OUT/config_space/${M}_${B}.json" || { rc_all=1; continue; }
    echo "  - Stage 7: optimisation"
    python "$DSE/stage7_optimize.py" --space "$OUT/config_space/${M}_${B}.json" \
        --out "$OUT/stage7/${M}_${B}" || { rc_all=1; continue; }
    if [ "$VALIDATE" = "1" ]; then
      echo "  - Stage 7c: validating selected designs with FINN builds"
      python "$DSE/stage7_validate.py" --stage7 "$OUT/stage7/${M}_${B}" --board "$B" \
          --model "$S4/patched/${M}_finn_ready.onnx" --only $VAL_DESIGNS || rc_all=1
    fi
  done
done

for B in $BOARDS; do
  A=$OUT/stage7/simplecnn_int8_${B}; Bm=$OUT/stage7/simplecnn_mixed_conv4_int4_${B}
  if [ -f "$A/pareto_front.csv" ] && [ -f "$Bm/pareto_front.csv" ]; then
    echo; echo "==> Stage 7d: INT8 vs mixed on $B"
    python "$DSE/stage7_compare.py" --board "$B" --a "$A" --a-label "Uniform INT8" \
        --b "$Bm" --b-label "Mixed (conv4 INT4)" --out "$OUT/stage7/compare_${B}" || rc_all=1
  fi
done
echo; echo "==> Done: $([ $rc_all = 0 ] && echo all OK || echo some steps FAILED)"
echo "    Summaries   $OUT/stage5/*/stage5_summary.md"
echo "                $OUT/stage7/*/stage7_summary.md"
echo "    Validation  $OUT/stage7/*/validation/validation_summary.md"
echo "    Comparison  $OUT/stage7/compare_*/compare.md"
echo "    Log         $LOG"
exit $rc_all
