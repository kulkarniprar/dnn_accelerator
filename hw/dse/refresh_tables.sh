#!/usr/bin/env bash
# Recompute every optimiser table after a change to finn_eval.py (FINN container, no Vivado).
# Reuses the existing Stage 4B / 8B FINN builds (only their final model is needed), so no
# FINN build is repeated. Then reruns Stage 7 (+validation) and Stage 8C.
#   bash hw/dse/refresh_tables.sh            # ~10-20 min
#   VALIDATE=0 bash hw/dse/refresh_tables.sh
#   BOARDS="ZCU104 Pynq-Z2" bash hw/dse/refresh_tables.sh   # also ZCU104
set -uo pipefail
DSE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${PROJ:-$(cd "$DSE/../.." && pwd)}"
S4=$PROJ/artifacts/finn_integration/stage4b
OUT=$PROJ/artifacts/dse
S8=$PROJ/artifacts/stage8
VALIDATE=${VALIDATE:-1}
BOARDS=${BOARDS:-Pynq-Z2}
LOG=$OUT/logs/refresh_tables_$(date +%Y%m%dT%H%M%S).log
mkdir -p "$OUT/logs"
exec > >(tee -a "$LOG") 2>&1
rc=0

echo "==> Stage 6/7 tables (2 models on: $BOARDS)"
for M in simplecnn_int8 simplecnn_mixed_conv4_int4; do
  for B in $BOARDS; do
    if [ "$B" = ZCU104 ]; then BD=$S4/build/${M}_baseline; else BD=$S4/build/${M}_${B}_baseline; fi
    python "$DSE/stage6_config_space.py" --build "$BD" --board "$B" --out "$OUT/config_space/${M}_${B}.json" | tail -1 || rc=1
    python "$DSE/stage7_optimize.py" --space "$OUT/config_space/${M}_${B}.json" --out "$OUT/stage7/${M}_${B}" \
        > "$OUT/logs/stage7_${M}_${B}.log" 2>&1 || rc=1
    grep -m1 "Exact Pareto front" "$OUT/logs/stage7_${M}_${B}.log"
    if [ "$VALIDATE" = 1 ]; then
      python "$DSE/stage7_validate.py" --stage7 "$OUT/stage7/${M}_${B}" --board "$B" \
          --model "$S4/patched/${M}_finn_ready.onnx" --only min_lut_ge_1000fps min_lut_ge_5000fps max_fps_within_budget \
          2>&1 | grep -E "MATCH|DIFF" || rc=1
    fi
  done
done
for B in $BOARDS; do
  python "$DSE/stage7_compare.py" --board "$B" --a "$OUT/stage7/simplecnn_int8_${B}" --a-label "Uniform INT8" \
      --b "$OUT/stage7/simplecnn_mixed_conv4_int4_${B}" --b-label "Mixed (conv4 INT4)" --out "$OUT/stage7/compare_${B}" >/dev/null || rc=1
done

echo; echo "==> Stage 8 tables (32 assignments on: $BOARDS)"
n=0
for BD in "$S8"/builds/*_*; do
  base=$(basename "$BD"); T=${base%%_*}; B=${base#*_}
  [[ " $BOARDS " == *" $B "* ]] || continue
  [ -f "$BD/intermediate_models/step_generate_estimate_reports.onnx" ] || { echo "  missing final model in $BD"; rc=1; continue; }
  python "$DSE/stage6_config_space.py" --build "$BD" --board "$B" --out "$S8/config_space/${T}_${B}.json" \
      > "$S8/logs/${T}_${B}_stage6_refresh.log" 2>&1 || { echo "  $base FAILED"; rc=1; }
  n=$((n+1))
done
echo "    $n tables refreshed"
for B in $BOARDS; do
  python "$DSE/stage8_joint.py" --board "$B" --accuracy "$S8/accuracy.json" --spaces "$S8/config_space" \
      --out "$S8/joint_$B" > "$S8/logs/stage8_joint_${B}_refresh.log" 2>&1 || rc=1
  echo "    Stage 8 $B:"; sed -n '/Maximum throughput/,/^## NSGA/p' "$S8/logs/stage8_joint_${B}_refresh.log" | head -9
done
echo; echo "==> Done: $([ $rc = 0 ] && echo all OK || echo some steps FAILED)"; echo "    Log  $LOG"
exit $rc
