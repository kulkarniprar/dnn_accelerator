#!/usr/bin/env bash
# Stage 8B: FINN configuration-space tables for every precision assignment from Stage 8A.
# Run INSIDE the FINN container after experiments/run_stage8_precision_sweep.py.
# Resumable: assignments whose table already exists are skipped.
#
#   bash hw/dse/run_stage8_hw.sh                     # all exported assignments, PYNQ-Z2
#   TAGS="p88888 p88848" bash hw/dse/run_stage8_hw.sh
#   BOARDS="ZCU104 Pynq-Z2" bash hw/dse/run_stage8_hw.sh   # also ZCU104
#   CLEAN=0 bash hw/dse/run_stage8_hw.sh             # keep all intermediate FINN models
set -uo pipefail

DSE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${PROJ:-$(cd "$DSE/../.." && pwd)}"
S8=$PROJ/artifacts/stage8
K4=$PROJ/hw/stage4b
BOARDS=${BOARDS:-Pynq-Z2}
CLEAN=${CLEAN:-1}
mkdir -p "$S8/patched" "$S8/builds" "$S8/config_space" "$S8/logs"
LOG=$S8/logs/run_stage8_hw_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

if [ -n "${TAGS:-}" ]; then LIST=$TAGS; else
  LIST=$(ls "$S8/models"/*.onnx 2>/dev/null | xargs -n1 basename | sed 's/\.onnx$//' | sort)
fi
[ -n "$LIST" ] || { echo "no models in $S8/models; run experiments/run_stage8_precision_sweep.py first"; exit 2; }
N=$(echo $LIST | wc -w)
echo "==> Stage 8B  $(date '+%Y-%m-%d %H:%M')  $N assignments on: $BOARDS"

i=0; fail=0
for T in $LIST; do
  i=$((i+1))
  need=0
  for B in $BOARDS; do [ -f "$S8/config_space/${T}_${B}.json" ] || need=1; done
  if [ $need = 0 ]; then echo "  [$i/$N] $T  cached"; continue; fi
  echo "  [$i/$N] $T"
  python "$K4/patch_for_finn.py" --model "$S8/models/$T.onnx" --out-dir "$S8/patched" > "$S8/logs/${T}_patch.log" 2>&1 \
    || { echo "        patch FAILED (logs/${T}_patch.log)"; fail=$((fail+1)); continue; }
  # bit-exactness of T1+T2 on random inputs + golden samples for the FINN verification steps
  python "$K4/validate_patch.py" --original "$S8/models/$T.onnx" --patched-dir "$S8/patched" \
      --synthetic 20 --out "$S8/patched/${T}_validation.json" > "$S8/logs/${T}_validate.log" 2>&1 \
    || { echo "        patch not bit-exact (logs/${T}_validate.log)"; fail=$((fail+1)); continue; }
  for B in $BOARDS; do
    [ -f "$S8/config_space/${T}_${B}.json" ] && continue
    BD=$S8/builds/${T}_${B}
    python "$K4/build_dataflow.py" --board "$B" --force --model "$S8/patched/${T}_finn_ready.onnx" \
        --golden-dir "$S8/patched" --out "$BD" > "$S8/logs/${T}_${B}_build.log" 2>&1 \
      || { echo "        $B build FAILED (logs/${T}_${B}_build.log)"; fail=$((fail+1)); continue; }
    python "$DSE/stage6_config_space.py" --build "$BD" --board "$B" \
        --out "$S8/config_space/${T}_${B}.json" > "$S8/logs/${T}_${B}_stage6.log" 2>&1 \
      || { echo "        $B table FAILED (logs/${T}_${B}_stage6.log)"; fail=$((fail+1)); continue; }
    echo "        $B: $(tail -1 "$S8/logs/${T}_${B}_stage6.log" | cut -c1-90)"
    if [ "$CLEAN" = 1 ]; then
      find "$BD/intermediate_models" -name '*.onnx' ! -name 'step_generate_estimate_reports.onnx' -delete 2>/dev/null
    fi
  done
done
echo; echo "==> Done: $fail failure(s)"; echo "    Tables  $S8/config_space/"; echo "    Log     $LOG"
exit $([ $fail = 0 ] && echo 0 || echo 1)
