#!/usr/bin/env bash
# Stage 9-10: bitstreams for the thesis comparison (FINN container, Vivado required).
#
# Every build has early gates, so a failure costs minutes, not hours:
#   FIFO sizing (rtlsim)          -> fails at ~20-30 min if the design stalls
#   out-of-context synthesis +    -> stops before the full Vivado run if accelerator + shell
#   fit check (build_dataflow.py)    reserve does not fit the device (report/fit_check.json)
# Designs are grouped in LADDERS (largest first): the first design of a ladder that produces a
# bitstream ends that ladder. Every attempt leaves real OOC numbers for Stage 10 calibration.
#
#   bash hw/stage9/build_bitstreams.sh                    # all ladders
#   ONLY="z_ours z_base z_base_s" bash hw/stage9/build_bitstreams.sh
#   LIST=1 bash hw/stage9/build_bitstreams.sh             # print the plan
#   ESTIMATE_ONLY=1 ...                                   # FINN estimates only (minutes, no Vivado)
#   STOP_STEP=step_set_fifo_depths ONLY=z_ours ...        # FIFO-sizing test only
# Run inside tmux: tmux new -s bit ; bash hw/finn_shell.sh ; cd $PROJ ; bash hw/stage9/build_bitstreams.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${PROJ:-$(cd "$HERE/../.." && pwd)}"
A=$PROJ/artifacts
S4P=$A/finn_integration/stage4b/patched
S7=$A/dse/stage7
S8=$A/stage8
OUT=$A/hw_builds
mkdir -p "$OUT/logs"

# name | board | model | golden dir | folding: config file, fps:N (FINN SetFolding) or joint:<label> (Stage 8 selection) | fifo | ladder | purpose
DESIGNS=(
"z_ours|ZCU104|$S4P/simplecnn_int8_finn_ready.onnx|$S4P|$S7/simplecnn_int8_ZCU104/folding/min_lut_ge_5000fps.json|auto|zours|OURS ZCU104: exact folding, ~5400 FPS"
"z_base|ZCU104|$S4P/simplecnn_int8_finn_ready.onnx|$S4P|fps:6000|auto|zbase|BASELINE ZCU104: INT8 + FINN SetFolding, high target"
"z_base_s|ZCU104|$S4P/simplecnn_int8_finn_ready.onnx|$S4P|fps:4500|auto|zbase|BASELINE ZCU104 fallback: smaller target (if HLS runs out of memory)"
"p_ours_2700|Pynq-Z2|-|$S8/patched|joint:best_acc_ge_2000fps|auto|pours|OURS PYNQ-Z2: joint optimum ~2700 FPS (estimates say fits; real check)"
"p_ours_1350|Pynq-Z2|-|$S8/patched|joint:best_acc_ge_1000fps|auto|pours|OURS PYNQ-Z2: joint optimum ~1350 FPS"
"p_ours_680|Pynq-Z2|-|$S8/patched|joint:best_acc_ge_500fps|auto|pours|OURS PYNQ-Z2: joint optimum ~680 FPS"
"p_base_1300|Pynq-Z2|$S4P/simplecnn_int8_finn_ready.onnx|$S4P|fps:1300|auto|pbase|BASELINE PYNQ-Z2: INT8 + FINN SetFolding ~1300 FPS"
"p_base_650|Pynq-Z2|$S4P/simplecnn_int8_finn_ready.onnx|$S4P|fps:650|auto|pbase|BASELINE PYNQ-Z2: INT8 + FINN SetFolding ~650 FPS"
)

if [ "${LIST:-0}" = 1 ]; then
  printf '%-12s %-8s %-6s %s\n' NAME BOARD LADDER PURPOSE
  for d in "${DESIGNS[@]}"; do IFS='|' read -r n b m g f fi lad why <<<"$d"; printf '%-12s %-8s %-6s %s\n' "$n" "$b" "$lad" "$why"; done
  exit 0
fi

EST=${ESTIMATE_ONLY:-0}
STOP=${STOP_STEP:-}
[ -n "$STOP" ] && { OUT=$OUT/test_$STOP; mkdir -p "$OUT/logs"; }
if [ "$EST" = 1 ]; then OUT=$OUT/estimate_only; mkdir -p "$OUT/logs"
else command -v vivado >/dev/null || { echo "Vivado not visible in the container (check FINN_XILINX_* in hw/finn_shell.sh)"; exit 2; }; fi

# lessons from the first runs
export LIVENESS_THRESHOLD=${LIVENESS_THRESHOLD:-10000000}   # FIFO-sizing simulation budget
export NUM_DEFAULT_WORKERS=${BITSTREAM_WORKERS:-1}         # FINN presets 4; one HLS job at a time (OOM seen)
SWAP_GB=$(awk '/SwapTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
LOG=$OUT/logs/build_bitstreams_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
echo "== builds $(date -Is)  mode: $([ "$EST" = 1 ] && echo estimate-only || vivado -version | head -1)"
echo "   LIVENESS_THRESHOLD=$LIVENESS_THRESHOLD  NUM_DEFAULT_WORKERS=$NUM_DEFAULT_WORKERS  swap=${SWAP_GB}GB"
[ "${SWAP_GB:-0}" -lt 8 ] && echo "   WARNING: little swap; wide HLS layers can need >10 GB (see README)"

declare -A LADDER_DONE=()
for d in "${DESIGNS[@]}"; do
  IFS='|' read -r NAME BOARD MODEL GOLD FOLD FIFO LAD WHY <<<"$d"
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $NAME "* ]]; then continue; fi
  BD=$OUT/$NAME
  if [ "$EST" = 0 ] && [ -z "$STOP" ] && ls "$BD"/bitfile/*.bit >/dev/null 2>&1; then
    echo "[$NAME] already built"; LADDER_DONE[$LAD]=$NAME; continue; fi
  if [ -n "${LADDER_DONE[$LAD]:-}" ]; then echo "[$NAME] skipped: ladder '$LAD' already has ${LADDER_DONE[$LAD]}"; continue; fi
  # resolve the folding
  if [[ "$FOLD" == fps:* ]]; then FOLDARG=(--target-fps "${FOLD#fps:}")
  elif [[ "$FOLD" == joint:* ]]; then
    SEL=$S8/joint_$BOARD/selected_joint.json
    read -r MREL FCFG < <(python3 -c "
import json,sys; d={x['label']:x for x in json.load(open('$SEL'))}; x=d.get('${FOLD#joint:}')
print(x['finn_ready_model'], x['folding_config']) if x else print('- -')" 2>/dev/null)
    [ "${MREL:--}" != "-" ] || { echo "[$NAME] no '${FOLD#joint:}' in $SEL"; continue; }
    MODEL=$PROJ/$MREL; FOLDARG=(--folding-config "$FCFG")
    echo "[$NAME] uses $(basename "$MODEL") with $(basename "$FCFG")"
  else FOLDARG=(--folding-config "$FOLD"); [ -f "$FOLD" ] || { echo "[$NAME] missing $FOLD"; continue; }; fi
  [ -f "$MODEL" ] || { echo "[$NAME] missing model $MODEL"; continue; }

  echo; echo "################ [$NAME] $BOARD: $WHY ################"
  T0=$(date +%s)
  if [ "$EST" = 1 ]; then MODEARGS=(); else MODEARGS=(--bitfile --fifo "$FIFO"); fi
  [ -n "$STOP" ] && MODEARGS+=(--stop-step "$STOP")
  python "$PROJ/hw/stage4b/build_dataflow.py" "${MODEARGS[@]}" --board "$BOARD" \
      --model "$MODEL" --golden-dir "$GOLD" "${FOLDARG[@]}" --out "$BD" --force > "$OUT/logs/${NAME}.log" 2>&1
  RC=$?
  MIN=$(( ($(date +%s) - T0) / 60 ))
  STATUS=$(python3 -c "import json;print(json.load(open('$BD/stage4b_step_log.json'))['status'])" 2>/dev/null || echo "no step log")
  if [ "$EST" = 1 ] && [ -f "$BD/report/estimate_network_performance.json" ]; then R="estimate OK"
  elif [ -n "$STOP" ] && [ "$STATUS" = ok ]; then R="passed up to $STOP"; LADDER_DONE[$LAD]=$NAME
  elif ls "$BD"/bitfile/*.bit >/dev/null 2>&1; then R="BITSTREAM OK"; LADDER_DONE[$LAD]=$NAME
  elif [ "$STATUS" = "failed at step_check_fit" ]; then
    R="DOES NOT FIT: $(python3 -c "
import json; c=json.load(open('$BD/report/fit_check.json'))['check']
print(', '.join(f\"{k} {v['needed']:.0f}>{v['available']:.0f}\" for k,v in c.items() if not v['fits']))")"
  else R="FAILED ($STATUS); log: $OUT/logs/${NAME}.log"; fi
  echo "[$NAME] $R  (${MIN} min)"
  echo "$NAME,$BOARD,$LAD,$MIN,$R" >> "$OUT/logs/build_results.csv"
done

python3 "$HERE/collect_bitstreams.py" --root "$OUT" || true
echo; echo "== done. Summary: $OUT/bitstreams_summary.md  Log: $LOG"
echo "Ladders with a bitstream: $(for k in "${!LADDER_DONE[@]}"; do printf '%s=%s ' "$k" "${LADDER_DONE[$k]}"; done)"
