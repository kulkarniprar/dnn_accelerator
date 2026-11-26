#!/usr/bin/env bash
# PYNQ-Z2 bitstreams: baseline vs ours (FINN container, Vivado required).
#
# Hardware style for the Zynq-7020 (both baseline and ours, for a fair comparison):
#   INT8 layers -> DSP blocks (resType=dsp), INT4 layers -> LUTs, weights/thresholds -> BRAM.
#   (FINN's default builds every multiplier from LUTs; that is why the first p_ours needed
#    65.5k LUTs on a 53.2k-LUT device, with all 220 DSPs unused.)
# Gates per build: FIFO-sizing rtlsim, then out-of-context synthesis + fit check before the
# full Vivado run. Ladders (largest first): the first design that yields a bitstream ends its ladder.
#
#   bash hw/stage9/build_pynq.sh             # both ladders
#   LIST=1 bash hw/stage9/build_pynq.sh      # show the plan
#   ONLY="p_ours_2700" bash hw/stage9/build_pynq.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${PROJ:-$(cd "$HERE/../.." && pwd)}"
A=$PROJ/artifacts
S4P=$A/finn_integration/stage4b/patched
S8=$A/stage8
OUT=$A/hw_builds/pynq
BOARD=Pynq-Z2
STYLE=(--dsp-min-wbits "${DSP_MIN_WBITS:-8}" --weights-in-bram --standalone-thresholds --no-fit-check)
# (no OOC pre-check: FINN 1.0 has no out-of-context synthesis API; Vivado's own over-utilization
#  error right after synthesis is parsed instead and reported as DOES NOT FIT with real numbers)
mkdir -p "$OUT/logs" "$OUT/folding"

# name | tag (precision) | folding: PExSIMD conv1..fc, or fps:N (FINN SetFolding) | ladder | purpose
#   DSP lanes (INT8 layers only): 2700: 24+128+32+1=185   1350: 12+64+64+16+1=157   680: 6+32+32+8+1=79  (of 220)
DESIGNS=(
"p_ours_2700|p88488|8x3,8x16,8x16,1x32,1x1|ours|OURS: conv3 INT4 (on LUTs), 2713 FPS est., 75.0-76.0 % acc."
"p_ours_1350|p88888|4x3,8x8,8x8,1x16,1x1|ours|OURS: all INT8, 1356 FPS est., 77.1 % acc."
"p_ours_680|p88888|2x3,4x8,4x8,1x8,1x1|ours|OURS: all INT8, 678 FPS est."
"p_base_1300|p88888|fps:1300|base|BASELINE: INT8 + FINN SetFolding, ~1300 FPS"
"p_base_650|p88888|fps:650|base|BASELINE: INT8 + FINN SetFolding, ~650 FPS"
)

if [ "${LIST:-0}" = 1 ]; then
  for d in "${DESIGNS[@]}"; do IFS='|' read -r n t f l w <<<"$d"; printf '%-12s %-7s %-24s %-5s %s\n' "$n" "$t" "$f" "$l" "$w"; done; exit 0
fi
command -v vivado >/dev/null || { echo "Vivado not visible in the container (check FINN_XILINX_* in hw/finn_shell.sh)"; exit 2; }

# ---- PYNQ-Z2 board files: FINN dropped them; a container restart may wipe a manual copy
BF=${FINN_ROOT:-$PROJ/third_party/finn}/deps/board_files/pynq-z2
KEEP=$PROJ/hw/board_files/pynq-z2
if [ -f "$BF/A.0/board.xml" ]; then
  [ -f "$KEEP/A.0/board.xml" ] || { mkdir -p "$(dirname "$KEEP")"; cp -r "$BF" "$KEEP"; echo "    board files backed up to $KEEP"; }
elif [ -f "$KEEP/A.0/board.xml" ]; then
  cp -r "$KEEP" "$(dirname "$BF")/" && echo "    board files restored from $KEEP"
else
  echo "PYNQ-Z2 board files missing. On the host:"
  echo "  cd /tmp && wget https://dpoauwgwqsy2x.cloudfront.net/Download/pynq-z2.zip && unzip -o pynq-z2.zip -d $(dirname "$BF")/"
  exit 2
fi

# ---- the optimiser tables must come from the current folding rule (hw/dse/finn_eval.py)
for t in p88488 p88888; do
  T=$S8/config_space/${t}_$BOARD.json
  [ -f "$T" ] || { echo "missing $T (run hw/dse/run_stage8_hw.sh)"; exit 2; }
  if [ "$T" -ot "$PROJ/hw/dse/finn_eval.py" ]; then
    echo "$T is older than hw/dse/finn_eval.py: run 'bash hw/dse/refresh_tables.sh' first"; exit 2; fi
done

export LIVENESS_THRESHOLD=${LIVENESS_THRESHOLD:-10000000}
export NUM_DEFAULT_WORKERS=${BITSTREAM_WORKERS:-1}
LOG=$OUT/logs/build_pynq_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
echo "==> PYNQ-Z2 builds  $(date '+%Y-%m-%d %H:%M')  $(vivado -version | head -1)"; echo "    Style  ${STYLE[*]}"

declare -A DONE=()
for d in "${DESIGNS[@]}"; do
  IFS='|' read -r NAME TAG FOLD LAD WHY <<<"$d"
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $NAME "* ]]; then continue; fi
  BD=$OUT/$NAME
  if ls "$BD"/bitfile/*.bit >/dev/null 2>&1; then echo "  [$NAME] already built"; DONE[$LAD]=$NAME; continue; fi
  [ -z "${DONE[$LAD]:-}" ] || { echo "  [$NAME] skipped: ladder '$LAD' already has ${DONE[$LAD]}"; continue; }
  if [ "$TAG" = p88888 ] && [[ "$FOLD" == fps:* ]]; then MODEL=$S4P/simplecnn_int8_finn_ready.onnx; GOLD=$S4P
  else MODEL=$S8/patched/${TAG}_finn_ready.onnx; GOLD=$S8/patched; fi
  if [[ "$FOLD" == fps:* ]]; then FOLDARG=(--target-fps "${FOLD#fps:}")
  else
    FJ=$OUT/folding/$NAME.json
    python3 "$HERE/make_folding.py" --space "$S8/config_space/${TAG}_$BOARD.json" --fold "$FOLD" --out "$FJ" \
      || { echo "  [$NAME] folding not legal"; continue; }
    FOLDARG=(--folding-config "$FJ")
  fi
  echo; echo "==> [$NAME] $WHY"
  T0=$(date +%s)
  python "$PROJ/hw/stage4b/build_dataflow.py" --bitfile --fifo auto --board "$BOARD" "${STYLE[@]}" \
      --model "$MODEL" --golden-dir "$GOLD" "${FOLDARG[@]}" --out "$BD" --force > "$OUT/logs/${NAME}.log" 2>&1
  MIN=$(( ($(date +%s) - T0) / 60 ))
  ST=$(python3 -c "import json;print(json.load(open('$BD/stage4b_step_log.json'))['status'])" 2>/dev/null || echo "no step log")
  if ls "$BD"/bitfile/*.bit >/dev/null 2>&1; then R="BITSTREAM OK"; DONE[$LAD]=$NAME
  elif grep -q "over-utilized" "$OUT/logs/${NAME}.log"; then
    R="DOES NOT FIT: $(grep -oE "Resource utilization: [^(]*over-utilized|requires [0-9]+ of such cell types but only [0-9]+ compatible sites" \
        "$OUT/logs/${NAME}.log" | sed -E 's/Resource utilization: //; s/ of such cell types but only / of /; s/ compatible sites//' \
        | paste -sd' ' | cut -c1-200)"
  else R="FAILED ($ST); see $OUT/logs/${NAME}.log"; fi
  echo "    $R  (${MIN} min)"
  echo "$NAME,$LAD,$MIN,$R" >> "$OUT/logs/build_results.csv"
done
python3 "$HERE/collect_bitstreams.py" --root "$OUT" || true
echo; echo "==> Done"
echo "    Bitstreams  $(for k in "${!DONE[@]}"; do printf '%s ' "${DONE[$k]}"; done)"
echo "    Summary     $OUT/bitstreams_summary.md"
echo "    Log         $LOG"
