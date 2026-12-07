#!/usr/bin/env bash
# Stage 9: bitstreams for the EDGE Artix-7 board (XC7A50T-1FTG256C), baseline vs ours.
#
# Two phases, because FINN runs in its container and Vivado on the host (USB, licences):
#
#   bash hw/stage9/build_artix.sh finn      # inside the FINN container (hw/finn_shell.sh)
#   bash hw/stage9/build_artix.sh vivado    # on the host, Vivado 2024.2 in PATH
#   bash hw/stage9/build_artix.sh list      # show the plan
#   bash hw/stage9/build_artix.sh summary   # table of all builds (estimate vs Vivado)
#
#   ONLY="a_ours" bash hw/stage9/build_artix.sh finn
#   ESTIMATE_ONLY=1 bash hw/stage9/build_artix.sh finn   # FINN fit table only, no IP generation
#   JOBS=8 bash hw/stage9/build_artix.sh vivado
#
# finn phase, per design:
#   1. source build: hw/stage4b/build_dataflow.py --board Artix7-50T (estimates only; keeps
#      step_specialize_layers.onnx) -> artifacts/hw_builds/artix7/src/<model>
#   2. hw/artix7/finn/build_finn_artix.py refold: applies the folding, places threshold
#      memories (STYLE, default auto), generates HLS/RTL IP, sizes FIFOs, stitches the IP
#      -> artifacts/hw_builds/artix7/<name>/ (stitched_ip/, artix_io.json, finn_ip.tcl, golden/)
# vivado phase, per design: hw/artix7/vivado/build_vivado.tcl -> <name>/vivado/<name>.bit
# Then program and test with hw/artix7/vivado/program_fpga.tcl and hw/artix7/host/.
#
# Folding specs:
#   int8:fps:<N>        uniform INT8 model, FINN SetFolding at N frames/s (the baseline method)
#   joint:<label>       Stage 8 joint optimum from artifacts/stage8/joint_Artix7-50T/selected_joint.json
#                       (precision assignment + folding; run hw/dse/run_stage8_joint.sh first)
#   <tag>:<file.json>   any precision tag (e.g. p88488) with a FINN folding config file
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${PROJ:-$(cd "$HERE/../.." && pwd)}"
cd "$PROJ"
A=artifacts
S4P=$A/finn_integration/stage4b/patched
S8=$A/stage8
BOARD=Artix7-50T
OUT=$A/hw_builds/artix7
STYLE=${STYLE:-auto}
FIFO=${FIFO:-largefifo_rtlsim}
JOBS=${JOBS:-4}
mkdir -p "$OUT/logs" "$OUT/src"

# name | folding spec | purpose
DESIGNS=(
"a_base|int8:fps:650|BASELINE: uniform INT8, FINN SetFolding at 650 FPS"
"a_ours|joint:best_acc_ge_1350fps|OURS: joint precision + folding optimum, >= 1350 FPS"
"a_ours_680|p88488:artifacts/hw_builds/artix7/folding/p_ours_680.json|OURS: p88488 at the baseline's speed (678 FPS)"
)

selected() {   # NAME SPEC -> prints "<finn-ready model> <folding candidate>" or nothing
  local spec=$2
  case "$spec" in
    int8:fps:*) echo "$S4P/simplecnn_int8_finn_ready.onnx fps:${spec#int8:fps:}" ;;
    joint:*)
      local sel=$S8/joint_$BOARD/selected_joint.json
      [ -f "$sel" ] || { echo "missing $sel (run hw/dse/run_stage8_joint.sh)" >&2; return 1; }
      python3 -c "
import json,sys
d={x['label']:x for x in json.load(open('$sel'))}
x=d.get('${spec#joint:}')
if not x: sys.exit('no label ${spec#joint:} in $sel; labels: ' + ', '.join(sorted(d)))
print(x['finn_ready_model'], x['folding_config'])" ;;
    *:*) echo "$S8/patched/${spec%%:*}_finn_ready.onnx ${spec#*:}" ;;
    *) echo "bad folding spec '$spec'" >&2; return 1 ;;
  esac
}

want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }

case "${1:-}" in
list)
  for d in "${DESIGNS[@]}"; do IFS='|' read -r n f w <<<"$d"; printf '%-12s %-30s %s\n' "$n" "$f" "$w"; done ;;

finn)
  python3 -c "import finn" 2>/dev/null || { echo "run the finn phase inside the FINN container (hw/finn_shell.sh)"; exit 2; }
  LOG=$OUT/logs/build_artix_finn_$(date +%Y%m%dT%H%M%S).log
  exec > >(tee -a "$LOG") 2>&1
  echo "==> Artix-7 FINN builds  $(date '+%Y-%m-%d %H:%M')  style=$STYLE fifo=$FIFO"
  rc=0
  for d in "${DESIGNS[@]}"; do
    IFS='|' read -r NAME SPEC WHY <<<"$d"
    want "$NAME" || continue
    echo; echo "==> [$NAME] $WHY"
    read -r MODEL CAND < <(selected "$NAME" "$SPEC") || { rc=1; continue; }
    [ -n "${MODEL:-}" ] && [ -f "$MODEL" ] || { echo "  missing model ${MODEL:-?}"; rc=1; continue; }
    TAG=$(basename "$MODEL" _finn_ready.onnx)
    SRC=$OUT/src/$TAG
    if [ ! -f "$SRC/intermediate_models/step_specialize_layers.onnx" ]; then
      echo "  source build for $TAG -> $SRC"
      python3 hw/stage4b/build_dataflow.py --board "$BOARD" --force --model "$MODEL" \
          --golden-dir "$(dirname "$MODEL")" --out "$SRC" > "$OUT/logs/src_${TAG}.log" 2>&1 \
        || { echo "  source build FAILED (logs/src_${TAG}.log)"; rc=1; continue; }
    fi
    echo "  model $TAG, candidate $CAND"
    T0=$(date +%s)
    python3 hw/artix7/finn/build_finn_artix.py refold --src "$SRC" --name "$NAME" --style "$STYLE" \
        --fifo "$FIFO" --candidates "$CAND" ${ESTIMATE_ONLY:+--estimate-only} \
        > "$OUT/logs/${NAME}_finn.log" 2>&1
    st=$?
    grep -E "candidate .* (FITS|too big)" "$OUT/logs/${NAME}_finn.log" | sed 's/^/  /'
    if [ $st = 0 ]; then echo "  OK ($(( ($(date +%s) - T0) / 60 )) min)"; else echo "  FAILED (logs/${NAME}_finn.log)"; rc=1; fi
  done
  echo; echo "==> FINN phase done. Next, on the host: bash hw/stage9/build_artix.sh vivado"
  exit $rc ;;

vivado)
  command -v vivado >/dev/null || { echo "vivado not in PATH (source /tools/Xilinx/Vivado/2024.2/settings64.sh)"; exit 2; }
  rc=0
  for d in "${DESIGNS[@]}"; do
    IFS='|' read -r NAME SPEC WHY <<<"$d"
    want "$NAME" || continue
    BD=$OUT/$NAME
    [ -f "$BD/finn_ip.tcl" ] || { echo "  [$NAME] no FINN IP yet (run the finn phase)"; continue; }
    if [ -f "$BD/vivado/$NAME.bit" ] && [ -z "${FORCE:-}" ]; then echo "  [$NAME] already built (FORCE=1 to rebuild)"; continue; fi
    echo "==> [$NAME] Vivado $(date '+%H:%M')"
    vivado -mode batch -nojournal -nolog -source hw/artix7/vivado/build_vivado.tcl \
        -tclargs "$BD" "$JOBS" > "$OUT/logs/${NAME}_vivado.log" 2>&1
    if [ -f "$BD/vivado/$NAME.bit" ]; then
      echo "  bitstream: $BD/vivado/$NAME.bit"
      vivado -mode batch -nojournal -nolog -source hw/artix7/vivado/collect_report_data.tcl \
          -tclargs "$BD" > "$OUT/logs/${NAME}_report_data.log" 2>&1 || echo "  (report data extraction failed; see logs)"
    else
      echo "  FAILED: $(grep -m1 -E '^ERROR' "$OUT/logs/${NAME}_vivado.log" | cut -c1-200)"; rc=1
    fi
  done
  python3 "$HERE/collect_bitstreams.py" --root "$OUT" || true
  exit $rc ;;

summary)
  python3 "$HERE/collect_bitstreams.py" --root "$OUT" ;;

*)
  sed -n '2,30p' "$0"; exit 2 ;;
esac
