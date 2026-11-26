#!/usr/bin/env bash
# Thesis figures: (1) collect every plot made so far, (2) for each finished bitstream build,
# export Vivado reports + block diagram and plot real-vs-estimated resources per layer,
# and write the Tcl that colors each layer on the floorplan.
# Run INSIDE the FINN container (Vivado is available there):
#   bash hw/viz/make_visuals.sh                 # all builds with a bitstream
#   BUILDS="z_ours" bash hw/viz/make_visuals.sh
# Output: artifacts/figures/
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${PROJ:-$(cd "$HERE/../.." && pwd)}"
A=$PROJ/artifacts
FIG=$A/figures
HB=$A/hw_builds
FB=${FINN_BUILD_DIR:-${FINN_HOST_BUILD_DIR:-${PROJ%%/Projects/*}/finn_builds}}
mkdir -p "$FIG"

echo "== 1. collecting existing plots -> $FIG"
n=0
for f in "$A"/dse/stage7/*/*.png "$A"/stage8/joint_*/*.png; do
  [ -f "$f" ] || continue
  d=$(basename "$(dirname "$f")")
  case "$f" in */stage8/*) pre="stage8_${d#joint_}";; *) pre="stage7_$d";; esac
  cp "$f" "$FIG/${pre}__$(basename "$f")"; n=$((n+1))
done
echo "   $n plots"

echo "== 2. bitstream builds"
LIST=${BUILDS:-$(cd "$HB" && for d in */ */*/; do ls "$d"bitfile/*.bit >/dev/null 2>&1 && echo "${d%/}"; done)}
[ -n "$LIST" ] || echo "   no finished bitstream builds yet"
for NAME in $LIST; do
  BD=$HB/$NAME
  OUT=$FIG/$NAME
  mkdir -p "$OUT"
  BOARD=$(python3 -c "import json;print(json.load(open('$BD/stage4b_step_log.json'))['board'])")
  MODEL=$(python3 -c "import json;print(json.load(open('$BD/stage4b_step_log.json'))['model'])")
  case "$BOARD" in ZCU104) PART=xczu7ev ;; Pynq-Z2) PART=xc7z020 ;; *) PART="" ;; esac
  # the Vivado project of this build: right FPGA part AND an implemented bitstream; newest first
  FINAL=$BD/intermediate_models/step_synthesize_bitfile.onnx
  # the Vivado project whose implemented bitstream is byte-identical to this build's .bit
  # (FINN copies it out of the project), restricted to the right FPGA part
  BIT=$(ls "$BD"/bitfile/*.bit 2>/dev/null | head -1)
  SUM=$(md5sum "$BIT" | cut -d' ' -f1)
  XPR=""
  for p in $(ls -td "$FB"/vivado_zynq_proj_* 2>/dev/null); do
    x=$(ls "$p"/*.xpr 2>/dev/null | head -1); [ -f "$x" ] || continue
    [ -z "$PART" ] || grep -q "$PART" "$x" || continue
    for b in "$p"/*.runs/impl_1/*.bit; do
      [ -f "$b" ] && [ "$(md5sum "$b" | cut -d' ' -f1)" = "$SUM" ] && { XPR=$x; break 2; }
    done
  done
  [ -n "${XPR_OVERRIDE:-}" ] && XPR=$XPR_OVERRIDE
  [ -f "$XPR" ] || { echo "   [$NAME] no implemented $BOARD Vivado project found under $FB (set XPR_OVERRIDE=<path.xpr>)"; continue; }
  echo "   [$NAME] project $XPR"
  echo "$XPR" > "$OUT/vivado_project.txt"
  vivado -mode batch -nojournal -nolog -source "$HERE/export_vivado.tcl" -tclargs "$XPR" "$OUT" > "$OUT/export.log" 2>&1 \
    || { echo "   [$NAME] Vivado export failed, see $OUT/export.log"; continue; }
  cat "$OUT/summary.txt" | sed 's/^/      /'
  # model/board -> Stage 5 report for the node -> layer mapping
  case "$MODEL" in
    *simplecnn_mixed*) S5=$A/dse/stage5/simplecnn_mixed_conv4_int4_$BOARD/stage5_report.json ;;
    *)                 S5=$A/dse/stage5/simplecnn_int8_$BOARD/stage5_report.json ;;
  esac
  MARG=(); [ -f "$FINAL" ] && MARG=(--model "$FINAL")
  python3 "$HERE/plot_utilization.py" --util "$OUT/utilization_hier.rpt" --build "$BD" --stage5 "$S5" "${MARG[@]}" \
      --out "$OUT" --title "$NAME ($BOARD)" | sed 's/^/      /'
  python3 "$HERE/make_layer_colors.py" --stage5 "$S5" "${MARG[@]}" --out "$OUT/color_layers.tcl" | sed 's/^/      /'
done

echo
echo "== done: $FIG"
echo "Floorplan (needs the Vivado GUI, on the host):"
echo "  source /tools/Xilinx/Vivado/2024.2/settings64.sh && vivado \$(cat $FIG/<build>/vivado_project.txt)"
echo "  Flow Navigator > Open Implemented Design; Tcl console: source $FIG/<build>/color_layers.tcl"
echo "  Window > Device, zoom to fit, then screenshot (Shift+PrtSc in Ubuntu) -> $FIG/<build>/floorplan.png"
