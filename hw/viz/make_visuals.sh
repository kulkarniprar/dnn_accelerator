#!/usr/bin/env bash
# Thesis figures: (1) collect every DSE plot into artifacts/figures/, (2) for each finished
# EDGE Artix-7 bitstream (artifacts/hw_builds/artix7/<name>/vivado/<name>.bit), plot real
# post-route resources per layer against FINN's estimates and write the Tcl that colours
# each layer on the floorplan.
# Run on the HOST (needs Vivado 2024.2 in PATH and python3 with matplotlib; no FINN):
#   bash hw/viz/make_visuals.sh                 # all Artix builds with a bitstream
#   BUILDS="a_ours" bash hw/viz/make_visuals.sh
# Output: artifacts/figures/
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${PROJ:-$(cd "$HERE/../.." && pwd)}"
A=$PROJ/artifacts
FIG=$A/figures
HB=$A/hw_builds/artix7
BOARD=Artix7-50T
mkdir -p "$FIG"

echo "==> 1. Collecting plots into $FIG"
n=0
for f in "$A"/dse/stage7/*/*.png "$A"/stage8/joint_*/*.png; do
  [ -f "$f" ] || continue
  d=$(basename "$(dirname "$f")")
  case "$f" in */stage8/*) pre="stage8_${d#joint_}";; *) pre="stage7_$d";; esac
  cp "$f" "$FIG/${pre}__$(basename "$f")"; n=$((n+1))
done
echo "    $n plots"

echo; echo "==> 2. Artix-7 bitstream builds"
LIST=${BUILDS:-$(cd "$HB" 2>/dev/null && for d in */; do [ -f "$d/vivado/${d%/}.bit" ] && echo "${d%/}"; done)}
[ -n "$LIST" ] || echo "    no finished bitstream builds yet (hw/stage9/build_artix.sh)"
for NAME in $LIST; do
  BD=$HB/$NAME
  OUT=$FIG/$NAME
  mkdir -p "$OUT"
  RD=$BD/vivado/report_data
  if [ ! -f "$RD/util_hier.rpt" ]; then
    echo "  [$NAME] extracting Vivado report data"
    vivado -mode batch -nojournal -nolog -source "$PROJ/hw/artix7/vivado/collect_report_data.tcl" \
        -tclargs "$BD" > "$OUT/report_data.log" 2>&1 || { echo "    FAILED (see $OUT/report_data.log)"; continue; }
  fi
  MODEL=$(python3 -c "import json;print(json.load(open('$BD/artix_io.json')).get('model',''))")
  FINAL=$BD/intermediate_models/step_create_stitched_ip.onnx
  MARG=(); [ -f "$FINAL" ] && MARG=(--model "$FINAL")
  S5=$A/dse/stage5/${MODEL}_$BOARD/stage5_report.json
  SARG=(); [ -f "$S5" ] && SARG=(--stage5 "$S5")
  echo; echo "  [$NAME] model $MODEL"
  cp "$BD"/vivado/summary.json "$OUT/" 2>/dev/null
  python3 "$HERE/plot_utilization.py" --util "$RD/util_hier.rpt" --build "$BD" "${SARG[@]}" "${MARG[@]}" \
      --out "$OUT" --title "$NAME (XC7A50T)" | sed 's/^/    /'
  python3 "$HERE/make_layer_colors.py" "${SARG[@]}" "${MARG[@]}" --out "$OUT/color_layers.tcl" | sed 's/^/    /'
done

echo
echo "==> Done: $FIG"
echo "    Floorplan (host, Vivado GUI):"
echo "      vivado artifacts/hw_builds/artix7/<build>/vivado/proj/*.xpr"
echo "      Open Implemented Design, then in the Tcl console: source $FIG/<build>/color_layers.tcl"
echo "      Window > Device, Zoom Fit, screenshot to $FIG/<build>/floorplan.png"
