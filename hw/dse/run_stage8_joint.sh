#!/usr/bin/env bash
# Stage 8C/8D: joint optimisation for each board, then verification of the selected designs.
# 8C needs only numpy/matplotlib; 8D (VERIFY=1) needs the FINN container.
#
#   bash hw/dse/run_stage8_joint.sh                         # joint optimisation, PYNQ-Z2
#   BOARDS="ZCU104 Pynq-Z2" bash hw/dse/run_stage8_joint.sh  # also ZCU104
#   VERIFY=1 LIMIT=1000 bash hw/dse/run_stage8_joint.sh     # + FINN builds and 1000-image accuracy check
set -uo pipefail
DSE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${PROJ:-$(cd "$DSE/../.." && pwd)}"
S8=$PROJ/artifacts/stage8
BOARDS=${BOARDS:-Pynq-Z2}
VERIFY=${VERIFY:-0}
mkdir -p "$S8/logs"
LOG=$S8/logs/run_stage8_joint_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
rc=0
for B in $BOARDS; do
  echo; echo "==> Stage 8C: joint optimisation on $B"
  python "$DSE/stage8_joint.py" --board "$B" --accuracy "$S8/accuracy.json" \
      --spaces "$S8/config_space" --out "$S8/joint_$B" || { rc=1; continue; }
  if [ "$VERIFY" = 1 ]; then
    echo; echo "==> Stage 8D: verification on $B"
    python "$DSE/stage8_verify.py" --joint "$S8/joint_$B" --board "$B" ${LIMIT:+--limit $LIMIT} || rc=1
  fi
done
echo; echo "==> Done: $([ $rc = 0 ] && echo all OK || echo some steps FAILED)"
echo "    Accuracy      $S8/accuracy.csv"
echo "    Summaries     $S8/joint_*/stage8_summary.md (+ plots)"
[ "$VERIFY" = 1 ] && echo "    Verification  $S8/joint_*/verification/verification.md"
echo "    Log           $LOG"
exit $rc
