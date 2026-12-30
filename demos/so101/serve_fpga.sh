#!/usr/bin/env bash
# Serve a VLA policy from the FPGA on this Pi (terminal 1). Then in terminal 2: ./rollout.sh local
#   ./serve_fpga.sh            -> smolvla2 = models/x14_all  (SmolVLA x14, all 420 demos, step 10000; default)
#   ./serve_fpga.sh pi0.5      -> pi0.5    = models/x88_lid  (pi0.5 x88 lid policy)
# Raw folder names still work (x14_lid, x14_far, ...). The deployment name stays x14_lid for the client either way.
# Extra --args go to lerobot-policy-server.
set -euo pipefail
cd /home/apex/so101
source ./env.sh
MODEL=${MODEL:-smolvla2}
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then MODEL=$1; shift; fi
case "$MODEL" in smolvla2) MODEL=x14_all ;; pi0.5) MODEL=x88_lid ;; esac   # display names -> model folders
MDIR=/home/apex/Desktop/unified-engine/models/$MODEL
BIN=$(ls -d "$MDIR"/x*_lid_bin 2>/dev/null | head -1 || true)   # x14_lid_bin or x88_lid_bin, whichever the family uses
[ -n "$BIN" ] || { echo "!! no compiled bins for model '$MODEL' ($MDIR); available: $(ls -d /home/apex/Desktop/unified-engine/models/x*_*/x*_lid_bin 2>/dev/null | xargs -n1 dirname | xargs -n1 basename | xargs)" >&2; exit 1; }
HOLD=$(fuser /dev/xdma0_user 2>/dev/null | xargs || true)
[ -z "$HOLD" ] || { echo "!! FPGA held by PID $HOLD" >&2; exit 1; }
echo "serve_fpga: MODEL=$MODEL  bins=$BIN"
export X14_MODEL=$MODEL
exec python fpga_policy/fpga_policy_server.py "$@"
