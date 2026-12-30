# demos/so101: SO-101 arm + FPGA VLA policy demo (versioned copy)

This is the client/server glue that runs on the demo Pi, where it lives in `~/so101` (plus a venv and an
editable lerobot 0.7.0 checkout that are not versioned here). See CES_RUNBOOK.md for start, recompile and
recovery commands. Keep `~/so101` as the live copy and re-sync it here with
`rsync -a --delete --exclude-from=demos/so101/.syncignore ~/so101/ demos/so101/`.

- `fpga_policy/`: lerobot policy plugin (`x14fpga`) whose forward pass is the compiled program on the board
  (works for the x14 SmolVLA and x88 pi0.5 families via `models/<dir>/x*_lid_test.py:open_policy`), the
  checkpoint dir the stock `lerobot-policy-server` loads, and the server yaml.
- `serve_fpga.sh` / `rollout.sh local` / `robot_ui.sh`: server, client, one-page UI (model dropdown: smolvla2, pi0.5).
- `calibration/`: the follower calibration the policies were trained against. Do not recalibrate.
