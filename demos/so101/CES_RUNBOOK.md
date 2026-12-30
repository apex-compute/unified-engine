# SO-101 + FPGA VLA demo: runbook (2026-12-30, for CES)

Everything runs on this Pi with no internet: the policy server, the FPGA, the cameras, the arm and the UI
all talk over local ports (zenoh on 127.0.0.1:7447, UI on :8088). env.sh sets HF_HUB_OFFLINE=1 so lerobot
never calls the Hugging Face hub. The only thing that needs the LAN is opening the UI from another laptop.

## Daily start

    ~/so101/robot_ui.sh                 # one terminal: FPGA policy server + cameras + Start/Stop/Reset
    # browser: http://<pi-ip>:8088  (ip: hostname -I)   or   http://raspberrypi.local:8088

Dropdown models: `smolvla2` (= models/x14_all, SmolVLA x14, 132 ms/decision) and `pi0.5` (= models/x88_lid, 182 ms).
Start = reset pose, then policy. Stop = Ctrl-C to the rollout. Reset = reset pose only.

Two-terminal alternative (same thing without the UI):

    cd ~/so101 && ./serve_fpga.sh            # smolvla2 (default)   or   ./serve_fpga.sh pi0.5
    cd ~/so101 && ./rollout.sh local         # resets pose, 0.25 s replans, EMA blend 50 steps / 0.2, envelope guard off

Knobs in front of rollout.sh: BLEND_STEPS=0 (no EMA), BLEND_W=0.3, STALL_S=0 (no stall watchdog), ENVELOPE_S=2,
MAX_REL=15 (per-step clamp), RESET=0 (skip pose reset), REPLAN_S=0.4. UI_BLEND=0.255 is the UI's blend default.

## Where things live

| what | path |
|---|---|
| client + server glue, UI, scripts, calibration | ~/so101 (venv ~/so101/venv, lerobot 0.7.0 editable in ~/so101/lerobot) |
| lerobot policy plugin that drives the board | ~/so101/fpga_policy (x14fpga/, ckpt/, server_x14fpga.yaml) |
| engine + compiled models | ~/Desktop/unified-engine (branch vla-demos), models/{x14_lid,x14_far,x14_all,x88_lid} |
| weight packages (inputs to compile) | ~/x14_lid ~/x14_far ~/x14_all ~/x88_lid (config.json, model.safetensors, golden, stats) |
| compiled bins (not in git, ~400 MB each) | models/<dir>/x14_lid_bin or x88_lid_bin |
| run logs | ~/so101/logs/rollout_*.csv, compile_<model>.log (the UI reads ms/decision from these) |

A versioned copy of ~/so101 (minus venv, lerobot, datasets, logs) is in the engine repo under demos/so101/.
The live copy is ~/so101; after editing there, re-sync with:  rsync -a --delete --exclude-from=demos/so101/.syncignore ~/so101/ demos/so101/

## Recompiling a model (needed when a model's *_test.py / *_cpu_reference.py / *_config.json changes, or bins are lost)

    cd ~/so101 && source ./env.sh && cd ~/Desktop/unified-engine
    python models/x14_all/x14_lid_test.py --dev xdma0 --engines max 2>&1 | tee ~/so101/logs/compile_x14_all.log   # smolvla2
    python models/x88_lid/x88_lid_test.py --dev xdma0 --engines max 2>&1 | tee ~/so101/logs/compile_x88_lid.log   # pi0.5
    python models/x14_far/x14_lid_test.py --dev xdma0 --engines max 2>&1 | tee ~/so101/logs/compile_x14_far.log
    python models/x14_lid/x14_lid_test.py --dev xdma0 --engines max 2>&1 | tee ~/so101/logs/compile_x14_lid.log

~15 s each (1.5 s weights, 11 s compile, 6 timed runs). Must end with `PASS`. The board must be free (no server, no UI).
A stale bin fails fast at server start with "bins were made by different source; run ... without --run-from-bin".
New weights for an existing family: copy the model dir (test.py, cpu_reference.py, config.json), point
`paths.package_dir` in the config at the new package, compile, then add the display name to
~/so101/serve_fpga.sh (case line) and ~/so101/robot_ui.py (MODELS dict).

Local engine edit to keep: user_dma_core.py has the HW-version assert commented out (board runs an older
bitstream than the pulled code expects). Do not flash the board.

## Recovery

FPGA reads 0xffffffff ("Reserved HW_INFO activation SRAM size 11"): the card is enumerated but its PCIe config
was reset (setpci -s 0001:01:00.0 COMMAND shows 0000). Re-enumerate, no reboot needed:

    echo 1 | sudo tee /sys/bus/pci/devices/0001:01:00.0/remove; echo 1 | sudo tee /sys/bus/pci/rescan
    lspci -d 10ee: && ls /dev/xdma0_user

FPGA absent from lspci after a boot ("link down" in dmesg): the card was not configured when the Pi booted.
With the card powered and DONE lit:  sudo reboot   (or rebind: echo 1000110000.pcie | sudo tee /sys/bus/platform/drivers/brcm-pcie/unbind, then .../bind).

Arm does not move, stall counter climbs, state frozen: servos latched a voltage fault (status register 1,
zero current). Unplug the servo 12 V for 10 s and replug. Check:  source ./env.sh && python servo_check.py --nudge
(status must be 0 on all six and the nudge must say MOVES). The arm should feel stiff with torque on.

Motor I/O error on all 6 motors: USB to the servo board dropped. Replug, restart the rollout.
Cameras "Failed to open": the camera preview or another process holds them (./cameras.sh stop).
