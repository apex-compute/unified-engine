# SO-101 fresh setup (created 2026-11-16). Source this, or use ./calibrate.sh.
# lerobot v0.7.0 from https://github.com/huggingface/lerobot (editable clone in ~/so101/lerobot)
export PATH="$HOME/so101/venv/bin:$PATH"

# Fresh, empty calibration store - the old one in ~/.cache/huggingface/lerobot is not read.
export HF_LEROBOT_CALIBRATION="$HOME/so101/calibration"

# Ports by USB adapter serial (stable across replug/reboot).
# ASSUMED roles - confirm with `lerobot-find-port` and swap the two lines if wrong.
export FOLLOWER_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C82110636-if00
export LEADER_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C4C124466-if00
export FOLLOWER_ID=so101_follower
export LEADER_ID=so101_leader

# Cameras by USB hub port (stable while the plugs stay in the same hub ports).
export CAM_A=/dev/v4l/by-path/platform-xhci-hcd.1-usb-0:1.3:1.0-video-index0   # icspring camera
export CAM_B=/dev/v4l/by-path/platform-xhci-hcd.1-usb-0:1.4:1.0-video-index0   # KD-USB camera

# Fully offline (CES): never touch the Hugging Face hub. Everything loads from local paths.
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
