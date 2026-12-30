"""Servo health check for the SO-101 follower. Usage: source ./env.sh && python servo_check.py [--nudge]
Reads torque / voltage / status / position / current of all 6 servos; --nudge moves wrist_roll 4 deg and back.
A status of 1 = latched voltage fault (servos answer but do not drive): power-cycle the servo 12 V."""
import os, sys, time
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors import Motor, MotorNormMode
names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
bus = FeetechMotorsBus(os.environ["FOLLOWER_PORT"], {n: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, n in enumerate(names)}, calibration=None)
bus.connect(handshake=False)
for r in ["Torque_Enable", "Present_Voltage", "Present_Temperature", "Status", "Present_Position", "Goal_Position", "Present_Current"]:
    print(f"{r:20s}", {n: bus.read(r, n, normalize=False) for n in names})
st = {n: bus.read("Status", n, normalize=False) for n in names}
print("status:", "all clear" if not any(st.values()) else f"FAULT flags {st} -> power-cycle the servo 12 V")
if "--nudge" in sys.argv:
    m = "wrist_roll"
    bus.write("Torque_Enable", m, 1, normalize=False); time.sleep(0.1)
    p0 = bus.read("Present_Position", m, normalize=False)
    bus.write("Goal_Position", m, p0 + 50, normalize=False); time.sleep(0.5)
    p1 = bus.read("Present_Position", m, normalize=False)
    bus.write("Goal_Position", m, p0, normalize=False); time.sleep(0.5)
    print(f"nudge: {p0} -> {p1} -> {bus.read('Present_Position', m, normalize=False)}  ({'MOVES' if abs(p1 - p0) > 20 else 'DOES NOT MOVE'})")
bus.disconnect(disable_torque=False)
