#!/usr/bin/env python
"""Move the follower to the ces-2 training START POSE and hold it there.

    source ~/so101/env.sh && python ~/so101/reset_pose.py            # moves the arm
    python ~/so101/reset_pose.py --dry-run                            # print only

THE ARM MOVES. Be beside it. Rate-limited to STEP units per tick at 20 Hz, so no joint
can slam. Torque is left ON at the end so the pose holds until the rollout takes over.
Target = mean first frame of datasets/ces-2 (14 episodes). Gripper opens to the demo
aperture first, then the rest of the arm moves.
"""
import os, sys, time

TARGET = {"shoulder_pan": 16.9, "shoulder_lift": -102.1, "elbow_flex": 95.6,
          "wrist_flex": 56.3, "wrist_roll": 6.5, "gripper": 42.6}
STEP, HZ, TOL = 1.0, 20, 1.5   # units per tick, ticks per second, done-tolerance

from lerobot.robots.so_follower import SO101FollowerConfig, SO101Follower

dry = "--dry-run" in sys.argv
cfg = SO101FollowerConfig(port=os.environ["FOLLOWER_PORT"], id=os.environ["FOLLOWER_ID"],
                          cameras={}, disable_torque_on_disconnect=False)
r = SO101Follower(cfg); r.connect(calibrate=False)
try:
    cur = {j: r.get_observation()[j + ".pos"] for j in TARGET}
    print(f"  {'joint':14s} {'now':>7s} {'target':>7s}")
    for j in TARGET: print(f"  {j:14s} {cur[j]:7.1f} {TARGET[j]:7.1f}")
    if dry:
        print("  DRY RUN - nothing moved"); sys.exit(0)

    def goto(goal):
        pos = dict(cur)
        while True:
            done = True
            for j, g in goal.items():
                d = g - pos[j]
                if abs(d) > TOL:
                    done = False
                    pos[j] += max(-STEP, min(STEP, d))
            r.send_action({j + ".pos": v for j, v in pos.items()})
            time.sleep(1.0 / HZ)
            if done: break
        cur.update(pos)

    print("  stage 1: gripper"); goto({**cur, "gripper": TARGET["gripper"]})
    print("  stage 2: arm");     goto(TARGET)
    time.sleep(0.3)
    obs = r.get_observation()
    print("  result:  " + "  ".join(f"{j.split('_')[0][:5]}={obs[j + '.pos']:.1f}" for j in TARGET))
    print("  holding torque. Place the lid, then run the rollout.")
finally:
    r.disconnect()
