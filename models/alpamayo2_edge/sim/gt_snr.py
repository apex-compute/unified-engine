#!/usr/bin/env python3
"""Per-plan SNR of a board drive against the GPU on the very same inputs (no board, GPU only).

    A2E_MODEL=apex python models/alpamayo2_edge/sim/gt_snr.py ~/alpasim/apex_closed_loop_10hz/bc2218_cached.plans

Every plan of a sim drive is saved by edge_policy.py (A2E_DUMP_DIR = <run>.plans: the packed
input, the seed, the board's trajectory and tokens). Each is run again through the model on the
GPU (apex: ApexHostBackend, the published weights) with the same seed, and the board's 64
waypoints are scored against the GPU's:  SNR = 10 log10(sum gpu^2 / sum (board - gpu)^2).
Closed-loop runs on the two devices drift apart, so this is the only like-for-like per-frame score.

Writes <plans dir minus .plans>.gt_snr.json ([{plan, snr_db, tokens_same, max_err_m}], plan order),
which side_by_side_video.py picks up for that run.
"""
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from edge_policy import apex_model  # noqa: E402


def main(plans_dir):
    plans_dir = Path(plans_dir).expanduser()
    files = sorted(plans_dir.glob("plan_*.pt"))
    if apex_model():
        from apex_device import ApexHostBackend
        backend = ApexHostBackend(None, "cuda")
    else:
        from edge_policy import HostReferenceBackend
        backend = HostReferenceBackend(None, "cuda")
    out_path = plans_dir.with_suffix(".gt_snr.json")
    rows = []
    for f in files:
        d = torch.load(f, weights_only=False)
        xyz, _, tokens = backend.run(d["packed"], d["seed"])
        gpu, board = torch.as_tensor(xyz).float().cpu(), d["xyz"].float()
        err = float(((board - gpu) ** 2).sum())
        snr = 10 * math.log10(float((gpu ** 2).sum()) / err) if err > 0 else float("inf")
        same = [int(t) for t in tokens] == [int(t) for t in d["tokens"]]
        rows.append({"plan": int(f.stem.split("_")[1]), "snr_db": round(snr, 2), "tokens_same": same,
                     "max_err_m": round(float((board - gpu).abs().max()), 4)})
        print(f"[gt_snr] {f.stem}: {snr:6.1f} dB, max err {rows[-1]['max_err_m']:.3f} m, tokens {'same' if same else 'DIFFER'}",
              flush=True)
        out_path.write_text(json.dumps(rows))
    s = sorted(r["snr_db"] for r in rows)
    print(f"[gt_snr] {len(rows)} plans: median {s[len(s) // 2]:.1f} dB, min {s[0]:.1f} dB, "
          f"tokens same in {sum(r['tokens_same'] for r in rows)}/{len(rows)} -> {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
