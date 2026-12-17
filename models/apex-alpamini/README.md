# apex-alpamini (and alpamini)

Two compressed variants of NVIDIA's Alpamayo 2 Edge driving model, running the whole model on the
unified engine (1..N engines). Both are thin layers over `models/alpamayo2_edge/alpamayo2_edge_test.py`,
which holds the engine class, the DRAM map and the vision / projector / prefill / expert emitters.

| Variant | Config | FPGA path | Host reference | Weights |
| --- | --- | --- | --- | --- |
| alpamini | `alpamini_config.json` | `alpamini_test.py` | `alpamini_cpu_reference.py` | `huggingface.co/Rohit-R-Rao/alpamini` |
| apex-alpamini | `apex_alpamini_config.json` | `apex_alpamini_test.py` | `apex_alpamini_cpu_reference.py` | `apex-alpamini.safetensors` (`--weights` or `APEX_ALPAMINI_WEIGHTS`, default `~/apex-alpamini-release`) |

What changes from Alpamayo 2 Edge (details in each file's docstring):

- **alpamini:** 72-lane vision heads with per-block adapters, 75% of the past-frame image tokens
  dropped from the prompt, and reasoning as one non-causal pass over 40 learned slots (rank-128
  LoRA on the 4-bit LM) instead of a token loop. Vision through the slot pass is one instruction
  stream and one launch.
- **apex-alpamini:** alpamini refit for this accelerator. 64-lane vision heads with the hardware
  GELU, a 3x3 merge projector for the side and rear cameras, an LM MLP of 6144, and every linear
  stored in IF4 (int4 or FP4 per 64-weight block). The file's LM codes are repacked into the
  device's IF4 bytes without re-quantizing, so the device and the reference hold the same weights.

## Run on the FPGA

From the repo root (paths resolve from the script, so any directory works):

```bash
pip install torch numpy safetensors tokenizers huggingface_hub pillow
export APEX_ALPAMINI_WEIGHTS=/path/to/apex-alpamini.safetensors
python models/apex-alpamini/apex_alpamini_test.py                # apex-alpamini, every engine
python models/apex-alpamini/apex_alpamini_test.py --engines 1    # single engine
python models/apex-alpamini/alpamini_test.py                     # alpamini, every engine
```

Both also need NVIDIA's `nvidia/Alpamayo2-Edge` checkpoint at the pinned revision (tokenizer,
configs and the weights the variants share), downloaded from Hugging Face on first use; log in
with an account that has access, or pass `--model-dir` for a local copy.
The input is synthetic by default (the two sample photos in `models/test_samples` as 22 frames);
`--inputs packed.safetensors` takes a real sample.

Each run compares every stage against the host reference and prints the trajectory SNR.

Measured at 8 engines, 333 MHz:

| Model | Full plan | Closed loop, 10 Hz, frame cache |
| --- | --- | --- |
| Alpamayo 2 Edge (native port) | 69.1 s | not measured at 10 Hz |
| alpamini | 31.8 s | not measured |
| apex-alpamini | 27.5 s | 17.0 s median (vision 4.6, prefill + slots 10.4, expert 1.9) |

## Closed loop in AlpaSim

The AlpaSim driver plugin lives in `models/alpamayo2_edge/sim/`. `A2E_MODEL=apex` selects
apex-alpamini (`apex_device.py`) instead of Alpamayo 2 Edge. Install the plugin into AlpaSim's
driver venv once:

```bash
cd ~/alpasim && uv pip install --python .venv/bin/python --no-deps -e ~/unified-engine/models/alpamayo2_edge/sim
```

With AlpaSim 0.197 or newer, also comment out AlpaSim's own `alpamayo2_edge` entry point in
`src/driver/pyproject.toml`. The runner then uses the `apex_edge` driver config, because
AlpaSim ships its own config under the `alpamayo2_edge` name.

```bash
S=models/alpamayo2_edge/sim
# apex-alpamini on the FPGA, frame cache on, 10 Hz plans, the release runtime's start noise
A2E_NOISE=release MODEL=apex BACKENDS=cached PLAN_HZ=10 $S/run_closed_loop.sh 5894f7
# the same model on the GPU
A2E_NOISE=release MODEL=apex BACKENDS=host PLAN_HZ=10 $S/run_closed_loop.sh 5894f7
# NVIDIA's original model on the GPU (token table in host memory to fit 12 GB next to the renderer)
A2E_REF_EMBED_CPU=1 MODEL=edge BACKENDS=stock PLAN_HZ=10 $S/run_closed_loop.sh 5894f7
```

Set `ALPASIM` to the AlpaSim checkout (default `~/alpasim`) and `OUT` to the output directory.
`COOLDOWN` (default 15 s) idles the board between plans.

After a run:

| Tool | What it does |
| --- | --- |
| `gt_snr.py <run>.plans` | Replays every saved FPGA plan on the GPU with the same inputs and seed, and scores the board's trajectory against it (writes `<run>.gt_snr.json`) |
| `compare_sim_runs.py RUN_A RUN_B` | Where two drives of one scene split, and their driving metrics |
| `side_by_side_video.py A "name" "sub" B "name" "sub" out.mp4` | 1920x1080 video of two runs: front camera with plans, nav, reasoning, bird's-eye map, five cameras and live metrics |
| `six_cam_video.py <run>` | All six cameras and the map for one run |

Run the video tools with AlpaSim's Python (`~/alpasim/.venv/bin/python`).

Noise: the action expert's trajectory depends strongly on its start noise. `A2E_NOISE=release`
draws it the way the published `apex_alpamini` runtime does (CUDA generator, seed 0 every plan),
so a drive matches one made with the published runtime. Without it, the noise is drawn on the
CPU with seed `SEED + plan index`.
