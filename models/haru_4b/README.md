# Haru-4B (full-duplex speech-to-speech)

Bring-up of [higurashi-ai/Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B)
(5.27B, 9 languages, Apache-2.0): one model that listens and speaks at the same time.
Every 133 ms frame (3200 samples @ 24 kHz) it takes one frame of the user's audio and
emits one frame of its own audio plus a text token. Weights come from the single
`model.safetensors`; the port follows the upstream PyTorch code
([higurashi-ai/Haru](https://github.com/higurashi-ai/Haru), Apache-2.0, commit `7fe6b76`).

**Status (2026-11-30)** — the whole model runs on the accelerator (U50, 8 engines, 333 MHz,
256-bit AXI). Device time is measured on the board; nothing here is estimated.

| Profile | LM | Frame, device | Frame, wall clock (live) | Quality vs the unquantized model |
| --- | ---: | ---: | ---: | --- |
| `--lm-quant fp4` (4-bit everywhere) | 37.7 ms | 84.8 ms | not re-measured (~93 ms expected) | **not usable**: LM hidden state 4 dB, flow head 6 dB, decoder 14 dB; replies degenerate |
| `--lm-quant int8` (LM, flow head, codec decoder in 8-bit) | 58.3 ms | 110.5 ms | 118.9 ms median, p95 124.9, 1 of 337 frames over 133.3 ms (45 s run) | LM 29 dB, flow head 30 dB, decoder 36 dB; coherent replies |
| 1 engine, fp4 | 224 ms | not re-measured | - | (bring-up only) |

Frame budget is 133.3 ms. Per stage in the int8 profile: encoder 19.6, embed 0.5, LM 58.3,
text head 4.5, flow head 4.6, decoder 22.9 ms. A live frame is ONE device program.

Why int8 costs 22 ms on the LM: a one-row matmul reads every weight once, and the engines
stream weights at ~9 GB/s each (256-bit AXI at 333 MHz). That exactly feeds the 64-lane ALU
with 4-bit weights and half-feeds it with 8-bit ones. No 4-bit subset survives: with the rest
in int8, a single matrix type in FP4 already drops the LM from 29 dB to 23 dB or worse.

Open:
- One LM frame of 39 reads 16 dB at the last two layers against the int8 golden (the GPU's own
  bf16 run loses 15 dB over the same two layers on that frame); the LM gate reports it.
- `max_context` 512 = 68 s of conversation including the prompt. Attention now keeps a
  transposed value cache and adds one column per step (1.6 ms for the 8 layers), but that
  update holds a group's cache in half a URAM bank, so a longer context needs it chunked.
- Starting a conversation replays the prompt position by position (~10 s for 139 positions).
- No demo-server backend yet; nobody has listened to the device audio.

## How the model works

```
user PCM frame t --codec encoder--> user latent[64] --user_audio_proj--+
model latent t (fed back) ---------------------------model_audio_proj--+--> sum [2560]
model text token t (fed back) -----------------------embed_tokens------+
     sum --> Qwen3.5-4B, 32 layers --> hidden [2560]
     hidden --> tied LM head --> text token t+1      (PAD = silent, EOP = about to speak)
     hidden + noise[64] --> MeanFlow MLP head, 1 step --> latent t+1 --codec decoder--> PCM frame t+1
```

| Part | Params | What it is |
| --- | ---: | --- |
| LM | 4206M | Qwen3.5-4B text backbone: 24 Gated DeltaNet layers + 8 full-attention layers (3, 7, .., 31), hidden 2560, MLP 9216, tied embedding 248320 |
| Audio projectors x2 | 13M | `fc1(64->2560) -> RMSNorm -> fc2(2560->2560)`, one for the model's own audio, one for the user's |
| MeanFlow head | 363M | 4-layer adaptive-norm gated-SiLU MLP (ffn 7680), bias-free, one sampling step |
| Codec | 687M | causal VibeVoice acoustic tokenizer: 7 conv stages, channels 32..2048, total stride 3200 |

The text stream is mostly `PAD`; `EOP` marks the frame before the model starts to speak.
The prompt is a ChatML system card (text only) followed by a voice reference clip on the
model's audio stream. There is no turn-taking logic outside the model.

## Layout

- **haru_4b_cpu_reference.py** – CPU/CUDA reference, no hardware: flat op-by-op port of
  the whole pipeline (Gated DeltaNet recurrence, gated GQA with partial RoPE, projectors,
  MeanFlow head, streaming codec, prompt build, DRY + top-k text sampling) plus the host
  plumbing the accelerator path will share. Same RNG draw order as upstream, so a seeded
  run is comparable. `--validate` checks each stage against the upstream `haru` package;
  `--dump-golden` writes per-frame LM inputs, per-layer outputs, hidden states, noise,
  latents and PCM.
- **haru_4b_config.json** – shapes, ops flags, `hw_notes` (the 5-check gate), DRAM bases.
- **haru_4b_requirements.txt** – host deps.
- **haru_4b_bin/** – golden + reply wav (generated, not committed).
- **haru_4b_test.py** – the ACCELERATOR path. Six compiled programs with fixed DRAM
  buffers between them; a live frame is ENC -> EMBED -> LM -> TEXT -> FLOW -> DEC:

  | Program | Does | Built from |
  | --- | --- | --- |
  | ENC | user PCM frame -> latent mean (+ sampling noise) | 7 conv stages, lowered to matmuls |
  | EMBED | token embedding + both audio projectors -> LM input | bf16 matmuls + RMSNorm |
  | LM | 32 layers -> hidden state | forked from `models/qwen3.5_2b` |
  | TEXT | hidden -> 248320 logits | FP4 tied embedding, logits read back |
  | FLOW | hidden + noise -> next audio latent | FP4 MLP, one MeanFlow step |
  | DEC | latent -> PCM frame | mirror of ENC |

  What stays on the host: the embedding-table row lookup, noise draws, text sampling
  (DRY, top-k, the float32 PAD/EOP pair) and audio I/O. The device text head is FP4 and too
  coarse to sample from directly, so it also emits a candidate map (per-slot maxima of the
  logits); the host recomputes the logits of the best `--text-rerank` slots' tokens in
  float32 from the hidden state before sampling, as upstream does for PAD/EOP.
  `--mode golden` (default) checks every stage against the CPU golden with its own
  SNR gate; `--mode live` is the free-running duplex loop (prints wall-clock per frame);
  `--mode profile` times each LM op (works with `--engines 8`); `--lm-only` keeps the other
  stages on the host.

## Usage (repo root)

```bash
pip install -r models/haru_4b/haru_4b_requirements.txt

# CPU/CUDA reference (no board); apex.wav plays the user
python models/haru_4b/haru_4b_cpu_reference.py --stereo
python models/haru_4b/haru_4b_cpu_reference.py --device cpu --audio user.wav --reference voice.wav
python models/haru_4b/haru_4b_cpu_reference.py --dump-golden          # haru_4b_bin/cpu_golden.npz

# against upstream (needs: git clone https://github.com/higurashi-ai/Haru && pip install -e Haru/haru)
python models/haru_4b/haru_4b_cpu_reference.py --validate             # exit 0 iff every stage matches

# FPGA, 4-bit profile (bring-up): golden that matches the device, then every stage
python models/haru_4b/haru_4b_cpu_reference.py --device-exact --dump-golden --stereo --speak-first \
    --reference models/test_samples/apex.wav --system-prompt "$(cat card.txt)"
python models/haru_4b/haru_4b_test.py --device alveo --dev xdma0                 # 1 engine
python models/haru_4b/haru_4b_test.py --device alveo --dev xdma0 --engines 8
python models/haru_4b/haru_4b_test.py --device alveo --dev xdma0 --engines 8 --mode profile

# FPGA, 8-bit quality profile (8 engines only): its own golden, checks, live loop
python models/haru_4b/haru_4b_cpu_reference.py --device-exact --lm-quant int8 --dump-golden \
    --golden-out models/haru_4b/haru_4b_bin/cpu_golden_int8.npz --stereo --speak-first \
    --reference models/test_samples/apex.wav --system-prompt "$(cat card.txt)"
python models/haru_4b/haru_4b_test.py --device alveo --dev xdma0 --engines 8 --lm-quant int8
python models/haru_4b/haru_4b_test.py --device alveo --dev xdma0 --engines 8 --lm-quant int8 \
    --mode live --audio user.wav --reference voice.wav --system-prompt "$(cat card.txt)" --stereo
```

The golden must come from `--device-exact` with the same `--lm-quant`: the device multiplies
by quantized weights and uses its own GELU form, so any other golden measures those
differences, not correctness. The first FPGA run quantizes into `haru_4b_bin/params*.bin`
and `stages*.bin`; both are reused afterwards. Bisect switches (environment): `HARU_REC`
= fused | broadcast | legacy (recurrence path), `HARU_CODEC_GELU` / `_RMS` / `_FUSE` / `_COLS`
(codec paths), `HARU_HOSTPROF=1` / `HARU_CPROFILE=1` (host profile of the live loop).

## How the codec is lowered

Tensors are channels-last `[time rows, channels]`. Stage 0 has 32 channels and is padded
to 64 lanes (RMSNorm runs over the padded row with `eps * 32/64` and gain `/ sqrt(2)`).

| Layer | On the device |
| --- | --- |
| depthwise causal conv k7 | 7 shifted eltwise multiplies by a per-channel tile, accumulated in SRAM with bias and residual |
| RMSNorm | eps-padded RMS, batched per round in URAM; gains folded into the neighbouring weights in the bf16 stages |
| fc1 / fc2 | matmul with bias; FP4 at >= 4M elements (stages with 1024 / 2048 channels), else bf16 |
| GELU | `max(x,0) + m * exp(R(m))`, `m = -abs(x)`, R a cubic: 13 wide ops, MAXPOOL for the max and per-lane EXP (max error 2.9e-4; the fused hardware quick-GELU is 2.0e-2 and measured 16 dB worse end to end) |
| strided conv (kernel 2s, stride s) | two matmuls over s-row blocks: `Wa . block[j] + Wb . block[j+1]` |
| transposed conv (kernel 2s, stride s) | two matmuls: `Wcur . x[t] + Wprev . x[t-1]` |
| PCM stem / head | 64 samples per row: the host writes 50 x 128 values and reads 3200 samples per frame |

Every conv keeps its left context in a persistent DRAM buffer that is shifted at the end
of the frame. All of these identities were checked against `torch` convolutions with
random weights in float64 (~300 dB) before any device code was written.

Default precision is bf16 on CUDA (the released dtype, ~11 GB) and fp32 on CPU (~21 GB RAM);
`--dtype fp32 --device cpu` is the cleaner oracle. `--validate` passes at >= 60 dB per stage
in fp32 and >= 25 dB in bf16, plus matching next-token argmax.

## Hardware obligations (from the 5-check gate)

| Check | Status |
| --- | --- |
| innermost /64 | hidden 2560, MLP 9216, vocab 248320, conv_dim 8192, head ffn 7680, latent 64 ok; `in_proj_a/b` N=32 -> pad 64; codec stage-0 channels 32 -> pad 64 |
| sub-64 splits | partial RoPE = two 32-lane halves of the first 64 lanes (qwen3.5_2b split-64 path); `q_proj` is `[q, gate]` per head, both 256 |
| DRAM | FP4: LM layers 1.77 GiB + LM head 0.31 + flow head 0.18 = 2.26 GiB. Codec 1.28 GiB bf16 / 0.34 GiB FP4 does not fit beside it in bf16 on a 4 GiB map |
| URAM roles | A = activations, B = weights; the delta-rule state x key products are the known exception |
| runtime shapes | live frames are T=1; prompt length is data-dependent -> replay the T=1 program per position under a `max_context` cap; KV cache 33 KB/position |

## What is new relative to models/qwen3.5_2b

The backbone is the same hybrid family, so that port is the starting point for the LM.
Differences that need code, not just config:

1. **`num_v_heads` (32) = 2 x `num_k_heads` (16)** in the linear-attention layers: q and k
   are shared by value-head pairs. `qwen3.5_2b_test.py` asserts they are equal.
2. **Input is a sum of three streams**, not a token lookup, and two of them come from the
   audio projectors.
3. **Output is the hidden state**, consumed by the text head *and* the flow head; text
   sampling is temperature / top-k / DRY with float32 PAD/EOP logits, not HW argmax.
4. **State lives for the whole conversation** (thousands of frames): delta-rule memory
   drift in bf16 and KV-cache growth are open questions a 128-token LLM run never hits.
5. **Codec**: 1-D causal convs with per-layer streaming context, exact GELU, 32-channel
   first stage. Nothing in the repo runs this stack yet.

## What made it fast (measured, 8 engines unless noted)

| Change | Effect |
| --- | --- |
| Attention on the current rows only (was all 512 query rows) | LM 1732 -> 555 ms on 1 engine |
| Delta-rule state update as per-row scalar broadcasts (LALU := delta[i] by a dot product with an eye(64) row, then MUL_BROADCAST of the key row) instead of two lane-0 scatters and a K=64 matmul | 122 -> 22 ms on 1 engine |
| One state load and one state store per head per step (decay written straight into URAM_B, matvecs read it there) | recurrence 4.7 -> ~2.5 ms |
| Heads, attention query heads, codec time rows and every quantized matmul split over the engines | 5.9x at 8 engines |
| Codec: native GELU, batched RMSNorm, URAM-resident FFN, column split for few-row stages | encoder 29.1 -> 19.4, decoder 30.0 -> 20.4 ms |
| Attention: persistent transposed value cache, one new column per step (was a full re-transpose per call) | 4.6 -> 1.6 ms |
| One device program per live frame, one host write, candidate map instead of 497 KB of logits | wall 130 -> 119 ms (int8) |

Things that did NOT work: quick-GELU in the codec (-16 dB); stacking the a/b gate
projections into one N=64 matmul (wrong on rare frames on hardware, 12 dB); any 4-bit
weights in the LM, flow head or decoder.
