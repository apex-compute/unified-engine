# Activation SRAM depth: full / half / quarter

Results of PR #343. Every unified-engine model runs on full (4096-row), half and quarter activation-SRAM banks. The layout follows the depth HW_INFO reports, and full-depth programs are unchanged.

## Pass counts

The model set is the unified-engine nightly's, run with `model_auto_test.py --engines max --shuffle-seed 20261215 --continue-on-fail` and the final code.

| Board | full | half (real RTL) | quarter (real RTL) |
|---|---|---|---|
| Kintex-7 (2 engines, 213.2 MHz); 13 entries need 8 engines | 27/27 | 27/27 | 27/27 |
| Alveo U50 (8 engines, 333.3 MHz); dpdfnet ×2 are not run by the harness | 38/38 | 38/38 | 38/38 |

Before this PR, a half-depth Kintex-7 passed 5/27.

## Performance (speed vs full, geomean over stages)

Each board was measured on one full-depth bitstream (nightly `affbf11f`), with `ANDROMEDA_SRAM_SIZE` limiting the depth. Only the SRAM the driver uses changes between columns.

| Board | Stages | half | quarter |
|---|---|---|---|
| Kintex-7 | decode / denoise / generator | −0.5 % | −2.7 % (worst −8.6 %) |
| Kintex-7 | prefill / vision / encoder | −3.0 % (worst −8.1 %) | −10.1 % (worst −20.9 %) |
| U50 | decode / denoise | −0.6 % | −2.0 % (worst −8.5 %) |
| U50 | prefill / vision / encoder | −3.1 % (worst −6.8 %) | −9.9 % (worst −17.6 %) |

Per model, GFLOP/s or seconds where a stage reports no FLOP count. The tables below were measured before the last fixes:
- **yolo26s and yolo26n** show FAIL on half / quarter only because that run came before the sub-vector-chunk fix. They pass on the real half and quarter bitstreams.
- **verapulse half / quarter** is the rerun with depth-tagged bins.

### Kintex-7
<!-- sram-depth-table:begin -->
| model | stage | full | half | quarter | half vs full | quarter vs full |
|---|---|---|---|---|---|---|
| act | result | PASS | PASS | PASS |  |  |
|  | act (resnet x2cam + en (GFLOP/s) | 45.10 | 43.30 | 39.00 | -4.0% | -13.5% |
| flux2_klein_4b | result | PASS | PASS | PASS |  |  |
|  | text_encoder (GFLOP/s) | 50.10 | 47.60 | 41.10 | -5.0% | -18.0% |
|  | dit (4 steps) (GFLOP/s) | 51.50 | 49.00 | 43.00 | -4.9% | -16.5% |
| flux2_klein_4b_vae | result | PASS | PASS | PASS |  |  |
|  | text_encoder (GFLOP/s) | 50.10 | 47.60 | 41.10 | -5.0% | -18.0% |
|  | dit (4 steps) (GFLOP/s) | 51.50 | 49.00 | 43.00 | -4.9% | -16.5% |
|  | vae (GFLOP/s) | 92.60 | 92.10 | 89.10 | -0.5% | -3.8% |
| gemma3 | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 46.00 | 45.90 | 45.80 | -0.2% | -0.4% |
|  | decode (GFLOP/s) | 37.60 | 37.90 | 37.30 | +0.8% | -0.8% |
| gemma4_e2b | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 45.40 | 43.40 | 40.10 | -4.4% | -11.7% |
|  | prefill (GFLOP/s) | 49.00 | 47.10 | 41.90 | -3.9% | -14.5% |
|  | decode (GFLOP/s) | 33.20 | 32.90 | 32.30 | -0.9% | -2.7% |
| gemma4_e2b_run_from_bin | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 45.40 | 43.40 | 40.10 | -4.4% | -11.7% |
|  | prefill (GFLOP/s) | 49.00 | 47.10 | 41.90 | -3.9% | -14.5% |
|  | decode (GFLOP/s) | 33.20 | 32.90 | 32.30 | -0.9% | -2.7% |
| gemma4_e4b | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 45.40 | 43.40 | 40.10 | -4.4% | -11.7% |
|  | prefill (GFLOP/s) | 49.20 | 45.90 | 40.80 | -6.7% | -17.1% |
|  | decode (GFLOP/s) | 32.50 | 32.20 | 31.40 | -0.9% | -3.4% |
| gemma4_e4b_run_from_bin | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 45.40 | 43.40 | 40.10 | -4.4% | -11.7% |
|  | prefill (GFLOP/s) | 49.20 | 45.90 | 40.80 | -6.7% | -17.1% |
|  | decode (GFLOP/s) | 32.50 | 32.20 | 31.40 | -0.9% | -3.4% |
| kokoro | result | PASS | PASS | PASS |  |  |
|  | 1: PL-BERT encoder (GFLOP/s) | 21.30 | 20.70 | 19.00 | -2.8% | -10.8% |
|  | 2: Prosody / duration (GFLOP/s) | 5.20 | 5.20 | 5.00 | +0.0% | -3.8% |
|  | 3: F0 / N prediction (GFLOP/s) | 7.30 | 7.20 | 6.90 | -1.4% | -5.5% |
|  | 4: TextEncoder (GFLOP/s) | 12.50 | 12.50 | 11.80 | +0.0% | -5.6% |
|  | 5a: Decoder front (GFLOP/s) | 12.60 | 11.80 | 10.90 | -6.3% | -13.5% |
|  | 5b-5d: Generator (GFLOP/s) | 14.30 | 14.30 | 14.00 | +0.0% | -2.1% |
| llama3.2_1b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 38.60 | 38.60 | 38.50 | +0.0% | -0.3% |
|  | decode (GFLOP/s) | 39.60 | 39.60 | 39.60 | +0.0% | +0.0% |
| llama3.2_3b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 25.20 | 23.50 | 21.20 | -6.7% | -15.9% |
|  | decode (GFLOP/s) | 25.80 | 25.80 | 25.80 | +0.0% | +0.0% |
| locateanything_3b | result | PASS | PASS | PASS |  |  |
|  | vision (s) | 9.50 s | 10.00 s | 11.20 s | -5.0% | -15.2% |
|  | connector (GFLOP/s) | 23.50 | 21.60 | 18.60 | -8.1% | -20.9% |
|  | prefill (GFLOP/s) | 24.10 | 23.60 | 21.10 | -2.1% | -12.4% |
|  | decode (GFLOP/s) | 18.00 | 17.60 | 16.80 | -2.2% | -6.7% |
| mobilenetv2_224 | result | PASS | PASS | PASS |  |  |
|  | full_fused (GFLOP/s) | 21.20 | 21.20 | 21.00 | +0.0% | -0.9% |
| mobilenetv2_ssd | result | PASS | PASS | PASS |  |  |
|  | full_fused (GFLOP/s) | 22.00 | 21.90 | 21.70 | -0.5% | -1.4% |
| mobilesam | result | PASS | PASS | PASS |  |  |
|  | image_encoder (GFLOP/s) | 19.50 | 19.30 | 19.10 | -1.0% | -2.1% |
|  | mask_decoder_x1 (GFLOP/s) | 5.80 | 5.80 | 5.80 | +0.0% | +0.0% |
| moonshine | result | PASS | PASS | PASS |  |  |
|  | stem+encoder+cross_kv (GFLOP/s) | 44.00 | 43.00 | 40.10 | -2.3% | -8.9% |
|  | decode_17_steps (GFLOP/s) | 3.90 | 3.90 | 3.80 | +0.0% | -2.6% |
| parakeet | result | PASS | PASS | PASS |  |  |
|  | mel+subsampling (GFLOP/s) | 2.80 | 2.70 | 2.60 | -3.6% | -7.1% |
|  | encoder_24L (GFLOP/s) | 46.70 | 46.50 | 43.40 | -0.4% | -7.1% |
|  | decoder_33_steps (GFLOP/s) | 3.90 | 3.90 | 3.70 | +0.0% | -5.1% |
| pi05 | result | PASS | PASS | PASS |  |  |
|  | vision (3 slots) (GFLOP/s) | 47.30 | 44.80 | 39.70 | -5.3% | -16.1% |
|  | prefix (832 tok) (GFLOP/s) | 55.00 | 53.10 | 45.40 | -3.5% | -17.5% |
|  | denoise (10 steps) (GFLOP/s) | 35.40 | 34.90 | 33.20 | -1.4% | -6.2% |
| qwen2.5_vl_3b | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 47.50 | 45.80 | 41.10 | -3.6% | -13.5% |
|  | prefill (GFLOP/s) | 50.40 | 48.90 | 43.90 | -3.0% | -12.9% |
|  | decode (GFLOP/s) | 40.40 | 40.60 | 40.60 | +0.5% | +0.5% |
| qwen3.5_2b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 16.20 | 16.10 | 15.60 | -0.6% | -3.7% |
|  | decode (GFLOP/s) | 16.20 | 16.10 | 15.60 | -0.6% | -3.7% |
| qwen3.5_2b_vlm | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 22.70 | 22.40 | 21.20 | -1.3% | -6.6% |
|  | prefill (GFLOP/s) | 15.30 | 15.20 | 14.70 | -0.7% | -3.9% |
|  | decode (GFLOP/s) | 15.30 | 15.20 | 14.70 | -0.7% | -3.9% |
| qwen3_0.6b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 23.00 | 22.60 | 21.50 | -1.7% | -6.5% |
|  | decode (GFLOP/s) | 24.10 | 24.00 | 24.10 | -0.4% | +0.0% |
| qwen3_1.7b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 24.30 | 23.80 | 21.60 | -2.1% | -11.1% |
|  | decode (GFLOP/s) | 16.80 | 16.80 | 16.40 | +0.0% | -2.4% |
| qwen3_4b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 24.30 | 23.00 | 20.20 | -5.3% | -16.9% |
|  | decode (GFLOP/s) | 16.30 | 15.80 | 14.90 | -3.1% | -8.6% |
| smolvlm2 | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 46.00 | 44.00 | 40.50 | -4.3% | -12.0% |
|  | prefill (GFLOP/s) | 41.60 | 40.60 | 38.70 | -2.4% | -7.0% |
|  | decode (GFLOP/s) | 10.80 | 10.80 | 10.80 | +0.0% | +0.0% |
| swin | result | PASS | PASS | PASS |  |  |
|  | full_fused (GFLOP/s) | 33.00 | 31.80 | 29.80 | -3.6% | -9.7% |
| verapulse | result | PASS | PASS | PASS |  |  |
|  | vision (2 launches) (GFLOP/s) | 47.00 | 44.90 | 41.30 | -4.5% | -12.1% |
|  | prefix (GFLOP/s) | 42.00 | 40.90 | 38.50 | -2.6% | -8.3% |
|  | denoise (10 steps) (GFLOP/s) | 33.10 | 32.90 | 32.20 | -0.6% | -2.7% |
<!-- sram-depth-table:end -->

### Alveo U50
| model | stage | full | half | quarter | half vs full | quarter vs full |
|---|---|---|---|---|---|---|
| act | result | PASS | PASS | PASS |  |  |
|  | act (resnet x2cam + en (GFLOP/s) | 279.50 | 267.60 | 241.20 | -4.3% | -13.7% |
| alpamayo2_edge | result | PASS | PASS | PASS |  |  |
|  | front (GFLOP/s) | 102.60 | 99.30 | 90.80 | -3.2% | -11.5% |
|  | decode (65 steps) (GFLOP/s) | 159.30 | 159.30 | 159.10 | +0.0% | -0.1% |
|  | expert (10 steps) (GFLOP/s) | 248.10 | 241.80 | 227.00 | -2.5% | -8.5% |
| bigcodec | result | PASS | PASS | PASS |  |  |
| flux2_klein_4b | result | PASS | PASS | PASS |  |  |
|  | text_encoder (GFLOP/s) | 300.70 | 286.30 | 247.80 | -4.8% | -17.6% |
|  | dit (4 steps) (GFLOP/s) | 317.40 | 302.10 | 265.70 | -4.8% | -16.3% |
| flux2_klein_4b_vae | result | PASS | PASS | PASS |  |  |
|  | text_encoder (GFLOP/s) | 300.70 | 286.30 | 247.80 | -4.8% | -17.6% |
|  | dit (4 steps) (GFLOP/s) | 317.40 | 302.10 | 265.70 | -4.8% | -16.3% |
|  | vae (GFLOP/s) | 524.80 | 540.20 | 525.40 | +2.9% | +0.1% |
| gemma3 | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 212.00 | 210.20 | 210.50 | -0.8% | -0.7% |
|  | decode (GFLOP/s) | 138.80 | 139.20 | 139.20 | +0.3% | +0.3% |
| gemma4_e2b | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 242.90 | 232.20 | 214.30 | -4.4% | -11.8% |
|  | prefill (GFLOP/s) | 245.90 | 238.00 | 216.90 | -3.2% | -11.8% |
|  | decode (GFLOP/s) | 141.80 | 141.10 | 139.70 | -0.5% | -1.5% |
| gemma4_e2b_run_from_bin | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 242.90 | 232.20 | 214.30 | -4.4% | -11.8% |
|  | prefill (GFLOP/s) | 245.90 | 238.00 | 216.90 | -3.2% | -11.8% |
|  | decode (GFLOP/s) | 141.80 | 141.10 | 139.60 | -0.5% | -1.6% |
| gemma4_e4b | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 242.60 | 231.70 | 214.00 | -4.5% | -11.8% |
|  | prefill (GFLOP/s) | 247.30 | 233.70 | 204.30 | -5.5% | -17.4% |
|  | decode (GFLOP/s) | 142.20 | 141.40 | 139.90 | -0.6% | -1.6% |
| gemma4_e4b_run_from_bin | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 242.50 | 231.70 | 214.00 | -4.5% | -11.8% |
|  | prefill (GFLOP/s) | 247.30 | 233.70 | 204.30 | -5.5% | -17.4% |
|  | decode (GFLOP/s) | 142.20 | 141.40 | 139.90 | -0.6% | -1.6% |
| kokoro | result | PASS | PASS | PASS |  |  |
|  | 1: PL-BERT encoder (GFLOP/s) | 33.20 | 32.20 | 29.60 | -3.0% | -10.8% |
|  | 2: Prosody / duration (GFLOP/s) | 8.10 | 8.00 | 7.80 | -1.2% | -3.7% |
|  | 3: F0 / N prediction (GFLOP/s) | 11.40 | 11.30 | 10.80 | -0.9% | -5.3% |
|  | 4: TextEncoder (GFLOP/s) | 19.40 | 19.40 | 18.40 | +0.0% | -5.2% |
|  | 5a: Decoder front (GFLOP/s) | 19.80 | 18.50 | 16.90 | -6.6% | -14.6% |
|  | 5b-5d: Generator (GFLOP/s) | 22.20 | 22.00 | 21.70 | -0.9% | -2.3% |
| llama3.2_1b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 117.90 | 117.90 | 117.90 | +0.0% | +0.0% |
|  | decode (GFLOP/s) | 163.50 | 163.30 | 163.20 | -0.1% | -0.2% |
| llama3.2_3b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 102.60 | 96.70 | 88.90 | -5.8% | -13.4% |
|  | decode (GFLOP/s) | 158.40 | 158.20 | 158.10 | -0.1% | -0.2% |
| locateanything_3b | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 254.80 | 244.20 | 221.80 | -4.2% | -13.0% |
|  | connector (GFLOP/s) | 216.40 | 211.00 | 198.50 | -2.5% | -8.3% |
|  | prefill (GFLOP/s) | 204.50 | 202.20 | 183.00 | -1.1% | -10.5% |
|  | decode (GFLOP/s) | 134.00 | 130.80 | 127.10 | -2.4% | -5.1% |
| mobilenetv2_224 | result | PASS | PASS | PASS |  |  |
|  | full_fused (GFLOP/s) | 85.10 | 84.80 | 84.10 | -0.4% | -1.2% |
| mobilenetv2_ssd | result | PASS | PASS | PASS |  |  |
|  | full_fused (GFLOP/s) | 130.80 | 129.90 | 128.80 | -0.7% | -1.5% |
| mobilesam | result | PASS | PASS | PASS |  |  |
|  | image_encoder (GFLOP/s) | 116.70 | 116.00 | 114.60 | -0.6% | -1.8% |
|  | mask_decoder_x1 (GFLOP/s) | 8.90 | 8.80 | 8.70 | -1.1% | -2.2% |
| moonshine | result | PASS | PASS | PASS |  |  |
|  | stem+encoder+cross_kv (GFLOP/s) | 272.90 | 267.00 | 248.70 | -2.2% | -8.9% |
|  | decode_17_steps (GFLOP/s) | 23.10 | 23.10 | 22.60 | +0.0% | -2.2% |
| parakeet | result | PASS | PASS | PASS |  |  |
|  | mel+subsampling (GFLOP/s) | 16.90 | 16.70 | 16.20 | -1.2% | -4.1% |
|  | encoder_24L (GFLOP/s) | 224.00 | 223.00 | 217.50 | -0.4% | -2.9% |
|  | decoder_33_steps (GFLOP/s) | 6.10 | 6.00 | 5.80 | -1.6% | -4.9% |
| pi05 | result | PASS | PASS | PASS |  |  |
|  | vision (3 slots) (GFLOP/s) | 285.60 | 269.40 | 242.30 | -5.7% | -15.2% |
|  | prefix (832 tok) (GFLOP/s) | 342.70 | 333.60 | 307.90 | -2.7% | -10.2% |
|  | denoise (10 steps) (GFLOP/s) | 150.40 | 148.70 | 143.10 | -1.1% | -4.9% |
| qwen2.5_omni_7b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 308.90 | 293.50 | 263.10 | -5.0% | -14.8% |
|  | decode (GFLOP/s) | 257.90 | 257.90 | 257.70 | +0.0% | -0.1% |
| qwen2.5_omni_7b_audio | result | PASS | PASS | PASS |  |  |
|  | audio (GFLOP/s) | 283.70 | 269.10 | 238.70 | -5.1% | -15.9% |
|  | prefill (GFLOP/s) | 315.40 | 296.00 | 266.60 | -6.2% | -15.5% |
|  | decode (GFLOP/s) | 253.10 | 253.00 | 253.00 | -0.0% | -0.0% |
| qwen2.5_omni_7b_joint | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 252.30 | 240.80 | 218.90 | -4.6% | -13.2% |
|  | audio (GFLOP/s) | 283.70 | 269.20 | 238.70 | -5.1% | -15.9% |
|  | prefill (GFLOP/s) | 316.60 | 296.90 | 268.10 | -6.2% | -15.3% |
|  | decode (GFLOP/s) | 241.20 | 241.20 | 241.10 | +0.0% | -0.0% |
| qwen2.5_omni_7b_vlm | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 252.30 | 240.80 | 218.90 | -4.6% | -13.2% |
|  | prefill (GFLOP/s) | 316.10 | 296.40 | 267.80 | -6.2% | -15.3% |
|  | decode (GFLOP/s) | 248.20 | 248.50 | 248.40 | +0.1% | +0.1% |
| qwen2.5_vl_3b | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 265.30 | 256.00 | 229.50 | -3.5% | -13.5% |
|  | prefill (GFLOP/s) | 305.70 | 284.90 | 259.20 | -6.8% | -15.2% |
|  | decode (GFLOP/s) | 221.30 | 221.60 | 221.70 | +0.1% | +0.2% |
| qwen3.5_2b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 26.80 | 26.60 | 25.70 | -0.7% | -4.1% |
|  | decode (GFLOP/s) | 26.80 | 26.60 | 25.70 | -0.7% | -4.1% |
| qwen3.5_2b_vlm | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 35.40 | 34.80 | 32.90 | -1.7% | -7.1% |
|  | prefill (GFLOP/s) | 23.80 | 23.60 | 22.90 | -0.8% | -3.8% |
|  | decode (GFLOP/s) | 23.80 | 23.60 | 22.90 | -0.8% | -3.8% |
| qwen3_0.6b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 35.90 | 35.30 | 33.50 | -1.7% | -6.7% |
|  | decode (GFLOP/s) | 60.90 | 60.60 | 60.70 | -0.5% | -0.3% |
| qwen3_1.7b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 194.60 | 192.80 | 180.40 | -0.9% | -7.3% |
|  | decode (GFLOP/s) | 85.50 | 85.30 | 84.40 | -0.2% | -1.3% |
| qwen3_4b | result | PASS | PASS | PASS |  |  |
|  | prefill (GFLOP/s) | 197.60 | 188.40 | 173.70 | -4.7% | -12.1% |
|  | decode (GFLOP/s) | 98.90 | 97.20 | 93.80 | -1.7% | -5.2% |
| smolvlm2 | result | PASS | PASS | PASS |  |  |
|  | vision (GFLOP/s) | 249.00 | 238.70 | 219.10 | -4.1% | -12.0% |
|  | prefill (GFLOP/s) | 161.90 | 157.60 | 150.70 | -2.7% | -6.9% |
|  | decode (GFLOP/s) | 17.80 | 17.80 | 17.80 | +0.0% | +0.0% |
| swin | result | PASS | PASS | PASS |  |  |
|  | full_fused (GFLOP/s) | 118.90 | 115.20 | 107.70 | -3.1% | -9.4% |
| unet | result | PASS | PASS | PASS |  |  |
| verapulse | result | PASS | PASS | PASS |  |  |
|  | vision (1 launch) (GFLOP/s) | 285.70 | 274.60 | 252.40 | -3.9% | -11.7% |
|  | prefix (GFLOP/s) | 219.40 | 214.80 | 208.60 | -2.1% | -4.9% |
|  | denoise (10 steps) (GFLOP/s) | 157.30 | 157.30 | 154.40 | +0.0% | -1.8% |
| yolo26n | result | PASS | PASS | FAIL |  |  |
| yolo26s | result | PASS | FAIL | FAIL |  |  |
| yolov5n | result | PASS | PASS | PASS |  |  |
| yolov5s | result | PASS | PASS | PASS |  |  |
