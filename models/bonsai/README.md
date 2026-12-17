# Ternary Bonsai 1.7B on Andromeda

For the larger model on a 4 GiB board, use [Bonsai 8B](../bonsai8b/README.md).

## Run the model

From this folder, using your existing Python environment with PyTorch, NumPy,
and Transformers (`>=4.57,<6`):

```sh
python bonsai_test.py --prompt "Answer briefly in English: solve x^2 + 1 = 0."
```

Like `gemma3_test.py`, this command prepares the model and runs it. Missing
weights download automatically, conversion and compilation run when needed,
and later calls reuse the compiled bundle. AXI width is read from the FPGA.
No path arguments or cache environment variables are required. The default
device is `xdma0` and context is 4096 tokens. Unless `--max-new-tokens` is
specified, generation uses the remaining context budget and stops at EOS.
The runner prints first-token latency and measured **tokens/s**,
and saves the full report as `run.json` in this folder.

Every generated file stays beside the model implementation, regardless of the
shell's working directory:

| Directory | Contents |
| --- | --- |
| `source/` | Pinned, SHA256-checked `Ternary-Bonsai-1.7B-PQ2_0.gguf` |
| `converted/` | Packed INT2 `params.bin` and conversion `manifest.json` |
| `tokenizer/` | Pinned tokenizer files |
| `bundle/` | `program.bin`, `params.bin`, `model.json`, `bundle.json` |

Existing `source/`, `converted/`, and `bundle/` directories are reused. A bundle
without compiler metadata is rebuilt once. Compiler source, converted metadata,
AXI width, or context changes invalidate the compiled cache. To force compilation
in the same folder, or compile offline without opening the FPGA:

```sh
python bonsai_test.py --recompile
python bonsai_test.py --compile-only
```

Offline compilation defaults to AXI256; use `--axi-width 512` for AXI512.
A replacement bundle is validated before its files replace the old bundle.
There is no need to delete files or invent a new output directory.

Other useful options are `--dev xdma1`, `--max-new-tokens 64`, and
`--context-length 4096`. Prompt tokens count toward the compiled context:
`prompt_tokens + max_new_tokens - 1 <= context_length`. An explicit request
that does not fit reports the exact allowed generation limit. The default
runtime timeout is 7200 seconds; `--timeout` can override it.

## Execution

The implementation uses **128-lane INT2**, with only −1, 0, and +1, BF16
activations, epsilon-aware RMSNorm, learned Q/K norms, and the model's YaRN
RoPE configuration. Conversion preserves the trained ternary codes and
128-element groups, remaps code points, and converts scales/norms to BF16;
it does not requantize the model. Legacy `Q2_0` and group-64 formats are rejected.

There is **one resident executable `program.bin`**. Setup data is at the
beginning of the bundle's `params.bin`:

```text
params.bin = [RoPE/constants/causal masks][64-byte alignment][packed weights]
```

The CPU traverses the prompt and runs the generation loop. For each input token,
it updates a 128-byte request header and launches the resident decoder. The FPGA
performs packed embedding lookup, attention, MLP, normalization, and KV updates.
The final prompt step and each decode step run the output head with hardware
argmax. The host waits for HALT and idle, reads the token ID from this engine's
`ARGMAX1` register at offset `0x8C`, checks EOS, and decodes and prints the token.
Intermediate prompt steps skip the output head. No logits are written to DRAM
or transferred to the CPU in argmax mode. Weights, KV and scratch stay on device.

Version-4 bundles declare `output_mode`. The default is `argmax`; compile
with `--output-mode logits` to retain BF16 logits for CPU argmax. Version-3
bundles remain readable as logits-only; older runtimes reject version 4 rather
than reading stale logits. The compiler cache includes the output mode.
Argmax ranks native BF19 output-head values, keeps the first index on exact
ties, and excludes padded vocabulary entries. Near ties may select a different
token than CPU argmax after BF16 rounding. Each invocation resets the reduction
before the output head and HALTs without another arithmetic operation.

The loader checks the 128-lane capability, AXI width, bundle
checksums, and memory placement before model DMA writes. The lane count comes
from `HW_INFO[20]` (`1` means 128 lanes). Program an image using this encoding
before running the host. Incompatible bundles are rebuilt
automatically by `bonsai_test.py`; direct `session.py run` requires
a current bundle. CPU reference generation is disabled by default.

The runner defaults to a 4096-token context. Embeddings stay packed; only the
selected row is dequantized on the FPGA. The tied output head excludes padded
vocabulary rows from the hardware reduction.

Download, conversion, and compilation happen before runtime measurement.
First-token latency includes prompt evaluation; the setup-inclusive figure also
includes bundle validation, tokenization, and upload. Decode throughput uses
host monotonic time and includes header writes, launches, result reads, EOS
handling, and printing. Its numerator excludes the first token and EOS. A
one-token response cannot establish decode throughput. `run.json` retains the
per-token receipt times and records whether an independent CPU comparison was
requested; it makes no device-only throughput claim.

For optional validation:

```sh
python bonsai_test.py --verify-readback --verify --trials 3 --max-new-tokens 33
```

Readback checks every uploaded byte before launch, including each token's
request header; those per-token checks are included in measured latency.
`--verify` compares all
returned IDs against an independent CPU reference **after** the FPGA runs;
progress is printed and this time is excluded from measured throughput.
Normal generation needs neither option.

## Development and CI

`session.py` exposes the lower-level `compile` and `run` subcommands for tools
that need explicit bundle control. Normal use needs only `bonsai_test.py`.
Both model sizes use the single resident compiler in `model.py`; there is no
per-position compiler or host embedding path. Bonsai selects the INT2 host
profile automatically before importing the driver. Other applications default
to 64 lanes.

Run the model regressions from this folder:

```sh
python -m pytest -q
```

The tests cover provisioning and reuse, safe recompilation, timing reports,
independent GGUF conversion, malformed inputs, Qwen3/YaRN math, CPU token
control, reusable decoder execution, and bundle integrity. RTL tests require the libraries built using the
[SDK designer guide](../../../Vivado/sim/opaque_sdk/DESIGNER.md); set
`BONSAI_SIM_256` and `BONSAI_SIM_512` to those libraries to enable them. Optional
full-model checks use `BONSAI_REAL_MODEL=./converted`. Missing simulator or
full-model fixtures are reported as skips.

The hardware test runner reads the loaded device's lane count. On a 128-lane
device, `python pcie_utils/user_hw_test.py --dev xdma0` runs the INT2 operator
suite followed by Bonsai 1.7B, and adds Bonsai 8B when DRAM is at least 4 GiB.
CI uses this same entrypoint and reports verified tokens/s automatically;
there is no separate benchmark flag or board-specific model script. Results
are written to `pcie_utils/bonsai_results` and model assets stay in their model
folders. The tests use three generation trials, CPU token comparison and
upload readback. Named `--tests` subsets run only those operator checks.

The nightly PCIe suite builds and tests all three INT2 targets. Select `only=int2`
to run the group on a branch, or select an individual target in PCIe Build.
All 128-lane benchmark builds
treat setup/WNS as warning-only, with no lower bound, and continue to
hardware/software tests despite negative setup slack. Hold and pulse-width
slack must be nonnegative. Reports retain the measured slack and identify
negative setup as a timing violation; hardware/software test failures still
fail CI. A successfully routed bitstream is required to run hardware tests.

Default engine clocks are approximately 166.667 MHz on Kintex-7 and 250 MHz
on `puzhi_int2` and `rk_256_int2`. Runtime reports record the programmed
device's clock.
See [INT2 hardware details](../../../docs/INT2.md).
