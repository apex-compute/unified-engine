# Ternary Bonsai 8B on Andromeda

From this folder, using your Python environment with PyTorch, NumPy, and
Transformers (`>=4.57,<6`):

```sh
python bonsai8b_test.py --dev xdma1 --prompt "Answer briefly in English: solve x^2 + 1 = 0."
```

The command downloads the pinned Prism ML **Ternary Bonsai 8B PQ2_0** model,
converts its trained −1/0/+1 weights into native INT2, compiles, and runs.
Downloads and generated files stay in this folder: `source/`, `converted/`,
`bundle/`, `tokenizer/`, and `run.json`. Subsequent calls reuse verified assets
and recompile when compiler inputs change. No model paths or cache environment
variables are required. The default device is `xdma0`; use `--dev` to select
the programmed card.

The FPGA must provide **at least 4 GiB DRAM** and **128 lanes**. If the device
reports less than 4 GiB, the command prints a
skip message and exits successfully before download, compilation, or device
writes. It records `status: "skipped"` in `run.json`, replacing any previous
timing report. The RK_256 board's 2 GiB therefore skips this model. Kintex-7 uses both DDR channels
through the complete 4 GiB address range starting at zero. The entire model,
KV cache, scratch buffers, and executable remain on the FPGA.

To compile without opening hardware, or force recompilation in the same folder:

```sh
python bonsai8b_test.py --compile-only
python bonsai8b_test.py --recompile
```

Offline compilation defaults to AXI256; `--axi-width 512` selects AXI512.
`--context-length` defaults to 4096. With no `--max-new-tokens`, generation
continues until EOS or the remaining context budget is used. An explicit
`--max-new-tokens` sets a smaller budget. Prompt tokens count toward the compiled
context: `prompt_tokens + max_new_tokens - 1 <= context_length`.
The default runtime timeout is 7200 seconds; `--timeout` can override it.

The shared [Bonsai implementation](../bonsai/README.md) uses
`UE_VECTOR_SIZE=128`, 128-element scale groups, BF16 activations, and a device
resident decoder. The separate 8B output head is retained. Conversion does not
requantize the model. Group-64 GGUF files are rejected.

There is one resident executable `bundle/program.bin`; setup values are included
at the beginning of `bundle/params.bin`. The CPU patches a 128-byte request header
and launches the decoder for each input token. Embedding lookup, all transformer
math, KV updates, and argmax run on the FPGA. After HALT and idle, the CPU reads
one token ID from `ARGMAX1` at engine offset `0x8C`, checks EOS, and prints text.
The default v4 bundle transfers no logits to the CPU. Native BF19 argmax excludes
padded vocabulary rows and resets for every decoder launch. Intermediate prompt tokens skip the
output head.
The lane count is read from `HW_INFO[20]` (`1` means 128 lanes). Program an
image using this encoding before running the host. Incompatible bundles
are recompiled automatically in the same folder.

The runner reports first-token latency and host-observed tokens/s, saving timing
details to `run.json`. Decode timing includes host control, argmax register reads,
EOS handling, and printing. Download, conversion, and compilation are excluded.
Generation continues token by token up to EOS or the context budget; there is
no separate 512-token output limit.

`--output-mode logits` compiles the CPU-argmax alternative. It writes
BF16 logits and can differ on near ties from the default native BF19 argmax.

For optional validation, add `--verify-readback`; `--verify` also compares
generated tokens against the CPU reference after measured FPGA execution.

Validation uses the pinned official source and tokenizer. The complete 36-layer
model compiles for both AXI256 and AXI512. The default 4096-token context fits
within 4 GiB, including weights, KV cache, scratch, setup tables, and the
instruction reservation.
The 4,096-wide hidden state, 12,288-wide MLP, and untied output head use
128-element dot products and scale groups throughout. The down projection
processes 64 output columns per strip to fit scale SRAM while retaining all
128 lanes.
RTL tests cover the full 12,288-by-4,096 projection on both AXI widths, static
and dynamic instructions, and multirow output padding. The PCIe Build workflow
validates both Bonsai models on Kintex-7 and reports measured throughput,
CPU token agreement, upload readback, and the programmed clock for each run.
