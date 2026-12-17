CC = gcc
CFLAGS = -Wall -O2 -g

all: user_dma_core

user_dma_core: tools/user_dma_core.c
	$(CC) $(CFLAGS) -o $@ $<

# Compiled program images need no cleaning: every model script recompiles its
# program by default and only replays the one on disk with --run-from-bin.
# tools/clean_model_bin_dirs.sh still drops whole model caches (weights included).
clean:
	rm -f user_dma_core

# Every board's lock (pcie_lock.py): who holds each one, or that it is free.
lock_status:
	python3 pcie_lock.py status

# Programming, flashing, loading the driver and rescanning take boards off the
# bus, so each runs holding every board's lock: it waits for every run on the
# host to finish, and none starts until it is done. The rescan inside reuses
# the hold. rescan_xilinx.sh runs as you, not under sudo (it asks for sudo
# itself): sudo would drop the environment that marks the hold.
LOCK_ALL := python3 pcie_lock.py all --

# Loading the driver creates every board's nodes, so it holds every board.
load_drivers:
	$(LOCK_ALL) sudo insmod /lib/modules/$$(uname -r)/xdma/xdma.ko interrupt_mode=0 config_bar_num=0
	sudo chmod 666 /dev/xdma*

run: user_dma_core
	sudo ./user_dma_core

rescan:
	fpga/rescan_xilinx.sh

# Program FPGA with bit file
# Usage: make program FPGA_TARGET=<target> [BITFILE=<path_to_bit_file>]
# TARGET: alveo, puzhi, or alinx (default: alveo)
# BITFILE: optional custom bit file path (default: ../Vivado/FPGA_TARGET/FPGA_TARGET.runs/impl_1/andromeda_wrapper.bit)
TARGET ?= alveo
BITFILE ?= ../Vivado/$(TARGET)/$(TARGET).runs/impl_1/andromeda_wrapper.bit
program:
	@if [ ! -f "$(BITFILE)" ]; then \
		echo "Error: Bit file not found: $(BITFILE)"; \
		exit 1; \
	fi
	@$(LOCK_ALL) bash -c 'set -o pipefail; vivado -mode batch -nolog -nojournal -source fpga/program_fpga.tcl -tclargs $(BITFILE) $(TARGET) 2>&1 | grep -v "^#" && fpga/rescan_xilinx.sh'

# Optional BITFILE= for program_flash: custom bitstream path (default from Vivado build)
program_flash:
	@$(LOCK_ALL) bash -c 'set -o pipefail; vivado -mode batch -source fpga/program_flash.tcl -tclargs $(TARGET) $(if $(BITFILE),BITFILE=$(BITFILE),) 2>&1 | grep -v "^#"'

# Reboot the FPGA from its configuration flash over JTAG (fpga/boot_from_flash.tcl
# picks the device by TARGET's part), then rescan PCIe. Sources Vivado's
# settings64.sh first when vivado is not on PATH (override VIVADO_SETTINGS=).
VIVADO_SETTINGS ?= /opt/tools/Xilinx/Vivado/2024.2/settings64.sh
reboot_from_flash:
	@$(LOCK_ALL) bash -c 'set -o pipefail; if ! command -v vivado >/dev/null; then [ -r "$(VIVADO_SETTINGS)" ] || { echo "Error: vivado not on PATH and $(VIVADO_SETTINGS) not found; pass VIVADO_SETTINGS=<path to settings64.sh>"; exit 1; }; source "$(VIVADO_SETTINGS)"; fi; vivado -mode batch -nolog -nojournal -source fpga/boot_from_flash.tcl -tclargs $(TARGET) 2>&1 | grep -v "^#" && fpga/rescan_xilinx.sh'

# Read-only by default. PROGRAM=1 permanently burns the AES key and flashes BIN.
# Extra selectors/options: PROVISION_ARGS='--target <serial> --dna <hex> --boot'
.PHONY: kintex7_efuse_flash
kintex7_efuse_flash:
	@$(LOCK_ALL) python3 fpga/provision_kintex7.py "$(BINFILE)" $(if $(NKY_FILE),--key "$(NKY_FILE)",) $(if $(filter 1,$(PROGRAM)),--program,--check) $(PROVISION_ARGS)

# Download artifact from GH Actions, extract bitstream from XSA, program FPGA
# Usage: make program_with_artifact GITHUB_RUN_ID=123456789 [TARGET=alveo]
GITHUB_RUN_ID ?= 18294195588
program_with_artifact:
	@# ── Check for existing extracted bitstream ──
	@BIT_FILE=$$(find . -maxdepth 4 -name "*.bit" \
	    -path "*/andromeda_wrapper*/xsa_extracted/*" 2>/dev/null | head -1); \
	if [ -n "$$BIT_FILE" ]; then \
		echo "✅ Found existing bitstream: $$BIT_FILE (skipping download)"; \
	else \
		echo "📥 Downloading artifacts from GitHub Actions run $(GITHUB_RUN_ID)..."; \
		gh run download $(GITHUB_RUN_ID); \
		echo "🔍 Locating XSA file..."; \
		XSA_FILE=$$(find . -maxdepth 3 -name "andromeda_wrapper.xsa" \
		    -path "*/andromeda_wrapper*" 2>/dev/null | head -1); \
		if [ -z "$$XSA_FILE" ]; then \
			echo "❌ No andromeda_wrapper.xsa found in downloaded artifacts"; \
			exit 1; \
		fi; \
		echo "📦 Found XSA: $$XSA_FILE"; \
		EXTRACT_DIR=$$(dirname "$$XSA_FILE")/xsa_extracted; \
		mkdir -p "$$EXTRACT_DIR"; \
		unzip -o "$$XSA_FILE" -d "$$EXTRACT_DIR"; \
		BIT_FILE=$$(find "$$EXTRACT_DIR" -name "*.bit" | head -1); \
		if [ -z "$$BIT_FILE" ]; then \
			echo "❌ No .bit file found inside XSA"; \
			exit 1; \
		fi; \
		echo "✅ Extracted bitstream: $$BIT_FILE"; \
	fi; \
	echo "🔧 Programming FPGA with $$BIT_FILE ..."; \
	$(MAKE) program TARGET=$(TARGET) BITFILE="$$BIT_FILE"

# model_test run modes — pass extra words after the target:
#   make model_test                concise: banner + PASS/FAIL per model + final summary
#   make model_test verbose        also stream each model's live run log as it prints
#   make model_test nohup          run in background; output -> model_test_bg.out,
#                                  results -> model_auto_test_results.txt
#   make model_test gemma3         run only that model (any registered model name)
#   make model_test gemma3 llama3.2_1b verbose   combine: several models + a mode
# (make can't take a literal --verbose flag, so the modifiers are bare words.)
_MT_MODELS := $(shell python model_auto_test.py --list-names 2>/dev/null)
_MT_ARGS :=
ifneq (,$(filter verbose,$(MAKECMDGOALS)))
  _MT_ARGS := --verbose
endif
_MT_ONLY := $(filter $(_MT_MODELS),$(MAKECMDGOALS))
ifneq (,$(_MT_ONLY))
  _MT_ARGS += --only $(_MT_ONLY)
endif
# Every model compiles its program by default; `run_from_bin` replays the images on disk.
ifneq (,$(filter run_from_bin,$(MAKECMDGOALS)))
  _MT_ARGS += --run-from-bin
endif

model_test:
ifneq (,$(filter nohup,$(MAKECMDGOALS)))
	@nohup python model_auto_test.py $(_MT_ARGS) > model_test_bg.out 2>&1 & \
	echo "model_test started in background (PID $$!). Log -> model_test_bg.out, results -> model_auto_test_results.txt"
else
	python model_auto_test.py $(_MT_ARGS)
endif

# No-op modifier goals so `make model_test verbose|nohup|run_from_bin|<model-name>` doesn't error.
verbose nohup run_from_bin $(_MT_MODELS):
	@:

model_test_help:
	@echo "Usage: make model_test [MODEL...] [verbose] [nohup] [run_from_bin]"
	@echo ""
	@echo "Modes (bare words after the target):"
	@echo "  (none)    concise  : banner + PASS/FAIL per model + final summary"
	@echo "  verbose            : also stream each model's live run log as it prints"
	@echo "  nohup              : run in background -> model_test_bg.out,"
	@echo "                       results -> model_auto_test_results.txt"
	@echo "  run_from_bin       : replay each model's program image on disk (no compile)"
	@echo ""
	@echo "Models (run one or more by name; default = all):"
	@echo "  $(_MT_MODELS)"
	@echo ""
	@echo "Examples:"
	@echo "  make model_test                              # all models, concise"
	@echo "  make model_test gemma3                       # just one model"
	@echo "  make model_test gemma3 llama3.2_1b verbose   # two models + live log"
	@echo "  make model_test qwen3_4b nohup               # one model, in background"
	@echo "  make model_test gemma3 run_from_bin          # replay the cached program, no compile"

_MT_NEW_MODELS := mobilesam locateanything_3b parakeet mobilenetv2_224 mobilenetv2_ssd_640 swin
model_test_new:
	@for m in $(_MT_NEW_MODELS); do \
		echo "--- Randomizing DRAM before $$m ---"; \
		python tools/randomize_dram.py; \
		echo "--- Running $$m ---"; \
		python model_auto_test.py --only $$m; \
	done

.PHONY: all clean load_drivers run rescan program program_flash reboot_from_flash program_with_artifact model_test model_test_new model_test_help verbose nohup run_from_bin $(_MT_MODELS) $(_MT_NEW_MODELS)
