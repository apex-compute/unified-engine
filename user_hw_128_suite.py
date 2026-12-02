"""Generated 128-lane coverage using the hardware suite's existing oracles.

This is a separate geometry suite, not the historical 64-lane baseline. Model
artifacts must be rebuilt and validated by their own model runners.
"""

from andromeda_hw_info import INT2_VECTOR_SIZE


SCOPE_NOTES = (
    "Generated 128-lane operator coverage; results are not comparable to the "
    "historical 64-lane fixture/RNG baseline.",
    "Excluded: historical Gemma3 and Llama3.2 model fixtures, YOLOv5s/n, U-Net, "
    "DPDFNet and BigCodec model binaries. Their existing geometry guards remain "
    "in force. Default runs add Bonsai benchmarks afterward with separate results; "
    "--tests selections skip model benchmarks.",
    "Coverage uses one engine. Multi-engine and systolic suites are excluded.",
)


def run_int2_case(k):
    """Exact ternary dot/dequantization oracle, including both lane halves."""
    import torch
    import user_dma_core as core
    from engine_config import UE_VECTOR_SIZE, UE_ROW_BYTES

    if UE_VECTOR_SIZE != INT2_VECTOR_SIZE:
        raise ValueError("INT2 hardware tests require 128-lane geometry")
    if k <= 0 or k % UE_VECTOR_SIZE or UE_VECTOR_SIZE * k * 2 > core.URAM_BANK_BYTES:
        raise ValueError("INT2 case must fit the activation RAM bank")
    engine = core.UnifiedEngine()
    n = UE_VECTOR_SIZE
    half = n // 2
    weights = torch.zeros((n, k), dtype=torch.bfloat16)
    for row in range(n):
        sign = row % 3 - 1
        weights[row, :half] = sign
        weights[row, half:n] = -sign
        weights[row, n + half:] = sign
    # Nonuniform halves ensure dropping either half changes the result.
    x = torch.ones(k, dtype=torch.bfloat16)
    x[half:n] = 2
    x[n:] = 4
    data_addr, scale_addr = engine.quantize_weight(weights, n, k, core.TYPE.INT2)
    x_addr = engine.allocate_tensor_dram(k * 2, align_bytes=UE_ROW_BYTES)
    dot_addr = engine.allocate_tensor_dram(n * 2, align_bytes=UE_ROW_BYTES)
    dense_addr = engine.allocate_tensor_dram(n * k * 2, align_bytes=UE_ROW_BYTES)
    engine.dma_to_accelerator_memory(x_addr, x)

    engine.start_capture()
    engine.accelerator_memory_to_sram(x_addr, 0, k)
    engine.accelerator_memory_to_scale_sram(scale_addr, n * k // UE_VECTOR_SIZE)
    engine.start_queue_for_dot_product_operation(
        1, 0, 0, core.URAM_B_BASE, k, n, data_addr, core.TYPE.INT2)
    engine.sram_to_accelerator_memory(core.URAM_B_BASE, dot_addr, n)
    engine.start_queue_for_bf16_dequantize_operation(
        data_addr, scale_addr, core.TYPE.INT2, 0, n * k)
    engine.sram_to_accelerator_memory(0, dense_addr, n * k)
    engine.generate_instruction_halt()
    engine.stop_capture()
    program_addr = engine.get_program_dram_addr()
    engine.write_captured_instructions_to_dram(program_addr)
    engine.start_execute_from_dram(program_addr)
    engine.wait_queue(10.0)
    if engine.is_queue_busy():
        raise TimeoutError(f"INT2 K={k} program did not finish within 10 seconds")

    dot = engine.dma_from_accelerator_memory(dot_addr, (n,))
    dense = engine.dma_from_accelerator_memory(dense_addr, (n, k))
    expected_dot = (weights.float() @ x.float()).to(torch.bfloat16)
    torch.testing.assert_close(dot, expected_dot, rtol=0, atol=0)
    torch.testing.assert_close(dense, weights, rtol=0, atol=0)
    print(f"PASS: INT2 N={n}, K={k}, dot and dequantize, both 64-lane halves")


def run_int2_tests(tests):
    import user_dma_core as core
    if core._current_device_name() in ("efinix", "efinix_m2"):
        expected_bank_bytes = 512 * 1024
        if core.URAM_ROWS != 2048 or core.URAM_BANK_BYTES != expected_bank_bytes:
            raise RuntimeError(
                "Efinix INT2 requires 2048 activation rows per bank "
                f"(got rows={core.URAM_ROWS}, bank_bytes={core.URAM_BANK_BYTES})"
            )
        print("Activation RAM: 2048 rows/bank, 512 KiB/bank, 1 MiB total")
    n = tests.UE_VECTOR_SIZE
    for k in (n, 2 * n, 4 * n):
        run_int2_case(k)
        tests.record_test("int2_dot_dequantize", f"K={k}, N={n}, exact", snr_db=float("inf"))


def run_generated_suite(tests, *, extended):
    """Run generated operators, preserving each existing correctness threshold.

    ``tests`` is the running user_hw_test module, including its result registry.
    Keeping calls here avoids changing the historical 64-lane order or RNG.
    Exceptions deliberately propagate so its atexit summary stays INCOMPLETE.
    """
    v = tests.UE_VECTOR_SIZE
    if v != INT2_VECTOR_SIZE:
        raise ValueError("The generated 128-lane suite requires 128-lane geometry")

    print("=== 128-lane generated operators: ISA and DMA ===", flush=True)
    for test in (
        tests.dram_read_write_speed_test,
        tests.isa_rela_loop_test,
        tests.isa_abs_loop_test,
        tests.isa_reg_min_sub_mul_test,
        tests.isa_mult_div_shift_test,
        tests.test_ue_int_reg_read,
        tests.dram_to_uram_test,
        tests.uram_to_dram_test,
        tests.dram_stride_en_test,
        tests.dram_stride_wb_test,
        tests.dram_unaligned_stride_en_test,
        tests.dram_unaligned_stride_wb_test,
        tests.dram_unaligned_stride_wb_page_split_test,
        tests.dram_unaligned_memcpy_test,
        tests.dram_partial_length_memcpy_test,
        tests.dram_unaligned_write_page_split_test,
        tests.dram_unaligned_read_write_speed_test,
        tests.fmax_test,
        tests.argmax_test,
        tests.padding_zero_test,
        tests.slicing_test,
        tests.element_wise_add_loop_test,
        tests.interrupt_swi_and_halt_test,
    ):
        test()
    for packing in (16, 32, 48, 64, 96, v):
        tests.packing_test(packing_mode=packing)

    print("=== 128-lane generated operators: quantization and dot products ===", flush=True)
    for test in (
        tests.if4_if8_tests,
        tests.if4_if8_mixed_sign_test,
        tests.quantized_fp4_test,
        tests.tq4_dequantize_test,
        tests.tq4_dequantize_variant_tests,
        tests.tq4_dot_product_variant_tests,
        tests.tq4_dot_product_onehot_oracle_tests,
        tests.tq4_codebook_reload_tests,
        tests.last_adder_test,
        tests.matrix_vector_multiply_test,
        tests.large_matrix_vector_multiply_test,
        tests.dram_to_scales_bram_test,
        tests.dram_to_bias_bram_test,
    ):
        test()
    for k, n in ((v, v), (2 * v, 2 * v), (3 * v, v)):
        tests.tq4_dot_product_test(K=k, N=n)
        tests.if4_if8_dot_product_test(K=k, N=k)
    for dtype in (tests.TYPE.IF4, tests.TYPE.IF8):
        for integer in (True, False):
            tests.dequantize_test(dtype, int_variant=integer)
    run_int2_tests(tests)

    print("=== 128-lane generated operators: matrix and vector kernels ===", flush=True)
    shapes = [(1, v), (95, 2 * v), (v, 4 * v)]
    if extended:
        shapes += [(8192, v), (512, 8 * v), (257, 54 * v)]
    tests.eltwise_core_dram_unified_test(shapes=shapes)
    tests.activation_core_test(shapes=[(4, v), (v, 2 * v), (512, 512)])
    tests.mix_of_broadcast_eltwise_add_eltwise_mul_core_test()
    norm_shapes = shapes + [(3, v + 3), (95, 2 * v + 1)]
    tests.rms_norm_unified_test(shapes=norm_shapes)
    for gamma, beta in ((True, False), (False, True), (True, True)):
        tests.layer_norm_core_dram_unified_test(
            shapes=norm_shapes, gamma_enable=gamma, beta_enable=beta)
    tests.rope_hf_core_dram_unified_test(shapes=[(1, v), (95, v + 10), (411, 4 * v)])
    tests.rope_hf_core_dram_gqa_unified_test(
        shapes=[(1, 4, v), (95, 4, v + 10), (129, 4, 4 * v)])
    transpose_shapes = [(v, v), (v, 3 * v), (2 * v, 4 * v)]
    if extended:
        transpose_shapes += [(512, 2048), (1024, 31 * v), (v, 31 * v)]
    tests.bf16_transpose_core_unified_test(shapes=transpose_shapes)
    tests.bf16_permute_test(dim_0=17, dim_1=5, dim_2=v)
    tests.patching_test()

    mat_shapes = [(1, v, v), (33, 3 * v, 2 * v), (257, 4 * v, 3 * v)]
    if extended:
        mat_shapes += [(1024, 768, 512), (512, 2048, 2048), (128, 4096, 512)]
    tests.matmat_mul_unified_test(runtime_list=mat_shapes)
    for bias in ("broadcast_N", "full_matrix"):
        for softmax in (False, True):
            tests.matmat_mul_unified_test(
                runtime_list=[(95, 4 * v, 3 * v)], bias_enable=True,
                bias_mode=bias, softmax_enable=softmax)
    for activation in ("gelu_enable", "silu_enable", "sigmoid_enable", "clamp_enable", "log_enable"):
        tests.matmat_mul_unified_test(
            runtime_list=[(129, 6 * v, 4 * v)], **{activation: True})
    tests.matmat_mul_unified_test(
        runtime_list=[(257, 4 * v, 3 * v)], softmax_enable=True,
        debug_fmax=True, snr_threshold_db=44.0, fmax_snr_threshold_db=44.0)

    quant_shapes = [(1, v, v), (65, 2 * v, 3 * v)]
    if extended:
        quant_shapes += [(257, 10 * v, 11 * v), (512, 6 * v, 4 * v)]
    for dtype in (tests.TYPE.IF4, tests.TYPE.IF8):
        for integer in (True, False):
            for m, k, n in quant_shapes:
                tests.quantized_matmat_mul_unified_test(
                    M=m, K=k, N=n, data_type=dtype, int_variant=integer)
            tests.matmat_mul_quantized_weights_unified_test(
                M=95, K=4 * v, N=3 * v, data_type=dtype, int_variant=integer)
    for bias, activation in (("broadcast_N", "gelu_enable"), ("full_matrix", "silu_enable")):
        tests.quantized_matmat_mul_unified_test(
            M=129, K=4 * v, N=4 * v, bias_enable=True,
            bias_mode=bias, **{activation: True})
        tests.matmat_mul_quantized_weights_unified_test(
            M=129, K=4 * v, N=4 * v, bias_enable=True,
            bias_mode=bias, **{activation: True})
    for batch, seq, head in ((1, v, v), (33, 2 * v, v), (v, 4 * v, 2 * v)):
        tests.unified_attention_test(batch=batch, aligned_seq_len=seq, head_dim=head)
    if extended:
        tests.unified_attention_test(batch=257, aligned_seq_len=1024, head_dim=4 * v)
        tests.matmat_wide_k_test()
        tests.dram_unaligned_access_suite_test()
        tests.isa_trace_commit_semantics_test()
        tests.isa_icache_multiline_test()
        tests.isa_icache_miss_conditions_test()
        tests.matmat_mul_legacy_unroll_icache_test(M=512, K=v, N=v)

    print("=== 128-lane generated operators: convolution and pooling ===", flush=True)
    tests.queued_conv_config_hardware_test()
    for c, oc, kernel, stride, pad in (
        (3, 8, 3, 1, 1), (v, 16, 3, 1, 1),
        (v + 2, v + 1, 1, 2, 0), (2 * v, 16, 1, 1, 0),
    ):
        tests.conv2d_pytorch_test(
            f"lanes128-c{c}-oc{oc}-k{kernel}", c_in=c, oc_count=oc,
            kernel=kernel, in_hw=8, stride=stride, pad=pad,
            act_max=1, w_max=1, bias_enable=True, relu_enable=True)
    for activation in ("silu", "gelu"):
        tests.conv2d_act_pytorch_test(
            f"lanes128-{activation}", c_in=v, oc_count=16, kernel=3,
            in_hw=8, stride=1, pad=1, activation=activation)
    for kernel, stride, pad in ((2, 2, 0), (3, 1, 1), (5, 1, 2)):
        tests.maxpool2d_pytorch_test(
            f"lanes128-k{kernel}", in_hw=8, kernel=kernel, stride=stride, pad=pad)
    if extended:
        tests.conv2d_gather_pytorch_test(
            "lanes128-gather", c_in=3, oc_count=v, kernel=3,
            in_h=16, in_w=16, stride=1, pad=1, act_max=1, w_max=1)
        tests.conv2d_layer_pytorch_test(
            "lanes128-tiled", c_in=v, oc_count=v + 1, kernel=3,
            in_h=64, in_w=64, stride=1, pad=1, act_max=1, w_max=1)
        tests.maxpool2d_layer_pytorch_test(
            "lanes128-partial-channel-tiled", c=v + 2, in_hw=32,
            kernel=5, stride=1, pad=2)
        tests.patch_embed_matmul_pytorch_test(
            "lanes128-patch16", patch=16, grid=2, oc_count=v)

    print("=== 128-lane generated operators: mixed tensor formats ===", flush=True)
    from mixed_storage_hw_test import run_mixed_suite
    run_mixed_suite(extended=extended, record=tests.record_test)
    from torch_storage_hw_test import run_torch_storage_suite
    run_torch_storage_suite(extended=extended, record=tests.record_test)
    from conv_weight_reuse_benchmark import run_hardware_suite
    run_hardware_suite(tests.record_test)
