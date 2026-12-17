"""Fixed-shape, single-upload, single-HALT U-Net deployment.

Reuse the proven packed-map CONV/MAXPOOL and AXI-safe DMA emitters. Transpose
phases scatter straight into the skip-concat destination. No live host tensors
or layer dispatch are involved between the single kick and final readback.
"""
import hashlib
import math
import sys
import time
from pathlib import Path

import torch
from unet_common import ROOT, udc
from models.engine_geometry import validate_64_lane_artifact, validate_activation_bank_rows

sys.path.insert(0, str(ROOT/'models/yolov5s'))
import yolov5_precompiled as shared

FORMAT = 'andromeda.unet.whole-graph-v2'
ROUTER_SCRATCH = 32 << 20


def router_wino(layer):
    """--conv-router: 3x3 convs from 128 input channels up run conv2d_auto(strategy='wino')."""
    return layer['codes'].shape[1] >= 128 and layer['codes'].shape[2:] == (3, 3)


def graph(layers, height, width):
    if min(height, width) < 16 or height % 16 or width % 16:
        raise ValueError('whole-graph resolution must be positive multiples of 16')
    shapes = {'input': (3, height, width)}
    ops = []
    def conv(name, source):
        shape = (layers[name]['codes'].shape[0], *shapes[source][1:])
        wino = layers[name].get('wino', False)
        # Router input needs a zero halo: walker convs and merges write it
        # directly; maxpool / Winograd outputs get one row-copy 'pad' op.
        if wino and ops and ops[-1]['output'] == source and (
                ops[-1]['op'] == 'maxpool' or ops[-1].get('wino')):
            ops.append(dict(name=source+'.pad', op='pad', inputs=[source], output=source+'.pad'))
            shapes[source+'.pad'] = shapes[source]
            source += '.pad'
        shapes[name] = tuple(shape)
        ops.append(dict(name=name, op='conv', inputs=[source], output=name,
                        stride=1, pad=layers[name]['pad'], dilation=1, wino=wino))
        return name
    def double(prefix, source):
        return conv(prefix+'.3', conv(prefix+'.0', source))
    x = double('inc', 'input')
    skips = [x]
    for level in range(1, 5):
        name = f'down{level}.pool'
        c,h,w = shapes[x]
        shapes[name] = (c,h//2,w//2)
        ops.append(dict(name=name, op='maxpool', inputs=[x], output=name,
                        kernel=2, stride=2, pad=0))
        x = double(f'down{level}.maxpool_conv.1', name)
        if level < 4:
            skips.append(x)
    for level in range(1, 5):
        phases = [conv(f'up{level}.phase{p}', x) for p in range(4)]
        skip = skips.pop()
        name = f'up{level}.merge'
        c,h,w = shapes[skip]
        shapes[name] = (2*c,h,w)
        ops.append(dict(name=name, op='merge', inputs=[skip]+phases, output=name))
        x = double(f'up{level}.conv', name)
    conv('outc', x)
    return shapes, ops


def padded_tensors(ops):
    return {op['inputs'][0] for op in ops if op.get('wino')}


def _layout(shapes, padded, name):
    c,h,w = shapes[name]
    return shared._layout_for_conv((c,h+2,w+2) if name in padded else (c,h,w))


def _interior(m):
    """Halo map as a _PackedMap view whose width is the padded row pitch."""
    pixel = m.physical_channels*2
    return shared._PackedMap((m.channels,m.height-2,m.width),m.physical_channels,
                             m.channel_map,m.address+(m.width+1)*pixel)


def memory_plan(shapes, ops):
    padded = padded_tensors(ops)
    layouts = {'input': shared._layout_for_conv(shapes['input'])}
    layouts['input'].address = shared.INPUT_BASE
    last = {name: i for i,op in enumerate(ops) for name in op['inputs']}
    free = []
    cursor = shared.TENSOR_BASE
    # Phase tensors are virtual: their CONV writeback lands directly in the
    # corresponding merge tensor. Reserve that persistent destination before
    # phase0, and never allocate/free four redundant phase buffers.
    phase_merge = {
        source: op['output']
        for op in ops if op['op'] == 'merge' for source in op['inputs'][1:]
    }
    virtual = set(phase_merge)
    for i,op in enumerate(ops):
        name = op['output']
        layout = _layout(shapes,padded,name)
        if name in virtual:
            merge_name = phase_merge[name]
            if merge_name not in layouts:
                merge = _layout(shapes,padded,merge_name)
                merge.address = cursor
                cursor += shared._align_up(merge.size_bytes, 128)
                layouts[merge_name] = merge
            # Address is documentary only: this map is non-contiguous and is
            # never read. The emitter uses merge address + phase coordinates.
            layout.address = layouts[merge_name].address
        elif name in layouts:
            # Merge storage was reserved when its first phase was planned.
            layout = layouts[name]
        else:
            size = shared._align_up(layout.size_bytes, 128)
            candidates = [(span[1],j) for j,span in enumerate(free) if span[1] >= size]
            if candidates:
                _,j = min(candidates)
                address, available = free.pop(j)
                if available > size:
                    free.append((address+size, available-size))
            else:
                address = cursor
                cursor += size
            layout.address = address
        layouts[name] = layout
        for source in op['inputs']:
            if source != 'input' and source not in virtual and last[source] == i:
                old = layouts[source]
                free.append((old.address, shared._align_up(old.size_bytes,128)))
        free.sort()
        merged = []
        for address,length in free:
            if merged and sum(merged[-1]) == address:
                merged[-1] = (merged[-1][0], merged[-1][1]+length)
            else:
                merged.append((address,length))
        free = merged
    scratch = shared._align_up(cursor,128)
    if scratch + (ROUTER_SCRATCH if padded else 512 << 10) > shared.TENSOR_LIMIT:
        raise RuntimeError('U-Net live tensor arena exceeds 512 MiB')
    if layouts['input'].size_bytes > shared.INPUT_LIMIT-shared.INPUT_BASE:
        raise RuntimeError('U-Net input exceeds input arena')
    return layouts, scratch


def _write_subvector_pixels(engine, *, channels, scratch, source_sram, th, tw,
                       destination, destination_pixel_bytes,
                       destination_row_pixels, row_step=1, col_step=1,
                       channel_offset=0):
    """Stage each partial-vector pixel at an aligned SRAM address for writeback."""
    pixel_bytes = channels * 2
    row_bytes = tw * pixel_bytes
    engine.sram_to_accelerator_memory(source_sram,scratch,0,
                                      memcpy_length_bytes=th*row_bytes)
    for row in range(th):
        for col in range(tw):
            engine.accelerator_memory_to_sram(
                scratch+row*row_bytes+col*pixel_bytes,0,0,memcpy_length_bytes=pixel_bytes)
            address = destination + (
                row*row_step*destination_row_pixels
                + col*col_step) * destination_pixel_bytes + channel_offset
            engine.sram_to_accelerator_memory(
                0,address,0,memcpy_length_bytes=pixel_bytes)


def _scatter_phase_tile(engine, destination, tile, oc0, oc_chunk,
                        phase, channel_offset, scratch):
    oy,ox,th,tw = (int(value) for value in tile[:4])
    pixel_bytes = destination.physical_channels*2
    source_row_bytes = tw*oc_chunk*2
    base = destination.address + (
        ((2*oy+phase//2)*destination.width+2*ox+phase%2)*pixel_bytes)
    if oc_chunk < udc.UE_VECTOR_SIZE:
        _write_subvector_pixels(engine,channels=oc_chunk,scratch=scratch,
            source_sram=shared._WB_SRAM_ADDRESS,th=th,tw=tw,
            destination=base,destination_pixel_bytes=pixel_bytes,
            destination_row_pixels=destination.width,row_step=2,col_step=2,
            channel_offset=channel_offset+oc0*2)
        return
    for row in range(th):
        shared._copy_contiguous_or_strided_write(
            engine,sram=shared._WB_SRAM_ADDRESS+row*source_row_bytes,
            destination=base+row*2*destination.width*pixel_bytes
                        +channel_offset+oc0*2,
            total=source_row_bytes,chunk=oc_chunk*2,jump=2*pixel_bytes)


def emit_conv(engine, plan, zero, scratch, relu, phase_target=None, select=None):
    """``scratch`` is the partial-vector spill buffer of the emitting engine (per engine);
    ``select(chunk_index, tile_index)`` keeps one engine's share (None = all)."""
    mode,a,b = udc._conv_fused_lalu(relu,False,False)
    src,dst = plan['source'],plan['destination']
    ct = (plan['convolution_c']+63)//64
    for chunk_index,chunk in enumerate(plan['chunks']):
        for start,stop,th,tw,_,win_w in plan['groups']:
            tiles = [plan['tiles'][t] for t in range(start,stop)
                     if select is None or select(chunk_index,t)]
            if not tiles:
                continue
            blocks = plan['gather_chunks'] if plan['use_gather'] else plan['kernel_h']*plan['kernel_w']*ct
            engine.accelerator_memory_to_scale_sram(chunk['scale_address'],plan['oc_chunk']*blocks)
            engine.accelerator_memory_to_bias_sram(chunk['bias_address'],plan['oc_chunk'])
            for tile in tiles:
                shared._stage_conv_window(engine,src,tile,plan['operation']['pad'],zero)
                engine.start_queue_for_conv2d_operation(
                    act_sram_start_addr=0, output_sram_wb_addr=shared._WB_SRAM_ADDRESS,
                    weights_dram_addr=chunk['weight_address'],kernel_w=plan['kernel_w'],
                    kernel_h=plan['kernel_h'],ct=ct,oc_count=plan['oc_chunk'],
                    out_w=tw,out_h=th,w_pad=win_w,stride_s=1,data_type=udc.TYPE.IF8,
                    bias_enable=True,lalu_mode=mode,lalu_a=a,lalu_b=b,
                    dilation=1,gather=plan['use_gather'],c_in=plan['convolution_c'],
                    weight_reuse=True)
                if phase_target is not None:
                    destination,phase,channel_offset = phase_target
                    _scatter_phase_tile(engine,destination,tile,chunk['oc0'],
                                        plan['oc_chunk'],phase,channel_offset,scratch)
                elif plan['oc_chunk'] >= udc.UE_VECTOR_SIZE:
                    shared._scatter_conv_tile(engine,dst,tile,chunk['oc0'],plan['oc_chunk'])
                else:
                    # Strided output cannot start on an interior SRAM lane.
                    # Stage each packed pixel at row zero before writing it.
                    oy,ox = tile[:2]
                    _write_subvector_pixels(engine,channels=plan['oc_chunk'],scratch=scratch,
                        source_sram=shared._WB_SRAM_ADDRESS,th=th,tw=tw,
                        destination=dst.address+(oy*dst.width+ox)*dst.physical_channels*2,
                        destination_pixel_bytes=dst.physical_channels*2,
                        destination_row_pixels=dst.width,
                        channel_offset=chunk['oc0']*2)


def _merge_step(skip, dst, engines=1):
    """Rows (halo destination) or pixels per DMA round of the skip copy."""
    pixel = skip.physical_channels*2
    if dst.width != skip.width:
        step,count = max(1,udc.URAM_NEAR_FULL_SIZE//(skip.width*pixel)),skip.height
    else:
        step,count = max(1,udc.URAM_NEAR_FULL_SIZE//pixel),skip.height*skip.width
    if engines > 1:
        step = max(1,min(step,-(-count//engines)))
    return step,count


def emit_merge(engine, sources, dst, select=None, step=None):
    """``select`` (a range over DMA rounds) keeps one engine's rounds."""
    skip,*_phases = sources
    pixel = skip.physical_channels*2
    out_pixel = dst.physical_channels*2
    if step is None:
        step,_ = _merge_step(skip,dst)
    # Skip channels occupy the first half; transpose phases the second half.
    if dst.width != skip.width:
        row = skip.width*pixel
        rows = step
        for index,y0 in enumerate(range(0,skip.height,rows)):
            if select is not None and index not in select:
                continue
            n = min(rows,skip.height-y0)
            engine.accelerator_memory_to_sram(skip.address+y0*row,0,0,memcpy_length_bytes=n*row)
            for r in range(n):
                shared._copy_contiguous_or_strided_write(engine,sram=r*row,
                    destination=dst.address+(y0+r)*dst.width*out_pixel,
                    total=row,chunk=pixel,jump=out_pixel)
        return
    take_pixels = step
    for index,start in enumerate(range(0,skip.height*skip.width,take_pixels)):
        if select is not None and index not in select:
            continue
        n = min(take_pixels,skip.height*skip.width-start)
        engine.accelerator_memory_to_sram(skip.address+start*pixel,0,0,memcpy_length_bytes=n*pixel)
        shared._copy_contiguous_or_strided_write(engine,sram=0,
            destination=dst.address+start*out_pixel,total=n*pixel,chunk=pixel,jump=out_pixel)


def _zero_halo(engine, m, zero):
    pixel = m.physical_channels*2
    pitch = m.width*pixel
    block = shared._ACT_TEMPLATE_BYTES
    engine.accelerator_memory_to_sram(zero,0,0,memcpy_length_bytes=block)
    edge = pitch+pixel          # top row + left of row 1; right of row h + bottom row
    for address in (m.address, m.address+(m.height-1)*pitch-pixel):
        for off in range(0,edge,block):
            engine.sram_to_accelerator_memory(0,address+off,0,memcpy_length_bytes=min(block,edge-off))
    per = block//(2*pixel)      # right of row r + left of row r+1 are adjacent
    for r in range(1,m.height-2,per):
        n = min(per,m.height-2-r)
        shared._copy_contiguous_or_strided_write(engine,sram=0,
            destination=m.address+(r+1)*pitch-pixel,total=n*2*pixel,chunk=2*pixel,jump=pitch)


def _pad_rows(src, engines=1):
    rows = max(1,udc.URAM_NEAR_FULL_SIZE//(src.width*src.physical_channels*2))
    if engines > 1:
        rows = max(1,min(rows,-(-src.height//engines)))
    return rows


def emit_pad(engine, src, dst, select=None, rows=None):
    """Dense map -> interior of a halo map (row copies; halo zeroed separately).
    ``select`` (a range over row rounds) keeps one engine's rounds."""
    row = src.width*src.physical_channels*2
    if rows is None:
        rows = _pad_rows(src)
    for index,y0 in enumerate(range(0,src.height,rows)):
        if select is not None and index not in select:
            continue
        n = min(rows,src.height-y0)
        engine.accelerator_memory_to_sram(src.address+y0*row,0,0,memcpy_length_bytes=n*row)
        shared._copy_contiguous_or_strided_write(engine,sram=0,
            destination=dst.address+y0*dst.width*dst.physical_channels*2,
            total=n*row,chunk=row,jump=dst.width*dst.physical_channels*2)


class _ImageParams:
    """params_ue for conv2d_auto: router weight uploads land in the deployment image."""
    def __init__(self, image):
        self.image = image

    def allocate_params_dram(self, size, label=None, align_bytes=64):
        address = self.image.align(align_bytes)
        self.image.data.extend(bytes(size))
        return address

    def dma_write(self, _device, address, data, size):
        self.image.write(address, bytes(data[:size]))
        return size


def _router_kwargs(layer, shapes, op, layouts, scratch, params, cache):
    c,h,w = shapes[op['inputs'][0]]
    return dict(strategy='wino',weight=layer['weight'],bias=layer['bias'],
        ACT_DRAM_ADDR=layouts[op['inputs'][0]].address,OUTPUT_DRAM_ADDR=layouts[op['output']].address,
        c_in=c,in_h=h,in_w=w,kernel_h=3,kernel_w=3,stride_s=1,pad=1,
        oc_count=layer['weight'].shape[0],relu_enable=layer['relu'],
        scratch_addr=scratch,scratch_bytes=ROUTER_SCRATCH,params_ue=params,cache=cache)


def compile_hardware(layers, height, width, router=False, engines=1):
    if router:
        for layer in layers.values():
            if router_wino(layer):
                layer['wino'] = True
    previous = udc.UE_AXI_DATA_WIDTH_BITS
    udc.UE_AXI_DATA_WIDTH_BITS = 256
    try:
        return _compile(layers,height,width,engines)
    finally:
        udc.UE_AXI_DATA_WIDTH_BITS = previous


# Per-worker partial-vector spill buffer (the primary keeps the plan's own scratch).
WORKER_SPILL = 1 << 20


def _shard_conv(group, plan, zero, scratch, relu, phase_target):
    if group.single:
        emit_conv(group.primary,plan,zero,scratch,relu,phase_target)
        return
    if plan['oc_chunk'] % 64:
        spill = max(int(t[2])*int(t[3]) for t in plan['tiles'])*plan['oc_chunk']*2
        if spill > WORKER_SPILL:
            raise RuntimeError('U-Net partial-vector tile spill exceeds the worker spill buffer')
    shared.shard_conv(group,plan,lambda engine,index,select: emit_conv(
        engine,plan,zero,group.scratch(index,scratch),relu,phase_target,select))


def _shard_pad(group, src, dst):
    if group.single:
        emit_pad(group.primary,src,dst)
        return
    rows = _pad_rows(src,group.num_engines)
    group.parallel(-(-src.height//rows),
                   lambda engine,_index,items: emit_pad(engine,src,dst,items,rows))


def _shard_merge(group, sources, dst):
    if group.single:
        emit_merge(group.primary,sources,dst)
        return
    step,count = _merge_step(sources[0],dst,group.num_engines)
    group.parallel(-(-count//step),
                   lambda engine,_index,items: emit_merge(engine,sources,dst,items,step))


def _compile(layers,height,width,engines=1):
    shapes,ops = graph(layers,height,width)
    layouts,scratch = memory_plan(shapes,ops)
    image = shared._ImageBuilder(shared.MODEL_BASE,shared.MODEL_LIMIT)
    zero = image.allocate(torch.zeros(shared._ACT_TEMPLATE_BYTES//2,dtype=torch.bfloat16))
    neg = image.allocate(torch.full((shared._ACT_TEMPLATE_BYTES//2,),float('-inf'),dtype=torch.bfloat16))
    plans = {}
    phase_targets = {}
    padded = padded_tensors(ops)
    view = lambda name: _interior(layouts[name]) if name in padded else layouts[name]
    storage = {}
    for op in ops:
        if op['op'] == 'merge':
            skip = layouts[op['inputs'][0]]
            for phase,source in enumerate(op['inputs'][1:]):
                storage[source] = op['output']
                phase_targets[source] = (view(op['output']),phase,
                                         skip.physical_channels*2)
    params,cache = _ImageParams(image),{}
    for op in ops:
        if op['op'] != 'conv':
            continue
        layer = layers[op['name']]
        if op['wino']:
            # Upload only (empty band); the emit pass below hits the cache.
            shared._WholeGraphEngine(0).conv2d_auto(band=(0,0,0,0),
                **_router_kwargs(layer,shapes,op,layouts,scratch,params,cache))
            continue
        codes = layer['codes']
        oc,c,kh,kw = codes.shape
        chunks = (kh*kw*c+63)//64
        gather = c <= 255 and chunks <= 4 and max(kh*kw*((c+3)//4),oc*chunks) < oc*kh*kw*((c+63)//64)
        blocks = chunks if gather else kh*kw*((c+63)//64)
        weight = dict(precision='if8',codes_packed=codes.contiguous().view(torch.uint8).flatten(),
                      codes_shape=list(codes.shape),layout='gather' if gather else 'channel',
                      block_scales=-layer['scales'][:,None].expand(oc,blocks).contiguous(),bias=layer['bias'])
        # IF8 stores one [oc][tap] pattern; hardware replays it from bank Z.
        plans[op['name']] = shared._prepare_conv_plan(op,weight,layouts[op['inputs'][0]],
            shared._layout_for_conv(shapes[op['output']]) if op['output'] in padded else layouts[op['output']],
            image,min_oc_chunk=8)
        if op['output'] in padded:
            plans[op['name']]['destination'] = view(op['output'])
    base = image.align(64)
    engine = shared._WholeGraphEngine(base)
    # engines == 1: no scheduler, every op emitted exactly as before.
    group = shared.wge.EngineGroup(engine,engines,make_engine=shared._WorkerEmitter,
                                   worker_scratch_bytes=WORKER_SPILL)
    engine.start_capture()
    group.begin()
    entries = []
    zeroed = set()
    for op in ops:
        start = engine.capture_count
        sources = [layouts[name] for name in op['inputs']]
        dst = layouts[op['output']]
        target = storage.get(op['output'],op['output'])
        if target in padded and target not in zeroed:
            # Halo border only; a few row-edge DMAs on the primary.
            _zero_halo(engine,layouts[target],zero)
            zeroed.add(target)
        if op['op'] == 'conv' and op['wino']:
            # conv2d_auto owns its own scratch/registers: primary only.
            group.on_primary(lambda primary,op=op: primary.conv2d_auto(
                **_router_kwargs(layers[op['name']],shapes,op,layouts,scratch,params,cache)))
        elif op['op'] == 'conv':
            _shard_conv(group,plans[op['name']],zero,scratch,
                        layers[op['name']]['relu'],phase_targets.get(op['name']))
        elif op['op'] == 'maxpool':
            shared._shard_maxpool(group,op,sources[0],dst,neg)
        elif op['op'] == 'pad':
            _shard_pad(group,sources[0],view(op['output']))
        else:
            _shard_merge(group,sources,view(op['output']))
        entries.append(dict(name=op['name'],start=start,stop=engine.capture_count))
    group.finish()
    engine.generate_instruction_halt()
    engine.stop_capture()
    program = b''.join(inst.get_bytes() for inst in engine.capture_buffer)
    image.write(base,program)
    hardware = dict(activation_bank_rows=udc.URAM_ROWS, resolution=[width,height],model_base=shared.MODEL_BASE,
        model_image=shared._bytes_tensor(image.data),program_address=base,
        program_offset=base-shared.MODEL_BASE,program_size=len(program),
        model_sha256=hashlib.sha256(image.data).hexdigest(),
        program_sha256=hashlib.sha256(program).hexdigest(),
        tensors={name:layout.manifest() for name,layout in layouts.items()},
        scratch=scratch,operations=entries)
    multi = group.manifest(base,len(program))
    if multi is not None:
        hardware['multi_engine'] = multi
    validate(layers,hardware)
    return hardware


def validate(layers, hardware):
    validate_64_lane_artifact(hardware, model='U-Net')
    width,height = hardware['resolution']
    shapes,ops = graph(layers,height,width)
    layouts,scratch = memory_plan(shapes,ops)
    if hardware['tensors'] != {name:m.manifest() for name,m in layouts.items()} or hardware['scratch'] != scratch:
        raise RuntimeError('U-Net tensor memory plan mismatch')
    image = hardware['model_image']
    if image.dtype != torch.uint8 or image.ndim != 1 or not 0 < image.numel() <= shared.MODEL_LIMIT-shared.MODEL_BASE:
        raise RuntimeError('invalid U-Net deployment image')
    raw = shared._tensor_bytes(image)
    if hardware['model_base'] != shared.MODEL_BASE or hashlib.sha256(raw).hexdigest() != hardware['model_sha256']:
        raise RuntimeError('U-Net deployment image checksum/base mismatch')
    offset,size = hardware['program_offset'],hardware['program_size']
    if offset < 0 or offset%64 or size <= 0 or size%64 or offset+size != len(raw) or hardware['program_address'] != shared.MODEL_BASE+offset:
        raise RuntimeError('invalid U-Net program bounds')
    program = raw[offset:offset+size]
    if hashlib.sha256(program).hexdigest() != hardware['program_sha256']:
        raise RuntimeError('U-Net program checksum mismatch')
    types = shared._instruction_types(program)
    if types.count(udc.INSTRUCTION_HALT) != 1 or udc.INSTRUCTION_SWI in types:
        raise RuntimeError('U-Net requires exactly one HALT and no SWI')
    halt = types.index(udc.INSTRUCTION_HALT)
    if any(t != udc.INSTRUCTION_NOP for t in types[halt+1:]):
        raise RuntimeError('non-terminal U-Net HALT')
    cursor = 0
    if len(hardware['operations']) != len(ops):
        raise RuntimeError('U-Net operation manifest mismatch')
    for entry,op in zip(hardware['operations'],ops):
        if entry['name'] != op['name'] or entry['start'] != cursor or entry['stop'] <= cursor:
            raise RuntimeError('U-Net operation range mismatch')
        cursor = entry['stop']
    if cursor != halt:
        raise RuntimeError('U-Net operations do not end at HALT')
    shared._scan_queue_configs(program,0,len(program))
    issues = udc.check_isa_jumps(shared.decode_precompiled_program(hardware),hardware['program_address'])
    if issues:
        raise RuntimeError(str(issues))
    # One engine: no rendezvous flags. N engines: every worker image + round count.
    shared.validate_engine_programs(hardware.get('multi_engine'),program,
                                    hardware['program_address'],model='U-Net')


class WholeGraphBackend:
    def __init__(self,engine,hardware,timeout=300,trace_directory=None):
        validate_64_lane_artifact(hardware, model='U-Net')
        validate_activation_bank_rows(hardware, udc.URAM_ROWS, model="U-Net")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be finite and positive')
        self.ue,self.hw,self.timeout = engine,hardware,timeout
        self.trace_directory = trace_directory
        self.cycles = self.kicks = 0
        self.trace_result = None
        self.trace_export_s = 0.0
        # Worker handles before any upload; inert for a one-engine image.
        self.workers = shared.wge.WorkerRuntime(engine,hardware.get('multi_engine'),timeout_s=timeout)
        self.engines = self.workers.engines
        self.model_upload_bytes = hardware['model_image'].numel()
        start = time.perf_counter()
        written = engine.dma_write(engine.h2c_device,hardware['model_base'],hardware['model_image'],self.model_upload_bytes)
        if written != self.model_upload_bytes:
            raise RuntimeError('short U-Net model upload')
        self.model_upload_s = time.perf_counter()-start
        self.workers.load()

    @property
    def worker_starts(self):
        return self.workers.worker_starts

    def execute(self,x):
        width,height = self.hw['resolution']
        if tuple(x.shape) != (3,height,width):
            raise ValueError('input resolution is not the compiled profile; rebuild bin')
        ue = self.ue
        packed = udc.conv2d_pack_activation_map(x.to(torch.bfloat16),0)
        nbytes = packed.numel()*2
        if ue.is_queue_busy():
            raise RuntimeError('U-Net engine is busy')
        if ue.dma_write(ue.h2c_device,shared.INPUT_BASE,packed,nbytes) != nbytes:
            raise RuntimeError('short U-Net input upload')
        starts_before = self.workers.worker_starts
        # Workers first (a first-run flag pre-clear also runs a stub on the
        # primary, so its HALT cause is cleared only afterwards).
        self.workers.start()
        ue.write_reg32(udc.UE_INT_REG,1)
        ue.start_execute_from_dram(self.hw['program_address'])
        self.kicks += 1
        deadline = time.monotonic()+self.timeout
        while (ue.read_reg32(udc.UE_INT_REG)&3) != udc.INT_CAUSE_HALT or ue.is_queue_busy():
            if time.monotonic() >= deadline:
                raise TimeoutError('U-Net whole graph did not reach HALT')
            time.sleep(0.0001)
        self.workers.wait(deadline)
        if self.workers.worker_starts-starts_before != self.engines-1:
            raise RuntimeError('U-Net worker-start contract was violated')
        self.cycles = ue.read_latency_cycles()
        if self.trace_directory is not None:
            from read_trace import generate_circular_tail_trace
            start = time.perf_counter()
            path = Path(self.trace_directory).expanduser()/f'unet_{width}x{height}_tail.csv'
            instructions = shared.decode_precompiled_program(self.hw)
            labels = [''] * len(instructions)
            for entry in self.hw['operations']:
                labels[entry['start']:entry['stop']] = [entry['name']]*(entry['stop']-entry['start'])
            self.trace_result = generate_circular_tail_trace(ue,path,
                instructions=instructions,instruction_labels=labels,
                program_dram_addr=self.hw['program_address'])
            self.trace_export_s = time.perf_counter()-start
        out = self.hw['tensors']['outc']
        flat = torch.empty(out['size_bytes']//2,dtype=torch.bfloat16)
        if ue.dma_read(ue.c2h_device,out['address'],flat,out['size_bytes']) != out['size_bytes']:
            raise RuntimeError('short U-Net output read')
        return flat.reshape(height,width,out['physical_channels'])[...,:2].permute(2,0,1).contiguous()
