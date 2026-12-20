"""CTA-budgeted TileLang PPU token dispatch."""

from __future__ import annotations

import torch

from ..constants import DEDUP_BUILDER_WARPS
from ._compile_cache import CompileCache
from .planning import MoonEPCommPlan, _check_plan_tensor, _validate_dedup_plan
from .sync import BARRIER_TIMEOUT_CYCLES, launch_inter_rank_sync


_BULK_HIDDEN = 512 // 2
_compile_cached = CompileCache()


def _compile_dispatch_rows(
    *,
    R: int,
    S: int,
    H: int,
    K: int,
    NvS: int,
    NvS_padded: int,
    zero_groups: int,
    meta_stride: int,
    with_weights: bool,
    build_dedup_map: bool,
    num_sms: int,
):
    """Scatter rows, emit duplicate lists, and clear padding in one grid."""
    routes = S * K
    keys = R * S
    data_warps = 6
    builder_warps = DEDUP_BUILDER_WARPS if build_dedup_map else 0
    builder_start = data_warps + 1  # One warp clears padding.
    cta_threads = (builder_start + builder_warps) * 32
    tokens_per_cta = (S + num_sms - 1) // num_sms
    data_rounds = (tokens_per_cta + data_warps - 1) // data_warps
    emit_grid_threads = num_sms * max(1, builder_warps) * 32
    emit_rounds = (keys + emit_grid_threads - 1) // emit_grid_threads
    full_chunks = H // _BULK_HIDDEN
    tail_begin = full_chunks * _BULK_HIDDEN
    tail_words = (H - tail_begin) // 2

    def build():
        import tilelang
        import tilelang.ppu.language as T
        from .primitives import fast_bulk_load_512, fast_bulk_store_512

        builder_barrier_id = 8
        atomic_seq_cst = 5  # HGCC __ATOMIC_SEQ_CST

        @T.macro
        def sync_builder_block():
            # The named barrier lacks a compiler memory clobber. Keep scratch
            # accesses on their respective sides without adding a device fence.
            T.call_extern("void", "__atomic_signal_fence", atomic_seq_cst)
            T.sync_threads(builder_barrier_id, builder_warps * 32)
            T.call_extern("void", "__atomic_signal_fence", atomic_seq_cst)

        @T.macro
        def sync_builders(bar, cta, warp, lane):
            # One thread per CTA publishes the builders' writes. The final
            # arrival flips the sign bit; the second barrier restores zero.
            sync_builder_block()
            if num_sms > 1 and warp == builder_start and lane == 0:
                step = T.if_then_else(cta == 0, (1 << 31) - (num_sms - 1), 1)
                old = T.atomic_add(
                    bar[0], step, memory_order="release", scope="device", return_prev=True
                )
                start = T.alloc_local((1,), T.uint64)
                start[0] = T.call_extern("uint64", "clock64")
                cur = T.alloc_local((1,), T.int32)
                cur[0] = T.atomic_load(bar[0], memory_order="acquire", scope="device")
                while (old ^ cur[0]) >= 0:
                    if (
                        T.call_extern("uint64", "clock64") - start[0]
                        > T.uint64(BARRIER_TIMEOUT_CYCLES)
                    ):
                        T.call_extern("void", "__builtin_trap")
                    cur[0] = T.atomic_load(bar[0], memory_order="acquire", scope="device")
            sync_builder_block()

        @T.macro
        def emit_tables(
            masks, kidx_to_loff, dup_groups, dup_loffs, dup_counts, tid, lane
        ):
            for round_idx in T.serial(emit_rounds):
                key = tid + round_idx * emit_grid_threads
                mask = T.alloc_local((1,), T.uint32)
                mask[0] = T.uint32(0)
                if key < keys:
                    mask[0] = T.reinterpret(masks[key], T.uint32)
                count = T.cast(T.popcount(mask[0]), T.int32)
                # Both warp totals fit in separate 16-bit fields (K <= 32).
                prefix = T.alloc_local((1,), T.int32)
                carry = T.alloc_local((1,), T.int32)
                packed = T.if_then_else(count > 1, (1 << 16) + count - 1, 0)
                prefix[0] = packed
                for step in T.unroll(5):
                    carry[0] = T.shfl_up(prefix[0], 1 << step)
                    if lane >= 1 << step:
                        prefix[0] += carry[0]
                group_base = T.alloc_local((1,), T.int32)
                loff_base = T.alloc_local((1,), T.int32)
                group_base[0] = 0
                loff_base[0] = 0
                if lane == 31 and prefix[0] != 0:
                    group_base[0] = T.atomic_add(
                        dup_counts[0], prefix[0] >> 16, return_prev=True
                    )
                    loff_base[0] = T.atomic_add(
                        dup_counts[1], prefix[0] & 65535, return_prev=True
                    )
                before = prefix[0] - packed
                group = T.shfl_sync(group_base[0], 31) + (before >> 16)
                begin = T.shfl_sync(loff_base[0], 31) + (before & 65535)
                if count > 1:
                    dup_groups[group * 3 + 1] = begin
                    dup_groups[group * 3 + 2] = count - 1
                    for k in T.unroll(K):
                        bit = T.uint32(1) << k
                        if mask[0] & bit != 0:
                            lower = mask[0] & (bit - T.uint32(1))
                            loff = kidx_to_loff[key * K + k]
                            if lower == 0:
                                dup_groups[group * 3] = loff
                            else:
                                dup_loffs[
                                    begin + T.cast(T.popcount(lower), T.int32) - 1
                                ] = loff

        @T.prim_func
        def moonep_token_dispatch(
            input_ptr: T.handle,
            weights_ptr: T.handle,
            hidden_ptr: T.handle,
            dst_ptr: T.handle,
            rank: T.int32,
            zero_ptr: T.handle,
            meta_ptr: T.handle,
            weights_off: T.int32,
            kidx_ptr: T.handle,
            mask_ptr: T.handle,
            groups_ptr: T.handle,
            loffs_ptr: T.handle,
            counts_ptr: T.handle,
            builder_ptr: T.handle,
            src_info_off: T.int32,
        ):
            input = T.match_buffer(input_ptr, (S * H,), dtype=T.bfloat16)
            weights = T.match_buffer(weights_ptr, (routes,), dtype=T.int32)
            hidden = T.match_buffer(hidden_ptr, (R * NvS_padded * H,), dtype=T.bfloat16)
            dst = T.match_buffer(dst_ptr, (routes,), dtype=T.int32)
            zero_ranges = T.match_buffer(zero_ptr, (zero_groups * 2,), dtype=T.int32)
            meta = T.match_buffer(meta_ptr, (R * meta_stride,), dtype=T.int32)
            masks = T.match_buffer(mask_ptr, (keys,), dtype=T.int32)
            kidx_to_loff = T.match_buffer(kidx_ptr, (keys * K,), dtype=T.int32)
            dup_groups = T.match_buffer(groups_ptr, (NvS * 3,), dtype=T.int32)
            dup_loffs = T.match_buffer(loffs_ptr, (NvS,), dtype=T.int32)
            builder_bar = T.match_buffer(builder_ptr, (1,), dtype=T.int32)
            dup_counts = T.match_buffer(counts_ptr, (2,), dtype=T.int32)
            with T.Kernel(num_sms, threads=cta_threads) as cta:
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32
                if warp < data_warps:
                    for r in T.serial(data_rounds):
                        slot = r * data_warps + warp
                        token = cta * tokens_per_cta + slot
                        if slot < tokens_per_cta and token < S:
                            peers = T.alloc_local((K,), T.int32)
                            row_base = T.alloc_local((K,), T.int64)
                            lane_dst = T.alloc_local((1,), T.int32)
                            lane_dst[0] = -1
                            if lane < K:
                                sk = token * K + lane
                                lane_dst[0] = dst[sk]
                                # Duplicate routes skip the payload but still own a weight.
                                if with_weights:
                                    slot_id = lane_dst[0] ^ (lane_dst[0] >> 31)
                                    owner = slot_id // NvS
                                    meta[
                                        T.cast(owner, T.int64) * meta_stride
                                        + weights_off
                                        + (slot_id - owner * NvS)
                                    ] = weights[sk]
                            for k in T.unroll(K):
                                raw = T.shfl_sync(lane_dst[0], k)
                                peers[k] = -1
                                row_base[k] = 0
                                if raw >= 0:
                                    peer = raw // NvS
                                    peers[k] = peer
                                    row_base[k] = (
                                        T.cast(raw, T.int64)
                                        + T.cast(peer, T.int64) * (NvS_padded - NvS)
                                    ) * H
                            for batch in T.unroll((full_chunks + 7) // 8):
                                stripes = T.alloc_local((8,), T.uint32x4)
                                for u in T.unroll(8):
                                    if batch * 8 + u < full_chunks:
                                        col = (batch * 8 + u) * _BULK_HIDDEN
                                        stripes[u] = fast_bulk_load_512(
                                            input[0],
                                            (T.cast(token, T.int64) * H + col) * 2,
                                            T.bool(False),
                                        )
                                for k in T.unroll(K):
                                    if peers[k] >= 0:
                                        for u in T.unroll(8):
                                            if batch * 8 + u < full_chunks:
                                                col = (batch * 8 + u) * _BULK_HIDDEN
                                                fast_bulk_store_512(
                                                    hidden[0],
                                                    (row_base[k] + col) * 2,
                                                    stripes[u],
                                                    peers[k] != rank,
                                                )

                            # Each lane reads a BF16 pair once for all primary destinations.
                            if tail_words > 0:
                                hidden_words = T.decl_buffer(
                                    (R * NvS_padded * H // 2,),
                                    dtype=T.uint32,
                                    data=hidden.data,
                                )
                                for i in T.serial((tail_words + 31) // 32):
                                    word = i * 32 + lane
                                    if word < tail_words:
                                        col = tail_begin + word * 2
                                        src = T.cast(token, T.int64) * H + col
                                        value = T.ldg32(input[src : src + 2])
                                        for k in T.unroll(K):
                                            if peers[k] >= 0:
                                                dst_word = (row_base[k] + col) // 2
                                                T.atomic_store(
                                                    hidden_words[dst_word],
                                                    value,
                                                    memory_order="relaxed",
                                                    scope="system",
                                                )
                if warp == data_warps:
                    for z in T.serial((zero_groups + num_sms - 1) // num_sms):
                        zero_group = z * num_sms + cta
                        if zero_group < zero_groups:
                            begin = zero_ranges[zero_group * 2]
                            count = zero_ranges[zero_group * 2 + 1]
                            hidden_base = (
                                T.cast(rank, T.int64) * NvS_padded
                                + T.cast(begin, T.int64)
                            ) * H
                            total_hidden = T.cast(count, T.int64) * H
                            bulk_chunks = total_hidden // _BULK_HIDDEN
                            zeros = T.alloc_local((4,), T.uint32)
                            for word in T.unroll(4):
                                zeros[word] = T.uint32(0)
                            for chunk in T.serial(bulk_chunks):
                                offset = hidden_base + chunk * _BULK_HIDDEN
                                fast_bulk_store_512(
                                    hidden[0],
                                    offset * 2,
                                    zeros[T.Ramp(0, 1, 4)],
                                    T.bool(False),
                                )
                            bulk_hidden = bulk_chunks * _BULK_HIDDEN
                            for index in T.serial(
                                lane, total_hidden - bulk_hidden, 32
                            ):
                                hidden[hidden_base + bulk_hidden + index] = (
                                    T.bfloat16(0)
                                )
                            if with_weights:
                                for row in T.serial(lane, count, 32):
                                    meta[
                                        rank * meta_stride
                                        + weights_off
                                        + begin
                                        + row
                                    ] = 0
                if build_dedup_map:
                    if warp >= builder_start:
                        builder_tid = (
                            cta * builder_warps + warp - builder_start
                        ) * 32 + lane
                        for r in T.serial(emit_rounds):
                            key = builder_tid + r * emit_grid_threads
                            if key < keys:
                                masks[key] = 0
                        if builder_tid < 2:
                            dup_counts[builder_tid] = 0
                        sync_builders(builder_bar, cta, warp, lane)
                        for r in T.serial(
                            (NvS + emit_grid_threads - 1) // emit_grid_threads
                        ):
                            loff = builder_tid + r * emit_grid_threads
                            if loff < NvS:
                                info = meta[
                                    T.cast(rank, T.int64) * meta_stride
                                    + src_info_off
                                    + loff
                                ]
                                if info >= 0:
                                    src_rank = info // NvS
                                    offv = info - src_rank * NvS
                                    token = offv // K
                                    ki = offv - token * K
                                    key = src_rank * S + token
                                    kidx_to_loff[key * K + ki] = loff
                                    T.atomic_or(
                                        masks[key],
                                        T.reinterpret(
                                            T.uint32(1) << ki, T.int32
                                        ),
                                        memory_order="relaxed",
                                    )
                        sync_builders(builder_bar, cta, warp, lane)
                        emit_tables(
                            masks,
                            kidx_to_loff,
                            dup_groups,
                            dup_loffs,
                            dup_counts,
                            builder_tid,
                            lane,
                        )
                    # The grid barrier requests cooperative launch: all CTAs
                    # must be resident for the builder rendezvous to progress.
                    T.sync_grid()

        # Small grids benefit from spreading CTAs across compute engines.
        # Larger grids leave batching to the dispatcher.
        return tilelang.compile(
            moonep_token_dispatch,
            execution_backend="tvm_ffi",
            target="ppu",
            compile_flags=["--dopt=3"],
            pass_configs={
                tilelang.ppu.PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG: True,
                tilelang.ppu.PassConfigKey.TL_PPU_ONE_BATCH_PER_CE: num_sms < 32,
                tilelang.ppu.PassConfigKey.TL_PPU_TB_PER_CU: 1,
            },
        )

    return _compile_cached(
        (
            "dispatch-rows",
            R,
            S,
            H,
            K,
            NvS,
            NvS_padded,
            zero_groups,
            meta_stride,
            with_weights,
            build_dedup_map,
            num_sms,
        ),
        build,
    )


def _launch_dispatch(
    ctx: dict,
    hidden_sh: torch.Tensor,
    route_weights_bits: torch.Tensor,
    plan: MoonEPCommPlan,
    *,
    with_weights: bool,
    build_dedup_map: bool,
) -> None:
    """Scatter a plan and publish its peer writes on the current stream."""

    R = int(ctx["R"])
    S = int(ctx["S"])
    H = int(ctx["H"])
    K = int(ctx["K"])
    NvS = int(ctx["NvS"])
    NvS_padded = int(ctx["NvS_padded"])
    hidden_full = ctx["hidden_buf"]
    meta_full = ctx["meta_buf"]

    with torch.cuda.device(hidden_sh.device):
        dispatch_kernel = _compile_dispatch_rows(
            R=R,
            S=S,
            H=H,
            K=K,
            NvS=NvS,
            NvS_padded=NvS_padded,
            zero_groups=2 * (int(ctx["E"]) // R),
            meta_stride=int(ctx["meta_chunk_padded"]),
            with_weights=with_weights,
            build_dedup_map=build_dedup_map,
            num_sms=int(ctx["num_sms"]),
        )
        import tvm_ffi

        with tvm_ffi.use_torch_stream():
            dispatch_kernel(
                hidden_sh.reshape(-1),
                route_weights_bits.reshape(-1).view(torch.int32),
                hidden_full.reshape(-1),
                plan.dst,
                int(ctx["rank"]),
                plan.zero_fill_ranges.reshape(-1),
                meta_full,
                int(ctx["WEIGHTS_OFF"]),
                ctx["kidx_to_loff"],
                ctx["kmask"],
                plan.dup_groups.reshape(-1),
                plan.dup_loffs,
                plan.dup_counts,
                ctx["grid_sync_bar"],
                int(ctx["SRC_INFO_OFF"]),
            )
        launch_inter_rank_sync(ctx)


def _validate_dispatch_plan(
    ctx: dict, plan: MoonEPCommPlan, device: torch.device
) -> None:
    S = int(ctx["S"])
    K = int(ctx["K"])
    R = int(ctx["R"])
    epn = int(ctx["E"]) // R
    _validate_dedup_plan(ctx, plan, device)
    assert plan.N == S * K and plan.R == R and plan.K == K
    _check_plan_tensor(plan.dst, "dst", (S * K,), device)
    _check_plan_tensor(
        plan.zero_fill_ranges, "zero_fill_ranges", (2 * epn, 2), device
    )


def launch_dispatch(
    ctx: dict,
    hidden_sh: torch.Tensor,
    route_weights_sk: torch.Tensor | None,
    plan: MoonEPCommPlan,
    *,
    build_dedup_map: bool = True,
    pdl_trigger: bool = False,
) -> None:
    """Scatter tokens within the requested CTA budget."""
    del pdl_trigger
    S = int(ctx["S"])
    H = int(ctx["H"])
    K = int(ctx["K"])
    assert hidden_sh.dtype == torch.bfloat16 and hidden_sh.is_contiguous(), (
        "hidden_sh must be contiguous bf16"
    )
    assert hidden_sh.device == ctx["hidden_buf"].device, (
        "hidden_sh must be on the buffer device"
    )
    assert tuple(hidden_sh.shape) == (S, H), (
        f"hidden_sh must be shape [S={S}, H={H}], got {tuple(hidden_sh.shape)}"
    )
    _validate_dispatch_plan(ctx, plan, hidden_sh.device)
    with_weights = route_weights_sk is not None
    if with_weights:
        assert (
            route_weights_sk.dtype == torch.float32 and route_weights_sk.is_contiguous()
        ), "route_weights_sk must be contiguous fp32"
        assert tuple(route_weights_sk.shape) == (S, K), (
            f"route_weights_sk must be shape [S={S}, K={K}], "
            f"got {tuple(route_weights_sk.shape)}"
        )
        assert route_weights_sk.device == hidden_sh.device
    if route_weights_sk is None:
        route_weights_sk = plan.dst
    # A contiguous BF16 view can start halfway through a 32-bit word.
    if hidden_sh.data_ptr() % 4:
        hidden_sh = hidden_sh.clone()
    _launch_dispatch(
        ctx,
        hidden_sh,
        route_weights_sk,
        plan,
        with_weights=with_weights,
        build_dedup_map=build_dedup_map,
    )
