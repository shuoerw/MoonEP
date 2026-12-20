"""CTA-budgeted TileLang PPU token combine."""

from __future__ import annotations

import torch

from ._compile_cache import CompileCache
from .sync import launch_inter_rank_sync


_THREADS = 256
_WARPS = _THREADS // 32
_BULK_HIDDEN = 512 // 2
_compile_cached = CompileCache()


def _compile_combine(
    *,
    R: int,
    S: int,
    H: int,
    K: int,
    NvS: int,
    NvS_padded: int,
    meta_stride: int,
    with_weights: bool,
    num_sms: int,
):
    grid_blocks = num_sms
    # Bulk primitives require word alignment, not transaction-width alignment.
    # Even H keeps every bf16 row word-aligned; only copy complete chunks.
    full_chunks = H // _BULK_HIDDEN
    bulk_hidden = full_chunks * _BULK_HIDDEN
    tail_hidden = H - bulk_hidden
    tail_256_chunks = (tail_hidden * 2) // 256
    tail_after_256 = tail_hidden - tail_256_chunks * (256 // 2)
    tail_128_chunks = (tail_after_256 * 2) // 128
    scalar_hidden = (
        bulk_hidden + tail_256_chunks * (256 // 2) + tail_128_chunks * (128 // 2)
    )
    scalar_pairs = (H - scalar_hidden) // 2
    # The last warp gathers route weights when requested.
    acc_warps = _WARPS - 1
    # Pair independent remote route loads to expose memory-level parallelism.
    route_pair_batches = (K + 1) // 2

    def build():
        import tilelang
        import tilelang.ppu.language as T
        from .primitives import (
            fast_bulk_load_128,
            fast_bulk_load_256,
            fast_bulk_load_512,
            fast_bulk_store_512,
        )

        @T.macro
        def accumulate_tail(
            hidden_full,
            route_addresses,
            route_peers,
            route_primary,
            rank,
            hidden_offset,
            sums,
            values_per_lane,
        ):
            for value in T.serial(values_per_lane):
                sums[value] = T.float32(0)
            for k in T.serial(K):
                if route_primary[k] != 0:
                    values = T.alloc_local((values_per_lane,), T.bfloat16)
                    address = route_addresses[k] + hidden_offset
                    if values_per_lane == 4:
                        values[0:4] = T.reinterpret(
                            fast_bulk_load_256(
                                hidden_full[0],
                                address * 2,
                                route_peers[k] != rank,
                            ),
                            "bfloat16x4",
                        )
                    else:
                        values[0:2] = T.reinterpret(
                            fast_bulk_load_128(
                                hidden_full[0],
                                address * 2,
                                route_peers[k] != rank,
                            ),
                            "bfloat16x2",
                        )
                    for value in T.serial(values_per_lane):
                        sums[value] += T.cast(values[value], T.float32)

        @T.macro
        def store_tail(output, token, hidden_offset, lane, sums, values_per_lane):
            for value in T.unroll(values_per_lane):
                output[
                    T.cast(token, T.int64) * H
                    + hidden_offset
                    + (value // 2) * (128 // 2)
                    + lane * 2
                    + value % 2
                ] = T.cast(sums[value], T.bfloat16)

        @T.prim_func
        def kernel(
            output_ptr: T.handle,
            output_weights_ptr: T.handle,
            hidden_full_ptr: T.handle,
            meta_ptr: T.handle,
            dst_ptr: T.handle,
            rank: T.int32,
            weights_off: T.int32,
        ):
            output = T.match_buffer(output_ptr, (S * H,), dtype=T.bfloat16)
            output_weights = T.match_buffer(output_weights_ptr, (S * K,), dtype=T.int32)
            hidden_full = T.match_buffer(
                hidden_full_ptr,
                (R * NvS_padded * H,),
                dtype=T.bfloat16,
            )
            meta = T.match_buffer(meta_ptr, (R * meta_stride,), dtype=T.int32)
            dst = T.match_buffer(dst_ptr, (S * K,), dtype=T.int32)
            with T.Kernel(
                grid_blocks,
                threads=_THREADS,
            ) as bx:
                tx = T.get_thread_binding()
                warp = tx // 32
                lane = tx % 32
                route_addresses = T.alloc_shared((K,), T.int64, scope="shared")
                route_peers = T.alloc_shared((K,), T.int32, scope="shared")
                route_primary = T.alloc_shared((K,), T.int32, scope="shared")
                if with_weights:
                    route_loffs = T.alloc_shared((K,), T.int32, scope="shared")
                for tile in T.serial((S + grid_blocks - 1) // grid_blocks):
                    token = tile * grid_blocks + bx
                    if token < S:
                        if tx < K:
                            k = tx
                            destination = dst[token * K + k]
                            raw = T.if_then_else(
                                destination < 0,
                                -destination - 1,
                                destination,
                            )
                            peer = raw // NvS
                            loff = raw - peer * NvS
                            route_addresses[k] = (
                                T.cast(peer, T.int64) * NvS_padded * H
                                + T.cast(loff, T.int64) * H
                            )
                            route_peers[k] = peer
                            route_primary[k] = destination >= 0
                            if with_weights:
                                route_loffs[k] = loff
                        T.sync_threads()

                        acc_active = warp < acc_warps
                        if with_weights:
                            if warp == acc_warps:
                                if lane < K:
                                    output_weights[token * K + lane] = meta[
                                        route_peers[lane] * meta_stride
                                        + weights_off
                                        + route_loffs[lane]
                                    ]
                        if acc_active:
                            for chunk0 in T.serial(warp, full_chunks, 2 * acc_warps):
                                chunk1 = chunk0 + acc_warps
                                sums0 = T.alloc_local((8,), T.float32)
                                sums1 = T.alloc_local((8,), T.float32)
                                for value in T.serial(8):
                                    sums0[value] = T.float32(0)
                                    sums1[value] = T.float32(0)
                                for pair in T.unroll(route_pair_batches):
                                    first_k = pair * 2
                                    second_k = first_k + 1
                                    second_valid = second_k < K
                                    second_safe = T.if_then_else(
                                        second_valid, second_k, 0
                                    )
                                    first_values = T.alloc_local((8,), T.bfloat16)
                                    second_values = T.alloc_local((8,), T.bfloat16)

                                    if route_primary[first_k] != 0:
                                        first_address = (
                                            route_addresses[first_k]
                                            + chunk0 * _BULK_HIDDEN
                                        )
                                        first_values[0:8] = T.reinterpret(
                                            fast_bulk_load_512(
                                                hidden_full[0],
                                                first_address * 2,
                                                route_peers[first_k] != rank,
                                            ),
                                            "bfloat16x8",
                                        )
                                    if second_valid and route_primary[second_safe] != 0:
                                        second_address = (
                                            route_addresses[second_safe]
                                            + chunk0 * _BULK_HIDDEN
                                        )
                                        second_values[0:8] = T.reinterpret(
                                            fast_bulk_load_512(
                                                hidden_full[0],
                                                second_address * 2,
                                                route_peers[second_safe] != rank,
                                            ),
                                            "bfloat16x8",
                                        )
                                    for value in T.unroll(8):
                                        if route_primary[first_k] != 0:
                                            sums0[value] += T.cast(
                                                first_values[value], T.float32
                                            )
                                        if (
                                            second_valid
                                            and route_primary[second_safe] != 0
                                        ):
                                            sums0[value] += T.cast(
                                                second_values[value], T.float32
                                            )

                                    if chunk1 < full_chunks:
                                        if route_primary[first_k] != 0:
                                            first_address = (
                                                route_addresses[first_k]
                                                + chunk1 * _BULK_HIDDEN
                                            )
                                            first_values[0:8] = T.reinterpret(
                                                fast_bulk_load_512(
                                                    hidden_full[0],
                                                    first_address * 2,
                                                    route_peers[first_k] != rank,
                                                ),
                                                "bfloat16x8",
                                            )
                                        if (
                                            second_valid
                                            and route_primary[second_safe] != 0
                                        ):
                                            second_address = (
                                                route_addresses[second_safe]
                                                + chunk1 * _BULK_HIDDEN
                                            )
                                            second_values[0:8] = T.reinterpret(
                                                fast_bulk_load_512(
                                                    hidden_full[0],
                                                    second_address * 2,
                                                    route_peers[second_safe] != rank,
                                                ),
                                                "bfloat16x8",
                                            )
                                        for value in T.unroll(8):
                                            if route_primary[first_k] != 0:
                                                sums1[value] += T.cast(
                                                    first_values[value], T.float32
                                                )
                                            if (
                                                second_valid
                                                and route_primary[second_safe] != 0
                                            ):
                                                sums1[value] += T.cast(
                                                    second_values[value], T.float32
                                                )
                                result0 = T.alloc_local((4,), T.uint32)
                                result1 = T.alloc_local((4,), T.uint32)
                                for word in T.unroll(4):
                                    low0 = T.cast(sums0[word * 2], T.bfloat16)
                                    high0 = T.cast(sums0[word * 2 + 1], T.bfloat16)
                                    result0[word] = T.cast(
                                        T.reinterpret(low0, T.uint16), T.uint32
                                    ) | (
                                        T.cast(T.reinterpret(high0, T.uint16), T.uint32)
                                        << 16
                                    )
                                    if chunk1 < full_chunks:
                                        low1 = T.cast(sums1[word * 2], T.bfloat16)
                                        high1 = T.cast(sums1[word * 2 + 1], T.bfloat16)
                                        result1[word] = T.cast(
                                            T.reinterpret(low1, T.uint16), T.uint32
                                        ) | (
                                            T.cast(
                                                T.reinterpret(high1, T.uint16),
                                                T.uint32,
                                            )
                                            << 16
                                        )
                                output_base = T.cast(token, T.int64) * H
                                output0 = output_base + chunk0 * _BULK_HIDDEN
                                fast_bulk_store_512(
                                    output[0],
                                    output0 * 2,
                                    result0[T.Ramp(0, 1, 4)],
                                    T.bool(False),
                                )
                                if chunk1 < full_chunks:
                                    output1 = output_base + chunk1 * _BULK_HIDDEN
                                    fast_bulk_store_512(
                                        output[0],
                                        output1 * 2,
                                        result1[T.Ramp(0, 1, 4)],
                                        T.bool(False),
                                    )

                            if tail_256_chunks > 0 and warp == 0:
                                sums = T.alloc_local((4,), T.float32)
                                accumulate_tail(
                                    hidden_full,
                                    route_addresses,
                                    route_peers,
                                    route_primary,
                                    rank,
                                    bulk_hidden,
                                    sums,
                                    4,
                                )
                                store_tail(output, token, bulk_hidden, lane, sums, 4)

                            if tail_128_chunks > 0 and warp == 0:
                                sums = T.alloc_local((2,), T.float32)
                                hidden_offset = bulk_hidden + tail_256_chunks * (256 // 2)
                                accumulate_tail(
                                    hidden_full,
                                    route_addresses,
                                    route_peers,
                                    route_primary,
                                    rank,
                                    hidden_offset,
                                    sums,
                                    2,
                                )
                                store_tail(
                                    output, token, hidden_offset, lane, sums, 2
                                )

                            if scalar_pairs > 0 and warp == 0:
                                if lane < scalar_pairs:
                                    # A partial stripe must not read the next row or
                                    # the unmapped page after the final peer shard.
                                    scalar_sums = T.alloc_local((2,), T.float32)
                                    scalar_sums[0] = T.float32(0)
                                    scalar_sums[1] = T.float32(0)
                                    for k in T.serial(K):
                                        if route_primary[k] != 0:
                                            address = (
                                                route_addresses[k]
                                                + scalar_hidden
                                                + lane * 2
                                            )
                                            word = T.decl_buffer(
                                                (R * NvS_padded * H // 2,),
                                                dtype=T.int32,
                                                data=hidden_full.data,
                                            )
                                            values = T.alloc_local((2,), T.bfloat16)
                                            values[0:2] = T.reinterpret(
                                                T.atomic_load(
                                                    word[address // 2],
                                                    memory_order="relaxed",
                                                    scope="system",
                                                ),
                                                "bfloat16x2",
                                            )
                                            for value in T.unroll(2):
                                                scalar_sums[value] += T.cast(
                                                    values[value], T.float32
                                                )
                                    store_tail(
                                        output,
                                        token,
                                        scalar_hidden,
                                        lane,
                                        scalar_sums,
                                        2,
                                    )
                        T.sync_threads()

        return tilelang.compile(
            kernel,
            execution_backend="tvm_ffi",
            target="ppu",
            compile_flags=["--dopt=3"],
            pass_configs={
                tilelang.ppu.PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG: True,
                tilelang.ppu.PassConfigKey.TL_PPU_ONE_BATCH_PER_CE: False,
                tilelang.ppu.PassConfigKey.TL_PPU_TB_PER_CU: 1,
            },
        )

    return _compile_cached(
        (
            "combine",
            num_sms,
            R,
            S,
            H,
            K,
            NvS,
            NvS_padded,
            meta_stride,
            with_weights,
        ),
        build,
    )


def _compile_warp_combine(
    *, R, S, H, K, NvS, NvS_padded, meta_stride, with_weights, num_sms
):
    """Persistent warp-per-token gather for complete 512-byte stripes."""
    threads = 1024
    warps = threads // 32
    data_warps = warps - (2 if with_weights else 0)
    chunks = H // _BULK_HIDDEN
    depth = min(8, max(2, 128 // R))
    tokens_per_cta = (S + num_sms - 1) // num_sms
    key = (
        "warp-combine",
        R,
        S,
        H,
        K,
        NvS,
        NvS_padded,
        meta_stride,
        with_weights,
        num_sms,
    )

    def build():
        import tilelang
        import tilelang.ppu.language as T
        from .primitives import fast_bulk_load_512, fast_bulk_store_512

        @T.prim_func
        def moonep_token_combine(
            out_ptr: T.handle,
            weights_ptr: T.handle,
            hidden_ptr: T.handle,
            meta_ptr: T.handle,
            dst_ptr: T.handle,
            rank: T.int32,
            weights_off: T.int32,
        ):
            out = T.match_buffer(out_ptr, (S * H,), T.bfloat16)
            out_weights = T.match_buffer(weights_ptr, (S * K,), T.int32)
            hidden = T.match_buffer(hidden_ptr, (R * NvS_padded * H,), T.bfloat16)
            meta = T.match_buffer(meta_ptr, (R * meta_stride,), T.int32)
            dst = T.match_buffer(dst_ptr, (S * K,), T.int32)
            with T.Kernel(num_sms, threads=threads) as bx:
                tx = T.get_thread_binding()
                if tx // 32 < data_warps:
                    for round_idx in T.serial(
                        (tokens_per_cta + data_warps - 1) // data_warps
                    ):
                        offset_in_cta = round_idx * data_warps + tx // 32
                        token = bx * tokens_per_cta + offset_in_cta
                        if offset_in_cta < tokens_per_cta and token < S:
                            for group in T.unroll((chunks + depth - 1) // depth):
                                sums = T.alloc_local((depth * 8,), T.float32)
                                values = T.alloc_local((depth * 8,), T.bfloat16)
                                for i in T.unroll(depth * 8):
                                    sums[i] = T.float32(0)
                                for k in T.serial(K):
                                    raw = dst[token * K + k]
                                    if raw >= 0:
                                        peer = raw // NvS
                                        row = T.cast(raw, T.int64) + T.cast(
                                            peer, T.int64
                                        ) * (NvS_padded - NvS)
                                        for u in T.unroll(depth):
                                            chunk = group * depth + u
                                            if chunk < chunks:
                                                offset = (
                                                    row * H + chunk * _BULK_HIDDEN
                                                ) * 2
                                                values[u * 8 : u * 8 + 8] = (
                                                    T.reinterpret(
                                                        fast_bulk_load_512(
                                                            hidden[0],
                                                            offset,
                                                            peer != rank,
                                                        ),
                                                        "bfloat16x8",
                                                    )
                                                )
                                        for u in T.unroll(depth):
                                            if group * depth + u < chunks:
                                                for j in T.unroll(8):
                                                    sums[u * 8 + j] += T.cast(
                                                        values[u * 8 + j], T.float32
                                                    )
                                for u in T.unroll(depth):
                                    chunk = group * depth + u
                                    if chunk < chunks:
                                        result = T.alloc_local((8,), T.bfloat16)
                                        for j in T.unroll(8):
                                            result[j] = T.cast(
                                                sums[u * 8 + j], T.bfloat16
                                            )
                                        fast_bulk_store_512(
                                            out[0],
                                            (
                                                T.cast(token, T.int64) * H
                                                + chunk * _BULK_HIDDEN
                                            )
                                            * 2,
                                            T.reinterpret(
                                                result[T.Ramp(0, 1, 8)], "uint32x4"
                                            ),
                                            T.bool(False),
                                        )
                if with_weights and tx // 32 >= data_warps:
                    for w in T.serial((tokens_per_cta * K + 63) // 64):
                        i = w * 64 + tx - data_warps * 32
                        sk = bx * tokens_per_cta * K + i
                        if i < tokens_per_cta * K and sk < S * K:
                            encoded = dst[sk]
                            raw = encoded ^ (encoded >> 31)
                            peer = raw // NvS
                            out_weights[sk] = meta[
                                T.cast(peer, T.int64) * meta_stride
                                + weights_off
                                + (raw - peer * NvS)
                            ]

        return tilelang.compile(
            moonep_token_combine,
            execution_backend="tvm_ffi",
            target="ppu",
            compile_flags=["--dopt=3"],
            pass_configs={
                tilelang.ppu.PassConfigKey.TL_PPU_D2D_DISPATCH_PINGPONG: True,
                tilelang.ppu.PassConfigKey.TL_PPU_ONE_BATCH_PER_CE: False,
                tilelang.ppu.PassConfigKey.TL_PPU_TB_PER_CU: 1,
            },
        )

    return _compile_cached(key, build)


def _launch_combine(
    ctx: dict,
    output_sh: torch.Tensor,
    dst: torch.Tensor,
    output_weight_bits: torch.Tensor,
    *,
    with_weights: bool,
) -> None:
    R = int(ctx["R"])
    S = int(ctx["S"])
    H = int(ctx["H"])
    K = int(ctx["K"])
    NvS = int(ctx["NvS"])
    if H % 2 != 0:
        raise ValueError("TileLang PPU combine requires even H")
    if not 0 < K <= 32:
        raise ValueError("TileLang PPU combine requires 1 <= K <= 32")
    hidden = ctx["hidden_buf"]
    meta = ctx["meta_buf"]
    with torch.cuda.device(output_sh.device):
        builder = _compile_warp_combine if H % _BULK_HIDDEN == 0 else _compile_combine
        kernel = builder(
            R=R,
            S=S,
            H=H,
            K=K,
            NvS=NvS,
            NvS_padded=int(ctx["NvS_padded"]),
            meta_stride=int(ctx["meta_chunk_padded"]),
            with_weights=with_weights,
            num_sms=int(ctx["num_sms"]),
        )
        import tvm_ffi

        launch_inter_rank_sync(ctx)
        with tvm_ffi.use_torch_stream():
            kernel(
                output_sh.reshape(-1),
                output_weight_bits.reshape(-1),
                hidden.reshape(-1),
                meta.reshape(-1),
                dst.reshape(-1),
                int(ctx["rank"]),
                int(ctx["WEIGHTS_OFF"]),
            )


def launch_combine(
    ctx: dict,
    output_sh: torch.Tensor,
    dst: torch.Tensor,
    output_sk: torch.Tensor | None = None,
    *,
    pdl_launch: bool = False,
) -> None:
    """Gather remote token contributions within the requested CTA budget."""
    del pdl_launch
    S = int(ctx["S"])
    H = int(ctx["H"])
    K = int(ctx["K"])
    assert output_sh.dtype == torch.bfloat16 and output_sh.is_contiguous(), (
        "hidden_sh must be contiguous bf16"
    )
    assert tuple(output_sh.shape) == (S, H), (
        f"hidden_sh must be shape [S={S}, H={H}], got {tuple(output_sh.shape)}"
    )
    assert dst.dtype == torch.int32 and dst.is_contiguous(), (
        "dst must be contiguous int32"
    )
    assert tuple(dst.shape) == (S * K,), (
        f"dst must be shape [{S * K}], got {tuple(dst.shape)}"
    )
    assert output_sh.device == ctx["hidden_buf"].device, (
        "hidden_sh must be on the buffer device"
    )
    assert dst.device == output_sh.device
    with_weights = output_sk is not None
    if with_weights:
        assert output_sk.dtype == torch.float32 and output_sk.is_contiguous(), (
            "output_sk must be contiguous fp32"
        )
        assert tuple(output_sk.shape) == (S, K), (
            f"output_sk must be shape [S={S}, K={K}], got {tuple(output_sk.shape)}"
        )
        assert output_sk.device == output_sh.device
    if output_sk is None:
        output_sk = dst
    _launch_combine(
        ctx,
        output_sh,
        dst,
        output_sk.reshape(-1).view(torch.int32),
        with_weights=with_weights,
    )
