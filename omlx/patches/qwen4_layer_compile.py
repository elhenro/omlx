# SPDX-License-Identifier: Apache-2.0
"""Compile the Qwen4 MoE backbone decoder layer bodies for decode.

The 40 backbone ``Qwen4ExpDecoderLayer`` bodies are traced once per
``(layer_idx, backend, batch rows, KV capacity bucket)`` and looped in
Python. Caches stay outside the graphs as explicit arrays; the wrapper writes
the updated arrays back into the same cache slots.

Before any layer graph is traced, one uncompiled decode forward at one row and
one at the verify-window width (``mtp_depth + 1``) prove both fused MoE probes
(``qwen35_moe_routed_decode``'s row and window launches), so a compiled graph
never sees the one-time ``mx.eval`` probes inside the routed-expert patch.
"""

from __future__ import annotations

import importlib
import logging
import time
from contextlib import contextmanager
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

_SUPPORTED_ROWS = frozenset(range(1, 9))
_FALLBACK = object()
_STATE_ATTR = "_omlx_layer_compile_state"
_HOOK_ATTR = "_omlx_layer_compile_hooked"
_SENTINEL = object()


class _AllValidated:
    __slots__ = ()

    def __contains__(self, item: Any) -> bool:
        return True

    def add(self, item: Any) -> None:
        return None


@contextmanager
def _hc_validation_paused(language: Any):
    hc_fused = getattr(language, "hc_fused", None)
    original = getattr(hc_fused, "_VALIDATED", None) if hc_fused else None
    if hc_fused is None or original is None:
        yield
        return
    hc_fused._VALIDATED = _AllValidated()
    try:
        yield
    finally:
        hc_fused._VALIDATED = original


class CompileKey(NamedTuple):
    layer_idx: int
    backend: str
    rows: int
    kv_capacity_bucket: int
    position_rank: int = 0
    deferred: bool = False
    has_write: bool = False
    dtype: str = ""
    sdpa_variant: int = 0


def _next_kv_capacity(past_tokens: int) -> int:
    """Smallest power of two capacity that holds ``past_tokens + 1`` keys."""
    needed = max(1, int(past_tokens) + 1)
    return 1 << (needed - 1).bit_length()


def _compile_key(
    layer_idx: int,
    backend: str,
    rows: int,
    kv_capacity_bucket: int,
    *,
    position_rank: int = 0,
    deferred: bool = False,
    has_write: bool = False,
    dtype: str = "",
    sdpa_variant: int = 0,
) -> CompileKey:
    return CompileKey(
        int(layer_idx),
        str(backend),
        int(rows),
        int(kv_capacity_bucket),
        int(position_rank),
        bool(deferred),
        bool(has_write),
        str(dtype),
        int(sdpa_variant),
    )


def _linear_cache_arrays(
    cache: Any,
    *,
    rows: int,
    is_ple: bool,
    conv_shape: tuple[int, ...],
    ssm_shape: tuple[int, ...],
    ple_conv_shape: tuple[int, ...] | None = None,
    ple_hist_shape: tuple[int, ...] | None = None,
    eos_token_id: int = 0,
    dtype: Any = None,
) -> tuple[mx.array, ...]:
    """Unwrap an ``ArraysCache`` to explicit arrays, zeroing batch mismatches."""
    conv = cache[0]
    if conv is None or conv.shape[0] != rows:
        conv = mx.zeros(conv_shape, dtype=dtype)
    ssm = cache[1]
    if ssm is None or ssm.shape[0] != rows:
        ssm = mx.zeros(ssm_shape, dtype=mx.float32)
    if not is_ple:
        return (conv, ssm)
    ple_conv = cache[2]
    if ple_conv is None or ple_conv.shape[0] != rows:
        ple_conv = mx.zeros(ple_conv_shape, dtype=dtype)
    ple_hist = cache[3]
    if ple_hist is None or ple_hist.shape[0] != rows:
        ple_hist = mx.full(ple_hist_shape, int(eos_token_id), dtype=mx.int64)
    return (conv, ssm, ple_conv, ple_hist)


def _write_linear_cache(cache: Any, arrays: tuple[mx.array, ...], is_ple: bool) -> None:
    cache[0] = arrays[0]
    cache[1] = arrays[1]
    if is_ple:
        cache[2] = arrays[2]
        cache[3] = arrays[3]


def _unwrap_full_cache(
    cache: Any, *, rows: int, capacity: int
) -> tuple[mx.array, mx.array, int]:
    """Power-of-two repad of a ``QSAKVCache`` K/V buffer; returns ``(k, v, past)``."""
    if cache.keys is None or cache.values is None:
        raise ValueError("QSA K/V cache is empty")
    past = cache.offset
    if not isinstance(past, int):
        raise ValueError("QSA K/V cache offset is not a scalar int")
    if cache.keys.shape[0] != rows:
        raise ValueError("QSA K/V cache batch does not match the input rows")
    keys, values = cache.keys, cache.values
    if keys.shape[2] != capacity or values.shape[2] != capacity:
        new_k = mx.zeros(
            (rows, keys.shape[1], capacity, keys.shape[3]), dtype=keys.dtype
        )
        new_v = mx.zeros(
            (rows, values.shape[1], capacity, values.shape[3]), dtype=values.dtype
        )
        if past:
            new_k[..., :past, :] = keys[..., :past, :]
            new_v[..., :past, :] = values[..., :past, :]
        cache.keys, cache.values = new_k, new_v
        keys, values = new_k, new_v
    return keys, values, past


def _write_full_cache(
    cache: Any,
    *,
    past: int,
    keys: mx.array,
    values: mx.array,
    raw_index_keys: mx.array,
    index_positions: mx.array,
) -> None:
    """Write the padded K/V buffers, offset and indexer row back to the cache."""
    cache.keys = keys
    cache.values = values
    cache.offset = past + 1
    cache.update_indexer(raw_index_keys, index_positions)


def _make_linear_attention_fn(layer: Any):
    attn = layer["linear_attn"]
    key_dim = attn.key_dim
    head_k = attn.head_k_dim
    head_v = attn.head_v_dim
    nk = attn.num_k_heads
    nv = attn.num_v_heads
    conv_w = attn.conv1d.weight[:, :, 0].T.astype(mx.float32)
    mx.eval(conv_w)
    from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update

    def attn_fn(x: mx.array, conv_state: mx.array, ssm_state: mx.array):
        batch, seq, _ = x.shape
        mixed_qkv = attn.in_proj_qkv(x)
        z = attn.in_proj_z(x)
        b = attn.in_proj_b(x)
        a = attn.in_proj_a(x)
        z4 = z.reshape(batch, seq, -1, head_v)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        new_conv = conv_input[:, -(attn.conv_kernel_size - 1) :, :]
        conv32 = mx.sum(
            conv_input.astype(mx.float32) * conv_w[None, :, :], axis=1
        )
        conv_out = nn.silu(conv32.astype(conv_input.dtype)[:, None, :])
        q, k, v = [
            t.reshape(batch, seq, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [key_dim, 2 * key_dim], -1),
                [nk, nk, nv],
                [head_k, head_k, head_v],
            )
        ]
        q, k = attn._normalize_qk(q, k)
        out, new_ssm = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            attn.A_log,
            attn.dt_bias,
            state=ssm_state,
            mask=None,
            use_kernel=True,
        )
        out = attn.norm(out, z4)
        return attn.out_proj(out.reshape(batch, seq, -1)), new_conv, new_ssm

    return attn_fn


def _make_ple_fn(ple: Any, language: Any):
    pe = ple.ple_embedding
    context_len = pe.context_len
    state_len = ple.short_conv_state_len
    embedding = pe.ngram_embedding
    weight_scale = getattr(embedding, "weight_scale", None)

    def ple_fn(
        hidden: mx.array,
        input_ids: mx.array,
        ple_conv: mx.array,
        ple_hist: mx.array,
    ):
        ids = input_ids.astype(mx.int64)
        hist = mx.concatenate([ple_hist, ids], axis=-1)
        new_hist = hist[:, -context_len:]
        ngram_ids = pe._ngram_indices(hist, ids.shape[1])
        fused = getattr(embedding, "fused", None)
        if fused is not None:
            emb = fused(ngram_ids)
        else:
            emb = embedding._windowed_lookup(ngram_ids, pe._head_row_ranges)
            if emb is None:
                raise RuntimeError("Qwen4 PLE windowed lookup unavailable")
        if weight_scale is not None:
            emb = emb * weight_scale
        emb = emb.reshape(*emb.shape[:-2], -1).astype(hidden.dtype)
        keys = ple.key_proj(emb)
        values = ple.value_proj(emb)
        gated, normed = language._ngram_gate(ple, hidden, keys, values)
        conv_input = mx.concatenate([ple_conv, normed], axis=1)
        new_conv = conv_input[:, -state_len:, :]
        conv_out = nn.silu(language._depthwise_conv1d(ple.conv1d, conv_input))
        return gated + conv_out, new_conv, new_hist

    return ple_fn


def _prepare_one_pass_kernels(attn_fused: Any) -> None:
    for name in ("one_chains", "one_combine"):
        attn_fused._kernel(name)


def _one_pass_sdpa_nkeys(
    attn_fused: Any,
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    gate: mx.array,
    scale_array: mx.array,
    n_keys: mx.array,
):
    _, heads, rows, head_dim = queries.shape
    kv_heads = keys.shape[1]
    gqa = heads // kv_heads
    dtype = queries.dtype
    hpt, sg = attn_fused._ONE_PASS_HPT, attn_fused._ONE_PASS_SG
    chains = 32 * (gqa // hpt)
    maxs, sums, outs = attn_fused._kernel("one_chains")(
        inputs=[queries, keys, values, n_keys, scale_array],
        template=[
            ("T", dtype),
            ("D", head_dim),
            ("GQA", gqa),
            ("HPT", hpt),
            ("SG", sg),
        ],
        grid=(32 * chains, kv_heads, rows),
        threadgroup=(32 * sg, 1, 1),
        output_shapes=[
            (rows * heads * 32,),
            (rows * heads * 32,),
            (rows * heads * head_dim * 32,),
        ],
        output_dtypes=[mx.float32] * 3,
    )
    return attn_fused._kernel("one_combine")(
        inputs=[maxs, sums, outs, gate],
        template=[("T", dtype), ("D", head_dim)],
        grid=(heads * 1024, rows, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(rows, heads * head_dim)],
        output_dtypes=[dtype],
    )[0]


def _make_full_attention_fn(layer: Any, language: Any, sdpa_variant: int):
    attn = layer["self_attn"]
    rotary = attn.rotary_emb
    indexer = attn.indexer
    attn_fused = language.attn_fused
    scale_array = (
        attn_fused._scalar(float(attn.scale), mx.float32)
        if sdpa_variant == 1
        else None
    )
    if sdpa_variant == 1:
        _prepare_one_pass_kernels(attn_fused)

    def attn_fn(
        x: mx.array,
        cached_k: mx.array,
        cached_v: mx.array,
        past: mx.array,
        rotary_positions: mx.array,
    ):
        batch, seq, _ = x.shape
        q_proj_output = attn.q_proj(x)
        k_out = attn.k_proj(x)
        v_out = attn.v_proj(x)
        index_qk = indexer.index_qk_proj(x)
        queries, gate = mx.split(
            q_proj_output.reshape(batch, seq, attn.num_attention_heads, -1),
            2,
            axis=-1,
        )
        gate = gate.reshape(batch, seq, -1)
        queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
        keys = attn.k_norm(
            k_out.reshape(batch, seq, attn.num_key_value_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = v_out.reshape(
            batch, seq, attn.num_key_value_heads, -1
        ).transpose(0, 2, 1, 3)
        queries, keys = rotary.apply_rotary(
            queries, keys, rotary_positions, unsqueeze_dim=1
        )
        capacity = cached_k.shape[2]
        idx = mx.arange(capacity, dtype=mx.int32)
        slot = (idx == past).reshape(1, 1, capacity, 1)
        keys_all = mx.where(slot, keys, cached_k)
        values_all = mx.where(slot, values, cached_v)
        if sdpa_variant == 1:
            n_keys = (past + 1).reshape(1)
            gate_sigmoid = mx.sigmoid(gate)
            outputs = []
            for row in range(batch):
                outputs.append(
                    _one_pass_sdpa_nkeys(
                        attn_fused,
                        queries[row : row + 1],
                        keys_all[row : row + 1],
                        values_all[row : row + 1],
                        gate_sigmoid[row].reshape(1, -1),
                        scale_array,
                        n_keys,
                    )
                )
            output = (
                outputs[0] if batch == 1 else mx.concatenate(outputs, axis=0)
            )
            output = output.reshape(batch, seq, -1)
        else:
            amask = mx.where(
                idx.reshape(1, 1, 1, capacity) <= past,
                mx.array(0.0, dtype=queries.dtype),
                mx.array(-mx.inf, dtype=queries.dtype),
            )
            sdpa = mx.fast.scaled_dot_product_attention(
                queries,
                keys_all,
                values_all,
                scale=attn.scale,
                mask=amask,
            )
            output = (
                sdpa.transpose(0, 2, 1, 3).reshape(batch, seq, -1)
                * mx.sigmoid(gate)
            )
        out = attn.o_proj(output)
        projected = index_qk.reshape(
            batch,
            seq,
            indexer.n_heads + indexer.kv_heads,
            indexer.head_dim,
        )
        raw_index_keys = projected[:, :, indexer.n_heads :].squeeze(2)
        return out, keys_all, values_all, raw_index_keys

    return attn_fn


def _make_layer_fn(
    layer: Any,
    language: Any,
    *,
    backend: str,
    has_ple: bool,
    has_write: bool,
    deferred: bool,
    sdpa_variant: int = 0,
):
    attn_hc = layer["attn_hyper_connection"]
    mlp_hc = layer["mlp_hyper_connection"]
    mlp = layer["mlp"]
    hc_write = language._hc_write
    prefill_moe = language._prefill_moe

    if backend == "linear":
        attn_fn = _make_linear_attention_fn(layer)
        ple_fn = _make_ple_fn(layer["ple"], language) if has_ple else None

        def body(
            hidden,
            input_ids,
            conv_state,
            ssm_state,
            ple_conv,
            ple_hist,
            branch_in,
            gate_in,
        ):
            write_in = (branch_in, gate_in) if branch_in is not None else None
            if has_ple:
                if write_in is not None:
                    hidden = hc_write(hidden, *write_in)
                    write_in = None
                ple_out, new_ple_conv, new_ple_hist = ple_fn(
                    hidden, input_ids, ple_conv, ple_hist
                )
                hidden = hidden + ple_out
            mixed, hyper_input, inject = attn_hc(hidden, write=write_in)
            branch, new_conv, new_ssm = attn_fn(mixed, conv_state, ssm_state)
            mixed2, hyper2, inject2 = mlp_hc(
                hyper_input, write=(branch, inject)
            )
            branch2 = prefill_moe(mlp, mixed2)
            if has_ple:
                if deferred:
                    return (
                        hyper2,
                        branch2,
                        inject2,
                        new_conv,
                        new_ssm,
                        new_ple_conv,
                        new_ple_hist,
                    )
                return (
                    hc_write(hyper2, branch2, inject2),
                    new_conv,
                    new_ssm,
                    new_ple_conv,
                    new_ple_hist,
                )
            if deferred:
                return hyper2, branch2, inject2, new_conv, new_ssm
            return hc_write(hyper2, branch2, inject2), new_conv, new_ssm

        if has_ple and has_write:
            def fn(
                hidden,
                input_ids,
                conv_state,
                ssm_state,
                ple_conv,
                ple_hist,
                branch_in,
                gate_in,
            ):
                return body(
                    hidden,
                    input_ids,
                    conv_state,
                    ssm_state,
                    ple_conv,
                    ple_hist,
                    branch_in,
                    gate_in,
                )
        elif has_ple:
            def fn(hidden, input_ids, conv_state, ssm_state, ple_conv, ple_hist):
                return body(
                    hidden,
                    input_ids,
                    conv_state,
                    ssm_state,
                    ple_conv,
                    ple_hist,
                    None,
                    None,
                )
        elif has_write:
            def fn(hidden, input_ids, conv_state, ssm_state, branch_in, gate_in):
                return body(
                    hidden,
                    input_ids,
                    conv_state,
                    ssm_state,
                    None,
                    None,
                    branch_in,
                    gate_in,
                )
        else:
            def fn(hidden, input_ids, conv_state, ssm_state):
                return body(
                    hidden, input_ids, conv_state, ssm_state, None, None, None, None
                )
        return fn

    if has_ple:
        raise ValueError("PLE layers only compile on the linear backend")
    attn_fn = _make_full_attention_fn(layer, language, sdpa_variant)

    def body(hidden, cached_k, cached_v, past, positions, branch_in, gate_in):
        write_in = (branch_in, gate_in) if branch_in is not None else None
        mixed, hyper_input, inject = attn_hc(hidden, write=write_in)
        branch, keys_all, values_all, raw_index_keys = attn_fn(
            mixed, cached_k, cached_v, past, positions
        )
        mixed2, hyper2, inject2 = mlp_hc(
            hyper_input, write=(branch, inject)
        )
        branch2 = prefill_moe(mlp, mixed2)
        if deferred:
            return hyper2, branch2, inject2, keys_all, values_all, raw_index_keys
        return (
            hc_write(hyper2, branch2, inject2),
            keys_all,
            values_all,
            raw_index_keys,
        )

    if has_write:
        def fn(hidden, cached_k, cached_v, past, positions, branch_in, gate_in):
            return body(
                hidden,
                cached_k,
                cached_v,
                past,
                positions,
                branch_in,
                gate_in,
            )
    else:
        def fn(hidden, cached_k, cached_v, past, positions):
            return body(hidden, cached_k, cached_v, past, positions, None, None)
    return fn


class _LayerCompileState:
    __slots__ = (
        "layer_idx",
        "backend",
        "language",
        "graphs",
        "failed",
        "last_cap",
    )

    def __init__(self, layer_idx: int, backend: str, language: Any):
        self.layer_idx = layer_idx
        self.backend = backend
        self.language = language
        self.graphs: dict[CompileKey, Any] = {}
        self.failed = False
        self.last_cap: int | None = None

    def invalidate(self) -> None:
        self.graphs.clear()
        self.failed = False
        self.last_cap = None

    def run(
        self,
        layer: Any,
        hidden_states: mx.array,
        input_ids: mx.array,
        mask: Any,
        cache: Any,
        position_ids: Any,
        write: Any,
        defer_write: bool,
    ):
        if self.failed or mask is not None:
            return _FALLBACK
        if not isinstance(hidden_states, mx.array) or hidden_states.ndim != 3:
            return _FALLBACK
        if hidden_states.shape[1] != 1:
            return _FALLBACK
        rows = int(hidden_states.shape[0])
        if rows not in _SUPPORTED_ROWS:
            return _FALLBACK
        if not isinstance(input_ids, mx.array) or tuple(input_ids.shape) != (rows, 1):
            return _FALLBACK
        if self.language.packed_rows.current() is not None:
            return _FALLBACK
        deferred = bool(defer_write)
        if write is not None:
            if (
                not isinstance(write, (tuple, list))
                or len(write) != 2
                or not all(isinstance(v, mx.array) for v in write)
            ):
                return _FALLBACK
        has_write = write is not None
        if self.backend == "linear":
            return self._run_linear(
                layer,
                hidden_states,
                input_ids,
                cache,
                write,
                has_write,
                deferred,
            )
        return self._run_full(
            layer,
            hidden_states,
            cache,
            position_ids,
            write,
            has_write,
            deferred,
        )

    def _run_linear(
        self,
        layer: Any,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: Any,
        write: Any,
        has_write: bool,
        deferred: bool,
    ):
        arrays_cls = self.language.ArraysCache
        if type(cache) is not arrays_cls:
            return _FALLBACK
        if getattr(cache, "_speculation", None) is not None:
            return _FALLBACK
        if cache.left_padding is not None or cache.lengths is not None:
            return _FALLBACK
        is_ple = "ple" in layer
        if len(cache.cache) != (4 if is_ple else 2):
            return _FALLBACK
        if hidden_states.dtype not in (mx.bfloat16, mx.float16):
            return _FALLBACK
        attn = layer["linear_attn"]
        if attn.conv1d.weight.dtype != hidden_states.dtype:
            return _FALLBACK
        if is_ple:
            embedding = layer["ple"].ple_embedding.ngram_embedding
            if hasattr(embedding, "gather_host"):
                return _FALLBACK
            if not getattr(self.language, "_DEPTHWISE_CONV_STATE", {}).get(
                "validated", False
            ):
                return _FALLBACK
        rows = int(hidden_states.shape[0])
        conv_shape = (rows, attn.conv_kernel_size - 1, attn.conv_dim)
        ssm_shape = (
            rows,
            attn.num_v_heads,
            attn.head_v_dim,
            attn.head_k_dim,
        )
        conv_cached = cache[0]
        if conv_cached is not None and tuple(conv_cached.shape[1:]) != conv_shape[1:]:
            return _FALLBACK
        ssm_cached = cache[1]
        if ssm_cached is not None and tuple(ssm_cached.shape[1:]) != ssm_shape[1:]:
            return _FALLBACK
        if is_ple:
            ple = layer["ple"]
            ple_embedding = ple.ple_embedding
            ple_conv_shape = (rows, ple.short_conv_state_len, ple.hidden_size * ple.hc_count)
            ple_hist_shape = (rows, ple_embedding.context_len)
            ple_cached = cache[2]
            if ple_cached is not None and tuple(ple_cached.shape[1:]) != ple_conv_shape[1:]:
                return _FALLBACK
            hist_cached = cache[3]
            if hist_cached is not None and tuple(hist_cached.shape[1:]) != ple_hist_shape[1:]:
                return _FALLBACK
            eos_token_id = ple_embedding.eos_token_id
        else:
            ple_conv_shape = ple_hist_shape = None
            eos_token_id = 0
        arrays = _linear_cache_arrays(
            cache,
            rows=rows,
            is_ple=is_ple,
            conv_shape=conv_shape,
            ssm_shape=ssm_shape,
            ple_conv_shape=ple_conv_shape,
            ple_hist_shape=ple_hist_shape,
            eos_token_id=eos_token_id,
            dtype=hidden_states.dtype,
        )
        key = _compile_key(
            self.layer_idx,
            "linear",
            rows,
            0,
            deferred=deferred,
            has_write=has_write,
            dtype=f"{hidden_states.dtype}:{input_ids.dtype}",
        )
        compiled = self.graphs.get(key)
        is_new = compiled is None
        if is_new:
            raw_fn = _make_layer_fn(
                layer,
                self.language,
                backend="linear",
                has_ple=is_ple,
                has_write=has_write,
                deferred=deferred,
            )
            compiled = mx.compile(raw_fn, shapeless=False)
            self.graphs[key] = compiled
        args = [hidden_states, input_ids, arrays[0], arrays[1]]
        if is_ple:
            args.extend([arrays[2], arrays[3]])
        if has_write:
            args.extend([write[0], write[1]])
        started = time.perf_counter()
        if is_new:
            with _hc_validation_paused(self.language):
                outputs = compiled(*args)
                mx.eval(*outputs)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "Qwen4 decoder layer %d compiled: backend=linear rows=%d cap=%d in %.1f ms",
                self.layer_idx,
                rows,
                0,
                elapsed_ms,
            )
        else:
            outputs = compiled(*args)
        if deferred:
            residual, branch, gate = outputs[:3]
            state_out = outputs[3:]
        else:
            out = outputs[0]
            state_out = outputs[1:]
        _write_linear_cache(cache, state_out, is_ple)
        advance = getattr(cache, "advance", None)
        if callable(advance):
            advance(1)
        if deferred:
            return residual, branch, gate
        return out

    def _run_full(
        self,
        layer: Any,
        hidden_states: mx.array,
        cache: Any,
        position_ids: Any,
        write: Any,
        has_write: bool,
        deferred: bool,
    ):
        if type(cache) is not self.language.QSAKVCache:
            return _FALLBACK
        if (
            cache.keys is None
            or cache.values is None
            or not isinstance(cache.offset, int)
        ):
            return _FALLBACK
        rows = int(hidden_states.shape[0])
        if cache.keys.shape[0] != rows:
            return _FALLBACK
        indexer = layer["self_attn"].indexer
        if cache._index_offset != cache.offset:
            return _FALLBACK
        if (
            cache._index_offset + 1
        ) // indexer.compress_ratio > indexer.block_topk:
            return _FALLBACK
        past = cache.offset
        needed = past + 1
        capacity = _next_kv_capacity(past)
        sdpa_variant = 0
        if capacity == 1024 and needed < 1024:
            attn_fused = getattr(self.language, "attn_fused", None)
            if attn_fused is None or getattr(attn_fused, "_DISABLED", False):
                return _FALLBACK
            attn = layer["self_attn"]
            gqa = attn.num_attention_heads // attn.num_key_value_heads
            if (
                attn.num_attention_heads % attn.num_key_value_heads
                or attn.head_dim != 256
                or gqa < 6
                or gqa % attn_fused._ONE_PASS_HPT
            ):
                return _FALLBACK
            sdpa_variant = 1
        if position_ids is None:
            position_rank = 0
            rotary_positions = mx.tile(
                mx.expand_dims(
                    mx.arange(past, past + 1, dtype=mx.int32), axis=0
                ),
                (3, 1, 1),
            )
            index_positions = indexer._default_position_ids(rows, past, 1)
            pos_dtype = "none"
        else:
            if not isinstance(position_ids, mx.array):
                return _FALLBACK
            if tuple(position_ids.shape) == (rows, 1):
                position_rank = 2
            elif tuple(position_ids.shape) == (3, rows, 1):
                position_rank = 3
            else:
                return _FALLBACK
            rotary_positions = position_ids
            index_positions = position_ids
            pos_dtype = str(position_ids.dtype)
        key = _compile_key(
            self.layer_idx,
            "full",
            rows,
            capacity,
            position_rank=position_rank,
            deferred=deferred,
            has_write=has_write,
            dtype=(
                f"{hidden_states.dtype}:{cache.keys.dtype}:"
                f"{cache.values.dtype}:{pos_dtype}"
            ),
            sdpa_variant=sdpa_variant,
        )
        compiled = self.graphs.get(key)
        is_new = compiled is None
        if is_new:
            raw_fn = _make_layer_fn(
                layer,
                self.language,
                backend="full",
                has_ple=False,
                has_write=has_write,
                deferred=deferred,
                sdpa_variant=sdpa_variant,
            )
            compiled = mx.compile(raw_fn, shapeless=False)
            self.graphs[key] = compiled

        keys_in, values_in, past = _unwrap_full_cache(
            cache, rows=rows, capacity=capacity
        )
        if self.last_cap is not None and self.last_cap != capacity:
            self.graphs = {
                k: v
                for k, v in self.graphs.items()
                if k.kv_capacity_bucket == capacity
            }
        self.last_cap = capacity
        args = [
            hidden_states,
            keys_in,
            values_in,
            mx.array(past, dtype=mx.int32),
            rotary_positions,
        ]
        if has_write:
            args.extend([write[0], write[1]])
        started = time.perf_counter()
        if is_new:
            with _hc_validation_paused(self.language):
                outputs = compiled(*args)
                mx.eval(*outputs)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "Qwen4 decoder layer %d compiled: backend=full rows=%d cap=%d in %.1f ms",
                self.layer_idx,
                rows,
                capacity,
                elapsed_ms,
            )
        else:
            outputs = compiled(*args)
        if deferred:
            residual, branch, gate = outputs[:3]
            state_out = outputs[3:]
        else:
            out = outputs[0]
            state_out = outputs[1:]
        keys_out, values_out, raw_index_keys = state_out
        _write_full_cache(
            cache,
            past=past,
            keys=keys_out,
            values=values_out,
            raw_index_keys=raw_index_keys,
            index_positions=index_positions,
        )
        if deferred:
            return residual, branch, gate
        return out


def _install_hook(language: Any) -> None:
    cls = language.Qwen4ExpDecoderLayer
    if getattr(cls, _HOOK_ATTR, False):
        return
    original = cls.__call__

    def wrapped(
        self,
        hidden_states,
        input_ids,
        mask=None,
        cache=None,
        position_ids=None,
        gdn_sink=None,
        target_verify=False,
        write=None,
        defer_write=False,
        attention_sink=None,
    ):
        state = getattr(self, _STATE_ATTR, None)
        if (
            state is not None
            and not state.failed
            and not target_verify
            and gdn_sink is None
            and attention_sink is None
        ):
            try:
                out = state.run(
                    self,
                    hidden_states,
                    input_ids,
                    mask,
                    cache,
                    position_ids,
                    write,
                    defer_write,
                )
            except Exception as exc:
                state.failed = True
                state.graphs.clear()
                out = _FALLBACK
                logger.info(
                    "Qwen4 decoder layer %d fell back to uncompiled path: %s",
                    state.layer_idx,
                    exc,
                )
            if out is not _FALLBACK:
                return out
        return original(
            self,
            hidden_states,
            input_ids,
            mask=mask,
            cache=cache,
            position_ids=position_ids,
            gdn_sink=gdn_sink,
            target_verify=target_verify,
            write=write,
            defer_write=defer_write,
            attention_sink=attention_sink,
        )

    cls.__call__ = wrapped
    cls._omlx_layer_compile_original_call = original
    setattr(cls, _HOOK_ATTR, True)


def _backbone(language: Any, model: Any):
    lm = getattr(model, "language_model", None)
    if lm is None:
        lm = model
    layers = getattr(getattr(lm, "model", None), "layers", None)
    return lm, layers


def _dummy_token_id(lm: Any) -> int:
    args = getattr(lm, "args", None) or getattr(lm, "config", None)
    for name in ("bos_token_id", "eos_token_id"):
        value = getattr(args, name, None)
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        if isinstance(value, int):
            return value
    return 0


def _window_rows() -> int:
    try:
        from .mlx_lm_mtp import get_mtp_depth

        depth = int(get_mtp_depth())
    except Exception:
        depth = 1
    return max(2, depth + 1)


def _warm_up(lm: Any, layers: Any, window_rows: int) -> tuple[bool, dict[int, bool]]:
    routed = importlib.import_module("omlx.patches.qwen35_moe_routed_decode")
    if getattr(routed, "_DISABLED", False) or getattr(
        routed, "_WINDOW_DISABLED", False
    ):
        return False, {}
    # Force both one-time probes to run outside any compiled graph during this
    # warm-up, on the loaded blocks and their activation dtype.
    routed._PROVEN = False
    routed._WINDOW_PROVEN = False
    token = _dummy_token_id(lm)
    saved_positions = getattr(lm, "_position_ids", _SENTINEL)
    saved_rope = getattr(lm, "_rope_deltas", _SENTINEL)
    try:
        for rows in sorted({1, int(window_rows)}):
            caches = lm.make_cache()
            try:
                ids = mx.full((rows, 1), token, dtype=mx.int32)
                out = lm(ids, cache=caches, logits_to_keep=1)
                logits = getattr(out, "logits", None)
                if logits is None:
                    raise RuntimeError("warm-up forward returned no logits")
                mx.eval(logits)
            finally:
                del caches
        mx.clear_cache()
    finally:
        if saved_positions is _SENTINEL:
            if hasattr(lm, "_position_ids"):
                delattr(lm, "_position_ids")
        else:
            lm._position_ids = saved_positions
        if saved_rope is _SENTINEL:
            if hasattr(lm, "_rope_deltas"):
                delattr(lm, "_rope_deltas")
        else:
            lm._rope_deltas = saved_rope
    flags_ok = bool(
        getattr(routed, "_PROVEN", False)
        and getattr(routed, "_WINDOW_PROVEN", False)
        and not getattr(routed, "_DISABLED", False)
        and not getattr(routed, "_WINDOW_DISABLED", False)
    )
    if not flags_ok:
        return False, {}
    warmed: dict[int, bool] = {}
    for index, layer in enumerate(layers):
        block = layer["mlp"] if "mlp" in layer else None
        entry = (
            block.__dict__.get("_omlx_routed_decode_plan")
            if block is not None
            else None
        )
        plan = entry[3] if entry is not None else None
        warmed[index] = plan is not None and getattr(plan, "fold", False) is True
    return True, warmed


def _wrap_close(model: Any) -> None:
    if getattr(model, "_omlx_layer_compile_close_wrapped", False):
        return
    original_close = getattr(model, "close", None)
    if not callable(original_close):
        return

    def close():
        try:
            invalidate_qwen4_layer_compile(model)
            if callable(original_close):
                return original_close()
        finally:
            try:
                object.__delattr__(model, "close")
            except AttributeError:
                pass
            try:
                object.__delattr__(model, "_omlx_layer_compile_close_wrapped")
            except AttributeError:
                pass

    object.__setattr__(model, "close", close)
    object.__setattr__(model, "_omlx_layer_compile_close_wrapped", True)


def _wrap_load_weights(model: Any, lm: Any) -> None:
    import weakref

    targets = [t for t in (model, lm) if t is not None]
    for target in targets:
        if getattr(target, "_omlx_layer_compile_load_wrapped", False):
            continue
        method = getattr(target, "load_weights", None)
        if not callable(method):
            continue
        func = getattr(method, "__func__", method)
        target_ref = weakref.ref(target)
        model_ref = weakref.ref(model)

        def load_weights(*args, __func=func, __target=target_ref, __model=model_ref, **kwargs):
            obj = __target()
            if obj is None:
                raise RuntimeError("model was released")
            try:
                return __func(obj, *args, **kwargs)
            finally:
                compiled_model = __model()
                if compiled_model is not None:
                    invalidate_qwen4_layer_compile(compiled_model)

        object.__setattr__(target, "load_weights", load_weights)
        object.__setattr__(target, "_omlx_layer_compile_load_wrapped", True)


def invalidate_qwen4_layer_compile(model: Any) -> None:
    """Drop every compiled layer graph for ``model`` (reload/LoRA/weight change)."""
    if model is None:
        return
    language = None
    try:
        language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    except Exception:
        pass
    layers = None
    if language is not None:
        _, layers = _backbone(language, model)
    if layers is None:
        lm = getattr(model, "language_model", model)
        layers = getattr(getattr(lm, "model", None), "layers", None)
    if not layers:
        return
    for layer in layers:
        state = getattr(layer, _STATE_ATTR, None)
        if state is not None:
            state.invalidate()


def apply_qwen4_layer_compile_patch(model: Any) -> int:
    """Compile the Qwen4 backbone decoder layer bodies, or return 0."""
    language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    lm, layers = _backbone(language, model)
    if not layers:
        return 0
    invalidate_qwen4_layer_compile(model)
    for layer in layers:
        if hasattr(layer, _STATE_ATTR):
            try:
                delattr(layer, _STATE_ATTR)
            except AttributeError:
                pass
    window_rows = _window_rows()
    started = time.perf_counter()
    try:
        flags_ok, warmed = _warm_up(lm, layers, window_rows)
    except Exception as exc:
        logger.info("Qwen4 decoder layer compile skipped: warm-up failed: %s", exc)
        return 0
    warmup_ms = (time.perf_counter() - started) * 1000.0
    if not flags_ok:
        logger.info(
            "Qwen4 decoder layer compile skipped: fused MoE warm-up did not "
            "prove both probes (window_rows=%d)",
            window_rows,
        )
        return 0
    _install_hook(language)
    _wrap_close(model)
    _wrap_load_weights(model, lm)
    compiled = 0
    for index, layer in enumerate(layers):
        if type(layer) is not language.Qwen4ExpDecoderLayer:
            continue
        if not warmed.get(index, False):
            logger.info(
                "Qwen4 decoder layer %d left uncompiled: MoE block was not "
                "proven by the warm-up",
                index,
            )
            continue
        if not layer.is_linear and "ple" in layer:
            logger.info(
                "Qwen4 decoder layer %d left uncompiled: PLE on full attention",
                index,
            )
            continue
        created = time.perf_counter()
        backend = "linear" if layer.is_linear else "full"
        state = _LayerCompileState(index, backend, language)
        setattr(layer, _STATE_ATTR, state)
        logger.info(
            "Qwen4 decoder layer %d compile ready in %.3f ms (backend=%s)",
            index,
            (time.perf_counter() - created) * 1000.0,
            backend,
        )
        compiled += 1
    logger.info(
        "Qwen4 decoder layer compile: %d/%d backbone layers (warm-up rows=1,%d in %.1f ms)",
        compiled,
        len(layers),
        window_rows,
        warmup_ms,
    )
    return compiled


__all__ = [
    "CompileKey",
    "apply_qwen4_layer_compile_patch",
    "invalidate_qwen4_layer_compile",
]
