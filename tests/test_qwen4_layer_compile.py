# SPDX-License-Identifier: Apache-2.0
"""Qwen4 compiled decoder layers: compile key and cache unwrap/write-back."""

from __future__ import annotations

import importlib

import mlx.core as mx

from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches import qwen4_layer_compile as qlc

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")


def test_compile_key_and_capacity_bucket():
    assert qlc._SUPPORTED_ROWS == frozenset(range(1, 9))
    assert qlc._next_kv_capacity(0) == 1
    assert qlc._next_kv_capacity(58) == 64
    assert qlc._next_kv_capacity(1023) == 1024
    assert qlc._next_kv_capacity(1024) == 2048

    key = qlc._compile_key(7, "full", 3, qlc._next_kv_capacity(1023))
    assert (key.layer_idx, key.backend, key.rows, key.kv_capacity_bucket) == (
        7,
        "full",
        3,
        1024,
    )
    assert key != qlc._compile_key(8, "full", 3, 1024)
    assert key != qlc._compile_key(7, "linear", 3, 1024)
    assert key != qlc._compile_key(7, "full", 2, 1024)
    assert key != qlc._compile_key(7, "full", 3, 2048)
    assert key != qlc._compile_key(7, "full", 3, 1024, deferred=True)
    assert key != qlc._compile_key(7, "full", 3, 1024, has_write=True)
    assert key != qlc._compile_key(7, "full", 3, 1024, position_rank=3)
    assert key != qlc._compile_key(7, "full", 3, 1024, dtype="float16")
    assert key != qlc._compile_key(7, "full", 3, 1024, sdpa_variant=1)


def test_linear_cache_unwrap_and_write_back():
    cache = language.ArraysCache(size=4)
    cache[0] = mx.full((1, 3, 5), 2.0, dtype=mx.bfloat16)
    cache[1] = mx.full((1, 4, 2, 3), 3.0, dtype=mx.float32)
    cache[2] = mx.full((1, 9, 7), 4.0, dtype=mx.bfloat16)
    cache[3] = mx.full((1, 2), 7, dtype=mx.int64)

    arrays = qlc._linear_cache_arrays(
        cache,
        rows=2,
        is_ple=True,
        conv_shape=(2, 3, 5),
        ssm_shape=(2, 4, 2, 3),
        ple_conv_shape=(2, 9, 7),
        ple_hist_shape=(2, 2),
        eos_token_id=11,
        dtype=mx.bfloat16,
    )
    assert len(arrays) == 4
    assert arrays[0].shape == (2, 3, 5) and arrays[0].dtype == mx.bfloat16
    assert mx.max(mx.abs(arrays[0])).item() == 0.0
    assert arrays[1].shape == (2, 4, 2, 3) and arrays[1].dtype == mx.float32
    assert mx.max(mx.abs(arrays[1])).item() == 0.0
    assert arrays[2].shape == (2, 9, 7) and arrays[2].dtype == mx.bfloat16
    assert arrays[3].tolist() == [[11, 11], [11, 11]]

    qlc._write_linear_cache(cache, arrays, True)
    assert all(cache[i] is arrays[i] for i in range(4))
    same = qlc._linear_cache_arrays(
        cache,
        rows=2,
        is_ple=True,
        conv_shape=(2, 3, 5),
        ssm_shape=(2, 4, 2, 3),
        ple_conv_shape=(2, 9, 7),
        ple_hist_shape=(2, 2),
        eos_token_id=11,
        dtype=mx.bfloat16,
    )
    assert all(a is b for a, b in zip(arrays, same))

    new = (
        mx.ones((2, 3, 5), dtype=mx.bfloat16),
        mx.ones((2, 4, 2, 3), dtype=mx.float32),
        mx.ones((2, 9, 7), dtype=mx.bfloat16),
        mx.ones((2, 2), dtype=mx.int64),
    )
    qlc._write_linear_cache(cache, new, True)
    assert all(cache[i] is new[i] for i in range(4))

    plain = language.ArraysCache(size=2)
    arrays2 = qlc._linear_cache_arrays(
        plain,
        rows=1,
        is_ple=False,
        conv_shape=(1, 3, 5),
        ssm_shape=(1, 4, 2, 3),
        dtype=mx.float16,
    )
    assert len(arrays2) == 2
    assert arrays2[0].shape == (1, 3, 5) and arrays2[0].dtype == mx.float16
    assert arrays2[1].dtype == mx.float32


def test_full_cache_repad_and_write_back():
    cache = language.QSAKVCache()
    batch, heads, dim = 2, 2, 4
    old_cap, past = 8, 3
    keys = (
        mx.arange(batch * heads * old_cap * dim, dtype=mx.float32)
        .astype(mx.bfloat16)
        .reshape(batch, heads, old_cap, dim)
    )
    values = keys + 1
    cache.keys = keys
    cache.values = values
    cache.offset = past

    padded_k, padded_v, got_past = qlc._unwrap_full_cache(
        cache, rows=batch, capacity=4
    )
    assert got_past == past
    assert padded_k.shape == (batch, heads, 4, dim)
    assert padded_v.shape == (batch, heads, 4, dim)
    assert padded_k.dtype == keys.dtype and padded_v.dtype == values.dtype
    assert mx.array_equal(padded_k[..., :past, :], keys[..., :past, :]).item()
    assert mx.array_equal(padded_v[..., :past, :], values[..., :past, :]).item()
    assert mx.max(mx.abs(padded_k[..., past:, :])).item() == 0.0
    assert cache.keys is padded_k and cache.values is padded_v
    assert cache.offset == past

    same_k, same_v, _ = qlc._unwrap_full_cache(cache, rows=batch, capacity=4)
    assert same_k is padded_k and same_v is padded_v

    new_k = mx.full((batch, heads, 4, dim), 2.0, dtype=keys.dtype)
    new_v = mx.full((batch, heads, 4, dim), 3.0, dtype=keys.dtype)
    raw = (
        mx.arange(batch * dim, dtype=mx.float32)
        .astype(keys.dtype)
        .reshape(batch, 1, dim)
    )
    positions = mx.array([[3], [3]], dtype=mx.int32)
    qlc._write_full_cache(
        cache,
        past=past,
        keys=new_k,
        values=new_v,
        raw_index_keys=raw,
        index_positions=positions,
    )
    assert cache.keys is new_k and cache.values is new_v
    assert cache.offset == past + 1
    assert cache._index_offset == 1
    assert mx.array_equal(cache.index_keys[:, 0:1, :], raw).item()
