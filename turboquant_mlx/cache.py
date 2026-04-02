"""TurboQuantKVCache: PolarQuant KV cache compression with fused Metal kernels.

Implements TurboQuant (arXiv 2504.19874, ICLR 2026) for MLX KV cache compression.
4.6x compression via randomized Hadamard rotation + Lloyd-Max quantization.
Bit-packed uint32 storage with fused Metal quantize/dequantize kernels.
"""

import mlx.core as mx
import math
from turboquant_mlx.rotation import random_diagonal_sign
from turboquant_mlx.packing import pack_indices, unpack_indices, packed_dim, VALS_PER_WORD
from turboquant_mlx.metal import fused_quantize, dequant_fp16
from turboquant_mlx.kernels import packed_dequantize


def _compute_gaussian_codebook(bits):
    codebooks = {
        1: [-0.7979, 0.7979],
        2: [-1.5104, -0.4528, 0.4528, 1.5104],
        3: [-2.1520, -1.3440, -0.7560, -0.2451,
             0.2451, 0.7560, 1.3440, 2.1520],
        4: [-2.7326, -2.0690, -1.6180, -1.2562,
            -0.9423, -0.6568, -0.3881, -0.1284,
             0.1284, 0.3881, 0.6568, 0.9423,
             1.2562, 1.6180, 2.0690, 2.7326],
    }
    return mx.array(codebooks[bits], dtype=mx.float32)


def _compute_boundaries(centroids):
    return (centroids[:-1] + centroids[1:]) / 2.0


class _Quantizer:
    def __init__(self, dim, bits, seed):
        self.dim = dim
        self.bits = bits
        self.signs = random_diagonal_sign(dim, seed=seed)
        self.centroids = _compute_gaussian_codebook(bits)
        self.boundaries = _compute_boundaries(self.centroids)


class TurboQuantKVCache:
    """TurboQuant KV cache — drop-in replacement for KVCache.

    Compresses KV vectors using PolarQuant (Hadamard rotation + Lloyd-Max
    codebook quantization). Stores bit-packed indices in uint32 + float32 norms.

    Uses fused Metal kernels for quantize and dequantize operations.
    Maintains an incremental decode buffer for O(1) per-step dequantization.

    Args:
        bits: Quantization bit width (1-4).
        seed: RNG seed for Hadamard rotation signs.
        max_size: If set, enforces a maximum cache size via ring-buffer
            rotation. Oldest tokens (after ``keep``) are overwritten.
        keep: Number of initial tokens to preserve when rotating (e.g.
            system prompt tokens). Only used when ``max_size`` is set.
    """

    step = 256

    def __init__(self, bits: int = 3, seed: int = 42, max_size: int = 0, keep: int = 0):
        self.quant_bits = bits
        self.seed = seed
        self.max_size = max_size
        self.keep = keep
        self.offset = 0
        self._idx = 0

        self.k_packed = None
        self.k_norms = None
        self.v_packed = None
        self.v_norms = None

        self._k_deq_buf = None
        self._v_deq_buf = None
        self._deq_offset = 0
        self._deq_alloc = 0

        self._k_q = None
        self._v_q = None
        self._k_dim = None
        self._v_dim = None
        self._k_pdim = None
        self._v_pdim = None
        self._dtype = None

    def _ensure_quantizer(self, k_dim, v_dim):
        if self._k_q is None:
            self._k_q = _Quantizer(k_dim, self.quant_bits, self.seed)
            self._k_dim = k_dim
            self._k_pdim = packed_dim(k_dim, self.quant_bits)
        if self._v_q is None:
            self._v_q = _Quantizer(v_dim, self.quant_bits, self.seed + 1)
            self._v_dim = v_dim
            self._v_pdim = packed_dim(v_dim, self.quant_bits)

    def _ensure_storage(self, B, H, num_new):
        prev = self.offset
        needed = prev + num_new
        if self.k_packed is None or needed > self.k_packed.shape[2]:
            n = ((needed + self.step - 1) // self.step) * self.step
            if self.k_packed is not None:
                # Allocate new buffer and copy old data into it
                new_kp = mx.zeros((B, H, n, self._k_pdim), dtype=mx.uint32)
                new_kn = mx.zeros((B, H, n), dtype=mx.float32)
                new_vp = mx.zeros((B, H, n, self._v_pdim), dtype=mx.uint32)
                new_vn = mx.zeros((B, H, n), dtype=mx.float32)
                new_kp[..., :prev, :] = self.k_packed[..., :prev, :]
                new_kn[..., :prev] = self.k_norms[..., :prev]
                new_vp[..., :prev, :] = self.v_packed[..., :prev, :]
                new_vn[..., :prev] = self.v_norms[..., :prev]
                self.k_packed, self.k_norms = new_kp, new_kn
                self.v_packed, self.v_norms = new_vp, new_vn
            else:
                self.k_packed = mx.zeros((B, H, n, self._k_pdim), dtype=mx.uint32)
                self.k_norms = mx.zeros((B, H, n), dtype=mx.float32)
                self.v_packed = mx.zeros((B, H, n, self._v_pdim), dtype=mx.uint32)
                self.v_norms = mx.zeros((B, H, n), dtype=mx.float32)

    def _full_dequant(self, packed, norms, q, dim, B, H, total, dtype):
        flat_p = packed[..., :total, :].reshape(-1, packed.shape[-1])
        flat_n = norms[..., :total].reshape(-1)
        out = packed_dequantize(flat_p, flat_n, q.centroids, q.signs, dim, self.quant_bits)
        return out.reshape(B, H, total, dim).astype(dtype)

    def _quantize_kv(self, keys, values):
        """Quantize K/V tensors, return packed arrays and norms."""
        B, H, S, k_dim = keys.shape
        v_dim = values.shape[3]
        k_pk, k_nrm = fused_quantize(
            keys.reshape(-1, k_dim), self._k_q.signs,
            self._k_q.boundaries, k_dim, self.quant_bits,
        )
        v_pk, v_nrm = fused_quantize(
            values.reshape(-1, v_dim), self._v_q.signs,
            self._v_q.boundaries, v_dim, self.quant_bits,
        )
        return (
            k_pk.reshape(B, H, S, self._k_pdim),
            k_nrm.reshape(B, H, S),
            v_pk.reshape(B, H, S, self._v_pdim),
            v_nrm.reshape(B, H, S),
        )

    def _trim_packed(self, packed, norms, trim_size, append_p=None, append_n=None):
        """Trim oldest entries (after keep) from packed storage, optionally append."""
        to_cat_p, to_cat_n = [], []
        if trim_size > 0:
            to_cat_p = [packed[..., :self.keep, :], packed[..., trim_size + self.keep:, :]]
            to_cat_n = [norms[..., :self.keep], norms[..., trim_size + self.keep:]]
        else:
            to_cat_p = [packed]
            to_cat_n = [norms]
        if append_p is not None:
            to_cat_p.append(append_p)
            to_cat_n.append(append_n)
        return mx.concatenate(to_cat_p, axis=2), mx.concatenate(to_cat_n, axis=2)

    def _temporal_order_packed(self, packed, norms):
        """Reorder ring buffer into temporal order."""
        if self._idx == packed.shape[2]:
            return packed, norms
        elif self._idx < self.offset:
            p = mx.concatenate([
                packed[..., :self.keep, :],
                packed[..., self._idx:, :],
                packed[..., self.keep:self._idx, :],
            ], axis=2)
            n = mx.concatenate([
                norms[..., :self.keep],
                norms[..., self._idx:],
                norms[..., self.keep:self._idx],
            ], axis=2)
            return p, n
        else:
            return packed[..., :self._idx, :], norms[..., :self._idx]

    def _invalidate_decode_buf(self):
        """Invalidate the incremental decode buffer (must full-dequant next time)."""
        self._k_deq_buf = None
        self._v_deq_buf = None
        self._deq_offset = 0
        self._deq_alloc = 0

    def _update_unbounded(self, keys, values):
        """Original path: no max_size, grow indefinitely."""
        B, H, S, k_dim = keys.shape
        v_dim = values.shape[3]
        self._ensure_storage(B, H, S)
        prev = self.offset

        k_pk, k_nrm, v_pk, v_nrm = self._quantize_kv(keys, values)

        self.k_packed[..., prev:prev+S, :] = k_pk
        self.k_norms[..., prev:prev+S] = k_nrm
        self.v_packed[..., prev:prev+S, :] = v_pk
        self.v_norms[..., prev:prev+S] = v_nrm
        self.offset += S
        self._idx = self.offset
        total = self.offset

        # Incremental decode
        if S <= 4 and self._v_deq_buf is not None and self._deq_offset == prev:
            if total > self._deq_alloc:
                na = ((total + self.step - 1) // self.step) * self.step
                self._k_deq_buf = mx.concatenate([self._k_deq_buf[..., :self._deq_offset, :],
                    mx.zeros((B, H, na - self._deq_alloc, k_dim), dtype=keys.dtype)], axis=2)
                self._v_deq_buf = mx.concatenate([self._v_deq_buf[..., :self._deq_offset, :],
                    mx.zeros((B, H, na - self._deq_alloc, v_dim), dtype=values.dtype)], axis=2)
                self._deq_alloc = na

            nk = dequant_fp16(k_pk.reshape(-1, self._k_pdim), k_nrm.reshape(-1), self._k_q.centroids, self._k_q.signs, k_dim, self.quant_bits).reshape(B, H, S, k_dim)
            nv = dequant_fp16(v_pk.reshape(-1, self._v_pdim), v_nrm.reshape(-1), self._v_q.centroids, self._v_q.signs, v_dim, self.quant_bits).reshape(B, H, S, v_dim)
            self._k_deq_buf[..., prev:total, :] = nk
            self._v_deq_buf[..., prev:total, :] = nv
            self._deq_offset = total
            return self._k_deq_buf[..., :total, :], self._v_deq_buf[..., :total, :]

        # Full dequant (prefill)
        all_k = self._full_dequant(self.k_packed, self.k_norms, self._k_q, k_dim, B, H, total, keys.dtype)
        all_v = self._full_dequant(self.v_packed, self.v_norms, self._v_q, v_dim, B, H, total, values.dtype)
        alloc = ((total + self.step - 1) // self.step) * self.step
        self._k_deq_buf = mx.zeros((B, H, alloc, k_dim), dtype=keys.dtype)
        self._v_deq_buf = mx.zeros((B, H, alloc, v_dim), dtype=values.dtype)
        self._k_deq_buf[..., :total, :] = all_k
        self._v_deq_buf[..., :total, :] = all_v
        self._deq_offset = total
        self._deq_alloc = alloc
        return all_k, all_v

    def _update_rotating_concat(self, keys, values):
        """Prefill path with rotation: trim oldest, append new, full dequant."""
        B, H, S, k_dim = keys.shape
        v_dim = values.shape[3]
        k_pk, k_nrm, v_pk, v_nrm = self._quantize_kv(keys, values)

        if self.k_packed is None:
            self.k_packed, self.k_norms = k_pk, k_nrm
            self.v_packed, self.v_norms = v_pk, v_nrm
        else:
            self.k_packed, self.k_norms = self._temporal_order_packed(self.k_packed, self.k_norms)
            self.v_packed, self.v_norms = self._temporal_order_packed(self.v_packed, self.v_norms)
            self._idx = self.k_packed.shape[2]

            trim_size = self._idx - self.max_size + 1
            self.k_packed, self.k_norms = self._trim_packed(
                self.k_packed, self.k_norms, trim_size, k_pk, k_nrm)
            self.v_packed, self.v_norms = self._trim_packed(
                self.v_packed, self.v_norms, trim_size, v_pk, v_nrm)

        self.offset += S
        self._idx = self.k_packed.shape[2]
        total = self._idx

        self._invalidate_decode_buf()

        all_k = self._full_dequant(self.k_packed, self.k_norms, self._k_q, k_dim, B, H, total, keys.dtype)
        all_v = self._full_dequant(self.v_packed, self.v_norms, self._v_q, v_dim, B, H, total, values.dtype)
        alloc = ((total + self.step - 1) // self.step) * self.step
        self._k_deq_buf = mx.zeros((B, H, alloc, k_dim), dtype=keys.dtype)
        self._v_deq_buf = mx.zeros((B, H, alloc, v_dim), dtype=values.dtype)
        self._k_deq_buf[..., :total, :] = all_k
        self._v_deq_buf[..., :total, :] = all_v
        self._deq_offset = total
        self._deq_alloc = alloc
        return all_k, all_v

    def _update_rotating_in_place(self, keys, values):
        """Decode path with rotation: ring-buffer write over packed storage."""
        B, H, S, k_dim = keys.shape
        v_dim = values.shape[3]
        k_pk, k_nrm, v_pk, v_nrm = self._quantize_kv(keys, values)

        prev = self.offset
        if self.k_packed is None or (
            prev >= self.k_packed.shape[2] and self.k_packed.shape[2] < self.max_size
        ):
            new_size = min(self.step, self.max_size - prev)
            if self.k_packed is not None:
                self.k_packed = mx.concatenate([
                    self.k_packed, mx.zeros((B, H, new_size, self._k_pdim), dtype=mx.uint32)], axis=2)
                self.k_norms = mx.concatenate([
                    self.k_norms, mx.zeros((B, H, new_size), dtype=mx.float32)], axis=2)
                self.v_packed = mx.concatenate([
                    self.v_packed, mx.zeros((B, H, new_size, self._v_pdim), dtype=mx.uint32)], axis=2)
                self.v_norms = mx.concatenate([
                    self.v_norms, mx.zeros((B, H, new_size), dtype=mx.float32)], axis=2)
            else:
                self.k_packed = mx.zeros((B, H, new_size, self._k_pdim), dtype=mx.uint32)
                self.k_norms = mx.zeros((B, H, new_size), dtype=mx.float32)
                self.v_packed = mx.zeros((B, H, new_size, self._v_pdim), dtype=mx.uint32)
                self.v_norms = mx.zeros((B, H, new_size), dtype=mx.float32)
            self._idx = prev

        # Trim if buffer overallocated
        trim_size = self.k_packed.shape[2] - self.max_size
        if trim_size > 0:
            self.k_packed, self.k_norms = self._trim_packed(
                self.k_packed, self.k_norms, trim_size)
            self.v_packed, self.v_norms = self._trim_packed(
                self.v_packed, self.v_norms, trim_size)
            self._idx = self.max_size

        # Rotate write pointer
        if self._idx == self.max_size:
            self._idx = self.keep
            self._invalidate_decode_buf()

        # Write new packed data at ring position
        self.k_packed[..., self._idx:self._idx+S, :] = k_pk
        self.k_norms[..., self._idx:self._idx+S] = k_nrm
        self.v_packed[..., self._idx:self._idx+S, :] = v_pk
        self.v_norms[..., self._idx:self._idx+S] = v_nrm
        self.offset += S
        self._idx += S

        # Determine effective length for dequant
        effective = min(self.offset, self.max_size)

        # If buffer not full yet, only dequant up to offset
        if self.offset < self.max_size:
            total = self.offset
        else:
            total = self.max_size

        # Incremental decode (only works if buffer hasn't wrapped since last dequant)
        if self._k_deq_buf is not None and self._deq_offset == total - S:
            if total > self._deq_alloc:
                na = ((total + self.step - 1) // self.step) * self.step
                self._k_deq_buf = mx.concatenate([self._k_deq_buf[..., :self._deq_offset, :],
                    mx.zeros((B, H, na - self._deq_alloc, k_dim), dtype=keys.dtype)], axis=2)
                self._v_deq_buf = mx.concatenate([self._v_deq_buf[..., :self._deq_offset, :],
                    mx.zeros((B, H, na - self._deq_alloc, v_dim), dtype=values.dtype)], axis=2)
                self._deq_alloc = na

            nk = dequant_fp16(k_pk.reshape(-1, self._k_pdim), k_nrm.reshape(-1),
                self._k_q.centroids, self._k_q.signs, k_dim, self.quant_bits).reshape(B, H, S, k_dim)
            nv = dequant_fp16(v_pk.reshape(-1, self._v_pdim), v_nrm.reshape(-1),
                self._v_q.centroids, self._v_q.signs, v_dim, self.quant_bits).reshape(B, H, S, v_dim)
            write_pos = total - S
            self._k_deq_buf[..., write_pos:total, :] = nk
            self._v_deq_buf[..., write_pos:total, :] = nv
            self._deq_offset = total
            return self._k_deq_buf[..., :total, :], self._v_deq_buf[..., :total, :]

        # Full dequant needed (after wrap or first time)
        # Reorder packed storage into temporal order for dequant
        k_p_ordered, k_n_ordered = self._temporal_order_packed(
            self.k_packed[..., :self.k_packed.shape[2], :],
            self.k_norms[..., :self.k_packed.shape[2]])
        v_p_ordered, v_n_ordered = self._temporal_order_packed(
            self.v_packed[..., :self.v_packed.shape[2], :],
            self.v_norms[..., :self.v_packed.shape[2]])

        all_k = self._full_dequant(k_p_ordered, k_n_ordered, self._k_q, k_dim, B, H, total, keys.dtype)
        all_v = self._full_dequant(v_p_ordered, v_n_ordered, self._v_q, v_dim, B, H, total, values.dtype)
        alloc = ((total + self.step - 1) // self.step) * self.step
        self._k_deq_buf = mx.zeros((B, H, alloc, k_dim), dtype=keys.dtype)
        self._v_deq_buf = mx.zeros((B, H, alloc, v_dim), dtype=values.dtype)
        self._k_deq_buf[..., :total, :] = all_k
        self._v_deq_buf[..., :total, :] = all_v
        self._deq_offset = total
        self._deq_alloc = alloc
        return all_k, all_v

    def update_and_fetch(self, keys, values):
        B, H, S, k_dim = keys.shape
        v_dim = values.shape[3]
        self._dtype = keys.dtype
        self._ensure_quantizer(k_dim, v_dim)

        if not self.max_size:
            return self._update_unbounded(keys, values)
        elif S == 1:
            return self._update_rotating_in_place(keys, values)
        else:
            return self._update_rotating_concat(keys, values)

    def empty(self):
        return self.k_packed is None

    @property
    def nbytes(self):
        if self.k_packed is None:
            return 0
        return (self.k_packed[..., :self.offset, :].nbytes + self.v_packed[..., :self.offset, :].nbytes +
                self.k_norms[..., :self.offset].nbytes + self.v_norms[..., :self.offset].nbytes)

    @property
    def state(self):
        if self.k_packed is None:
            return []
        return [self.k_packed[..., :self.offset, :], self.k_norms[..., :self.offset],
                self.v_packed[..., :self.offset, :], self.v_norms[..., :self.offset]]

    @state.setter
    def state(self, v):
        if not v:
            return
        self.k_packed, self.k_norms, self.v_packed, self.v_norms = v
        self.offset = self.k_packed.shape[2]

    _DTYPE_MAP = {
        "float16": mx.float16,
        "bfloat16": mx.bfloat16,
        "float32": mx.float32,
    }
    _DTYPE_NAME = {v: k for k, v in _DTYPE_MAP.items()}

    @property
    def meta_state(self):
        dtype_str = self._DTYPE_NAME.get(self._dtype, "float16")
        return f"{self.offset},{self.quant_bits},{self.seed},{self._k_dim or 0},{self._v_dim or 0},{dtype_str}"

    @meta_state.setter
    def meta_state(self, v):
        parts = v.split(",")
        self.offset, self.quant_bits, self.seed = int(parts[0]), int(parts[1]), int(parts[2])
        self._k_dim = int(parts[3]) or None
        self._v_dim = int(parts[4]) or None
        if len(parts) > 5:
            self._dtype = self._DTYPE_MAP.get(parts[5], mx.float16)
        else:
            self._dtype = mx.float16

    def is_trimmable(self):
        if self.max_size:
            return self.offset < self.max_size
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        self._idx -= n
        self._invalidate_decode_buf()
        return n

    def size(self):
        if self.max_size:
            return min(self.offset, self.max_size)
        return self.offset

    def make_mask(self, N, return_array=False, window_size=None):
        from mlx_lm.models.cache import create_attention_mask
        return create_attention_mask(N, offset=self.offset, return_array=return_array, window_size=window_size)

    @classmethod
    def from_state(cls, state, meta_state):
        obj = cls.__new__(cls)
        obj.k_packed = None
        obj.k_norms = None
        obj.v_packed = None
        obj.v_norms = None
        obj._k_deq_buf = None
        obj._v_deq_buf = None
        obj._deq_offset = 0
        obj._deq_alloc = 0
        obj._k_q = None
        obj._v_q = None
        obj._k_dim = None
        obj._v_dim = None
        obj._k_pdim = None
        obj._v_pdim = None
        obj._dtype = None
        obj.meta_state = meta_state
        obj.state = state
        return obj
