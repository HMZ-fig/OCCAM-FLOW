"""OCCAM-FLOW v5 — True Physical uint8 Bit-Packed int4 Tensor Arena & Binary Persistence.

Implements Engineering Track E1 for OCCAM-FLOW v5:
  1. True physical 2x signed int4 -> 1x uint8 bit-packing (`pack_int4_tensor` /
     `unpack_int4_tensor`) matching C45 symmetric signed int4 (`q in {-7..+7}`,
     nibble-shifted by `+7 -> {0..14}`, low nibble `packed & 0x0F`, high nibble
     `(packed >> 4) & 0x0F`) with per-tensor or per-group float16/float32 scales
     and clean odd-length padding (pad nibble `7` = signed `0`).
  2. `PackedOrganArena`: contiguous `[N, ...]` uint8 + scale arena for homogeneous
     frozen `DissipativeInt4Organ` modules with zero-Python-loop vectorized unpack
     and fused batched forward (`forward_sum` / `forward_all`), CPU & CUDA safe.
  3. Zero-JSON compact binary persistence (`save_binary` / `load_binary`) using
     Python `struct` (`OCV5ARNA` magic, explicit little-endian layout, fail-closed
     validation, bit-exact round-trip reload).

Author: XiaontOVO · AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed with GPT-6.3 (via Codex).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys
from typing import Sequence

import torch
import torch.nn.functional as F

from .world_model_v5 import DissipativeInt4Organ

BINARY_MAGIC = b"OCV5ARNA"
BINARY_VERSION = 1
_HEADER_STRUCT = struct.Struct("<8s6I")
_ID_LEN_STRUCT = struct.Struct("<H")

INT4_MIN = -7
INT4_MAX = 7
INT4_OFFSET = 7

_SCALE_DTYPE_TO_BITS: dict[torch.dtype, int] = {
    torch.float16: 16,
    torch.float32: 32,
}
_BITS_TO_SCALE_DTYPE: dict[int, torch.dtype] = {
    16: torch.float16,
    32: torch.float32,
}

# Process-wide 2 KB constant decoding table mapping each uint8 byte -> (lo-7, hi-7).
_NIBBLE_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _get_nibble_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Returns cached (256, 2) table mapping byte b -> [(b & 0x0F) - 7, ((b >> 4) & 0x0F) - 7]."""
    key = (str(device), dtype)
    lut = _NIBBLE_LUT_CACHE.get(key)
    if lut is None:
        vals = torch.arange(256, dtype=torch.int64, device=device)
        lo = (vals & 0x0F) - INT4_OFFSET
        hi = ((vals >> 4) & 0x0F) - INT4_OFFSET
        lut = torch.stack((lo, hi), dim=-1).to(dtype=dtype).contiguous()
        _NIBBLE_LUT_CACHE[key] = lut
    return lut


def _pack_signed_nibbles(q_flat: torch.Tensor) -> torch.Tensor:
    """Packs 1D signed int8 values in {-7..+7} into contiguous uint8 (2 nibbles/byte)."""
    numel = int(q_flat.numel())
    if numel == 0:
        return torch.empty(0, dtype=torch.uint8, device=q_flat.device)
    u = (q_flat.to(torch.int16) + INT4_OFFSET).to(torch.uint8)
    if numel & 1:
        pad = torch.full((1,), INT4_OFFSET, dtype=torch.uint8, device=u.device)
        u = torch.cat((u, pad), dim=0)
    pairs = u.view(-1, 2)
    packed = (pairs[:, 0] & 0x0F) | ((pairs[:, 1] & 0x0F) << 4)
    return packed.contiguous()


def _unpack_signed_nibbles_bitwise(
    packed: torch.Tensor,
    numel: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Bitwise unpacks 1D uint8 nibble buffer into 1D signed values in {-7..+7}."""
    if numel == 0:
        return torch.empty(0, dtype=out_dtype, device=packed.device)
    lo = (packed & 0x0F).to(torch.int8) - INT4_OFFSET
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - INT4_OFFSET
    return torch.stack((lo, hi), dim=-1).reshape(-1)[:numel].to(out_dtype)


def _tensor_to_le_bytes(tensor: torch.Tensor) -> bytes:
    """Serializes a tensor to exact little-endian raw bytes (zero numpy dependency)."""
    if tensor.numel() == 0:
        return b""
    cpu = tensor.detach().cpu().contiguous().clone()
    raw = bytes(cpu.untyped_storage())
    itemsize = cpu.element_size()
    expected = cpu.numel() * itemsize
    if len(raw) != expected:
        raise RuntimeError(f"Storage byte-length mismatch: got {len(raw)}, expected {expected}")
    if sys.byteorder != "little" and itemsize > 1:
        buf = bytearray(raw)
        for offset in range(0, expected, itemsize):
            buf[offset : offset + itemsize] = reversed(buf[offset : offset + itemsize])
        return bytes(buf)
    return raw


def _le_bytes_to_tensor(
    raw: memoryview | bytes,
    dtype: torch.dtype,
    shape: tuple[int, ...],
) -> torch.Tensor:
    """Deserializes exact little-endian raw bytes into a fresh CPU tensor."""
    numel = math.prod(shape) if shape else 1
    itemsize = torch.empty((), dtype=dtype).element_size()
    expected = numel * itemsize
    if len(raw) != expected:
        raise ValueError(f"Binary payload length mismatch: got {len(raw)} bytes, expected {expected}")
    if expected == 0:
        return torch.empty(shape, dtype=dtype)
    buf = bytearray(raw)
    if sys.byteorder != "little" and itemsize > 1:
        for offset in range(0, expected, itemsize):
            buf[offset : offset + itemsize] = reversed(buf[offset : offset + itemsize])
    return torch.frombuffer(buf, dtype=dtype).clone().reshape(shape)


@dataclass
class PackedInt4Tensor:
    """Physical uint8 bit-packed symmetric signed int4 tensor with float16/float32 scales."""

    packed: torch.Tensor
    scales: torch.Tensor
    orig_shape: tuple[int, ...]
    group_size: int | None = None

    @property
    def numel(self) -> int:
        return int(math.prod(self.orig_shape)) if self.orig_shape else 1

    @property
    def scale_dtype(self) -> torch.dtype:
        return self.scales.dtype

    @property
    def device(self) -> torch.device:
        return self.packed.device

    def physical_bytes(self) -> int:
        """Exact physical storage bytes: packed uint8 bytes + scale bytes."""
        return (
            int(self.packed.numel()) * int(self.packed.element_size())
            + int(self.scales.numel()) * int(self.scales.element_size())
        )

    def float32_equivalent_bytes(self) -> int:
        """Equivalent uncompressed float32 footprint (4 bytes/param)."""
        return self.numel * 4

    def compression_ratio(self) -> float:
        phys = self.physical_bytes()
        if phys == 0:
            return 0.0
        return float(self.float32_equivalent_bytes()) / float(phys)

    def to(self, device: str | torch.device) -> PackedInt4Tensor:
        target = torch.device(device)
        return PackedInt4Tensor(
            packed=self.packed.to(target),
            scales=self.scales.to(target),
            orig_shape=self.orig_shape,
            group_size=self.group_size,
        )

    def unpack(self, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return unpack_int4_tensor(self, out_dtype=out_dtype)


def pack_int4_tensor(
    tensor: torch.Tensor,
    *,
    group_size: int | None = None,
    scale_dtype: torch.dtype = torch.float16,
) -> PackedInt4Tensor:
    """Packs an arbitrary tensor into physical 2x int4 -> 1x uint8 + float16/float32 scales.

    Uses symmetric signed int4 quantization (`q in {-7..+7}`, stored as `q + 7 in {0..14}`),
    matching `world_model_v5._quantize_tensor_int4_symmetric`. Odd element counts are padded
    with nibble `7` (signed `0`) and stripped on unpack via `orig_shape`.
    """
    if scale_dtype not in _SCALE_DTYPE_TO_BITS:
        raise ValueError(f"scale_dtype must be torch.float16 or torch.float32, got {scale_dtype}")
    if group_size is not None and int(group_size) <= 0:
        raise ValueError(f"group_size must be a positive integer or None, got {group_size}")

    orig_shape = tuple(int(d) for d in tensor.shape)
    with torch.no_grad():
        flat = tensor.detach().reshape(-1).to(torch.float32)
        numel = int(flat.numel())
        if numel == 0:
            return PackedInt4Tensor(
                packed=torch.empty(0, dtype=torch.uint8, device=tensor.device),
                scales=torch.empty(0, dtype=scale_dtype, device=tensor.device),
                orig_shape=orig_shape,
                group_size=int(group_size) if group_size is not None else None,
            )

        gs = int(group_size) if group_size is not None else None
        if gs is None or gs >= numel:
            w_max = flat.abs().max()
            s_f32 = torch.where(w_max >= 1e-12, w_max / 7.0, torch.zeros_like(w_max))
            scales = s_f32.to(scale_dtype).reshape(1)
            if not bool(torch.isfinite(scales).all().item()):
                raise OverflowError("Scale overflowed target scale_dtype during int4 packing")
            if float(scales[0].item()) == 0.0:
                q_flat = torch.zeros(numel, dtype=torch.int8, device=flat.device)
            else:
                q_flat = torch.clamp(torch.round(flat / s_f32), INT4_MIN, INT4_MAX).to(torch.int8)
        else:
            n_groups = (numel + gs - 1) // gs
            pad_len = n_groups * gs - numel
            padded = (
                F.pad(flat, (0, pad_len), value=0.0).view(n_groups, gs)
                if pad_len > 0
                else flat.view(n_groups, gs)
            )
            g_max = padded.abs().max(dim=1).values
            s_f32 = torch.where(g_max >= 1e-12, g_max / 7.0, torch.zeros_like(g_max))
            scales = s_f32.to(scale_dtype)
            if not bool(torch.isfinite(scales).all().item()):
                raise OverflowError("Group scale overflowed target scale_dtype during int4 packing")
            active = scales != 0
            safe_s = torch.where(active, s_f32, torch.ones_like(s_f32))
            q_2d = torch.where(
                active.unsqueeze(1),
                torch.clamp(torch.round(padded / safe_s.unsqueeze(1)), INT4_MIN, INT4_MAX),
                torch.zeros_like(padded),
            )
            q_flat = q_2d.reshape(-1)[:numel].to(torch.int8)

        packed = _pack_signed_nibbles(q_flat)
        return PackedInt4Tensor(
            packed=packed,
            scales=scales.contiguous(),
            orig_shape=orig_shape,
            group_size=gs,
        )


def unpack_int4_tensor(
    packed_tensor: PackedInt4Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpacks a `PackedInt4Tensor` back to dense floating-point tensor of `orig_shape`."""
    numel = packed_tensor.numel
    if numel == 0:
        return torch.empty(packed_tensor.orig_shape, dtype=out_dtype, device=packed_tensor.device)
    with torch.no_grad():
        q_flat = _unpack_signed_nibbles_bitwise(packed_tensor.packed, numel, out_dtype)
        scales_out = packed_tensor.scales.to(out_dtype)
        if scales_out.numel() == 1:
            out = q_flat * scales_out[0]
        else:
            gs = packed_tensor.group_size
            if gs is None or gs <= 0:
                raise ValueError("Multi-scale PackedInt4Tensor requires positive group_size")
            if numel % gs == 0:
                out = (q_flat.view(-1, gs) * scales_out.unsqueeze(1)).reshape(-1)
            else:
                out = q_flat * scales_out.repeat_interleave(gs)[:numel]
        return out.reshape(packed_tensor.orig_shape)


class PackedOrganArena:
    """Contiguous uint8 bit-packed arena for homogeneous frozen `DissipativeInt4Organ` banks.

    Stores all `N` organs' `(fc1.weight, fc1.bias, fc2.weight, fc2.bias)` in a single
    contiguous `[N, P_total]` `uint8` tensor (2 signed int4 weights per byte) plus a
    contiguous `[N, 4]` scale tensor (`float16` default, or `float32`). Executes batched
    unpack and forward across all `N` organs with ZERO Python `for`-loops over organs.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        scale_dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cpu",
        initial_capacity: int = 16,
    ) -> None:
        if int(in_dim) <= 0 or int(hidden_dim) <= 0 or int(out_dim) <= 0:
            raise ValueError("Organ dimensions (in_dim, hidden_dim, out_dim) must be positive")
        if scale_dtype not in _SCALE_DTYPE_TO_BITS:
            raise ValueError(f"scale_dtype must be torch.float16 or torch.float32, got {scale_dtype}")

        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.scale_dtype = scale_dtype
        self.device = torch.device(device)

        # Element counts and packed byte widths per organ
        self._n_w1 = self.hidden_dim * self.in_dim
        self._n_b1 = self.hidden_dim
        self._n_w2 = self.out_dim * self.hidden_dim
        self._n_b2 = self.out_dim
        self._params_per_organ = self._n_w1 + self._n_b1 + self._n_w2 + self._n_b2

        self._pw1 = (self._n_w1 + 1) // 2
        self._pb1 = (self._n_b1 + 1) // 2
        self._pw2 = (self._n_w2 + 1) // 2
        self._pb2 = (self._n_b2 + 1) // 2
        self._bytes_per_organ = self._pw1 + self._pb1 + self._pw2 + self._pb2

        # Byte column slices inside `_blob_buf`
        self._b_w1_end = self._pw1
        self._b_b1_end = self._b_w1_end + self._pb1
        self._b_w2_end = self._b_b1_end + self._pw2
        self._b_b2_end = self._b_w2_end + self._pb2

        # Unpacked nibble column offsets inside `raw` (shape [N, 2 * _bytes_per_organ])
        self._o_w1 = 0
        self._o_b1 = 2 * self._b_w1_end
        self._o_w2 = 2 * self._b_b1_end
        self._o_b2 = 2 * self._b_w2_end

        cap = max(0, int(initial_capacity))
        self._count = 0
        self._capacity = cap
        self._organ_ids: list[str] = []
        self._id_to_index: dict[str, int] = {}
        self._blob_buf = torch.empty((cap, self._bytes_per_organ), dtype=torch.uint8, device=self.device)
        self._scales_buf = torch.empty((cap, 4), dtype=self.scale_dtype, device=self.device)

    @property
    def n_organs(self) -> int:
        return self._count

    def __len__(self) -> int:
        return self._count

    @property
    def organ_ids(self) -> tuple[str, ...]:
        return tuple(self._organ_ids)

    @property
    def packed_blob(self) -> torch.Tensor:
        """Contiguous `[N, bytes_per_organ]` uint8 arena holding all packed weights & biases."""
        return self._blob_buf[: self._count]

    @property
    def scales(self) -> torch.Tensor:
        """Contiguous `[N, 4]` scale tensor for `(fc1.weight, fc1.bias, fc2.weight, fc2.bias)`."""
        return self._scales_buf[: self._count]

    @property
    def w1_packed(self) -> torch.Tensor:
        return self._blob_buf[: self._count, : self._b_w1_end]

    @property
    def b1_packed(self) -> torch.Tensor:
        return self._blob_buf[: self._count, self._b_w1_end : self._b_b1_end]

    @property
    def w2_packed(self) -> torch.Tensor:
        return self._blob_buf[: self._count, self._b_b1_end : self._b_w2_end]

    @property
    def b2_packed(self) -> torch.Tensor:
        return self._blob_buf[: self._count, self._b_w2_end : self._b_b2_end]

    @property
    def w1_scales(self) -> torch.Tensor:
        return self._scales_buf[: self._count, 0]

    @property
    def b1_scales(self) -> torch.Tensor:
        return self._scales_buf[: self._count, 1]

    @property
    def w2_scales(self) -> torch.Tensor:
        return self._scales_buf[: self._count, 2]

    @property
    def b2_scales(self) -> torch.Tensor:
        return self._scales_buf[: self._count, 3]

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self._capacity:
            return
        new_cap = max(needed, max(16, self._capacity * 2))
        new_blob = torch.empty((new_cap, self._bytes_per_organ), dtype=torch.uint8, device=self.device)
        new_scales = torch.empty((new_cap, 4), dtype=self.scale_dtype, device=self.device)
        if self._count > 0:
            new_blob[: self._count].copy_(self._blob_buf[: self._count])
            new_scales[: self._count].copy_(self._scales_buf[: self._count])
        self._blob_buf = new_blob
        self._scales_buf = new_scales
        self._capacity = new_cap

    def append_organ(
        self,
        organ_id: str,
        organ: DissipativeInt4Organ,
        *,
        require_frozen: bool = True,
    ) -> int:
        """Packs a homogeneous `DissipativeInt4Organ` into the contiguous uint8 arena."""
        if not isinstance(organ_id, str) or not organ_id:
            raise ValueError("organ_id must be a non-empty string")
        if organ_id in self._id_to_index:
            raise ValueError(f"Duplicate organ_id in PackedOrganArena: {organ_id!r}")
        if require_frozen and not bool(getattr(organ, "frozen_int4", False)):
            raise ValueError(
                f"Organ {organ_id!r} is not frozen to int4 (call organ.freeze_to_int4_() first)"
            )
        if (
            int(organ.in_dim) != self.in_dim
            or int(organ.hidden_dim) != self.hidden_dim
            or int(organ.out_dim) != self.out_dim
        ):
            raise ValueError(
                f"Organ {organ_id!r} dims {(organ.in_dim, organ.hidden_dim, organ.out_dim)} "
                f"do not match arena dims {(self.in_dim, self.hidden_dim, self.out_dim)}"
            )

        p_w1 = pack_int4_tensor(organ.fc1.weight, scale_dtype=self.scale_dtype)
        p_b1 = pack_int4_tensor(organ.fc1.bias, scale_dtype=self.scale_dtype)
        p_w2 = pack_int4_tensor(organ.fc2.weight, scale_dtype=self.scale_dtype)
        p_b2 = pack_int4_tensor(organ.fc2.bias, scale_dtype=self.scale_dtype)

        idx = self._count
        self._ensure_capacity(idx + 1)
        with torch.no_grad():
            self._blob_buf[idx, : self._b_w1_end].copy_(p_w1.packed.to(self.device))
            self._blob_buf[idx, self._b_w1_end : self._b_b1_end].copy_(p_b1.packed.to(self.device))
            self._blob_buf[idx, self._b_b1_end : self._b_w2_end].copy_(p_w2.packed.to(self.device))
            self._blob_buf[idx, self._b_w2_end : self._b_b2_end].copy_(p_b2.packed.to(self.device))
            self._scales_buf[idx, 0] = p_w1.scales[0].to(self.device)
            self._scales_buf[idx, 1] = p_b1.scales[0].to(self.device)
            self._scales_buf[idx, 2] = p_w2.scales[0].to(self.device)
            self._scales_buf[idx, 3] = p_b2.scales[0].to(self.device)
        self._count += 1
        self._organ_ids.append(organ_id)
        self._id_to_index[organ_id] = idx
        return idx

    @classmethod
    def from_organs(
        cls,
        organs: Sequence[tuple[str, DissipativeInt4Organ]],
        *,
        scale_dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cpu",
        require_frozen: bool = True,
    ) -> PackedOrganArena:
        """Constructs a compacted `PackedOrganArena` from a non-empty sequence of `(id, organ)`."""
        if not organs:
            raise ValueError("from_organs requires at least one (organ_id, organ) pair")
        first = organs[0][1]
        arena = cls(
            in_dim=first.in_dim,
            hidden_dim=first.hidden_dim,
            out_dim=first.out_dim,
            scale_dtype=scale_dtype,
            device=device,
            initial_capacity=len(organs),
        )
        for oid, org in organs:
            arena.append_organ(oid, org, require_frozen=require_frozen)
        return arena

    def compact(self) -> PackedOrganArena:
        """Trims backing tensor storage to exact `N` organs (zero unused slack bytes)."""
        if self._capacity != self._count:
            self._blob_buf = self._blob_buf[: self._count].contiguous().clone()
            self._scales_buf = self._scales_buf[: self._count].contiguous().clone()
            self._capacity = self._count
        return self

    def to(self, device: str | torch.device) -> PackedOrganArena:
        """Moves contiguous packed arena buffers in-place to `device` (CPU or CUDA)."""
        target = torch.device(device)
        if target != self.device:
            self._blob_buf = self._blob_buf.to(target)
            self._scales_buf = self._scales_buf.to(target)
            self.device = target
        return self

    def unpack_all_weights(
        self,
        out_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized single-shot unpack of all `N` organs -> `(W1, b1, W2, b2)` (zero loops)."""
        n = self._count
        if n == 0:
            return (
                torch.empty((0, self.hidden_dim, self.in_dim), dtype=out_dtype, device=self.device),
                torch.empty((0, self.hidden_dim), dtype=out_dtype, device=self.device),
                torch.empty((0, self.out_dim, self.hidden_dim), dtype=out_dtype, device=self.device),
                torch.empty((0, self.out_dim), dtype=out_dtype, device=self.device),
            )
        with torch.no_grad():
            lut = _get_nibble_lut(self.device, out_dtype)
            raw = F.embedding(self._blob_buf[:n].to(torch.int32), lut).view(n, -1)
            s = self._scales_buf[:n].to(out_dtype)
            w1 = (raw[:, self._o_w1 : self._o_w1 + self._n_w1] * s[:, 0:1]).reshape(
                n, self.hidden_dim, self.in_dim
            )
            b1 = raw[:, self._o_b1 : self._o_b1 + self._n_b1] * s[:, 1:2]
            w2 = (raw[:, self._o_w2 : self._o_w2 + self._n_w2] * s[:, 2:3]).reshape(
                n, self.out_dim, self.hidden_dim
            )
            b2 = raw[:, self._o_b2 : self._o_b2 + self._n_b2] * s[:, 3:4]
            return w1, b1, w2, b2

    def unpack_organ(
        self,
        index_or_id: int | str,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> DissipativeInt4Organ:
        """Reconstructs a single frozen `DissipativeInt4Organ` for auditing or inspection."""
        idx = self._id_to_index[index_or_id] if isinstance(index_or_id, str) else int(index_or_id)
        if idx < 0 or idx >= self._count:
            raise IndexError(f"Organ index {idx} out of range for arena of size {self._count}")
        w1_all, b1_all, w2_all, b2_all = self.unpack_all_weights(out_dtype=out_dtype)
        organ = DissipativeInt4Organ(self.in_dim, self.hidden_dim, self.out_dim).to(self.device)
        with torch.no_grad():
            organ.fc1.weight.copy_(w1_all[idx])
            organ.fc1.bias.copy_(b1_all[idx])
            organ.fc2.weight.copy_(w2_all[idx])
            organ.fc2.bias.copy_(b2_all[idx])
            for p in organ.parameters():
                p.requires_grad_(False)
        organ.frozen_int4 = True
        return organ

    def forward_all(self, x: torch.Tensor) -> torch.Tensor:
        """Batched forward across all `N` organs returning `(*lead, N, out_dim)` (zero loops)."""
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"Expected input last dim {self.in_dim}, got {x.shape[-1]}")
        if x.device != self.device:
            raise ValueError(f"Input device {x.device} does not match arena device {self.device}")
        lead_shape = x.shape[:-1]
        n = self._count
        if n == 0:
            return torch.zeros((*lead_shape, 0, self.out_dim), dtype=x.dtype, device=self.device)
        with torch.no_grad():
            x_2d = x.reshape(-1, self.in_dim)
            b = int(x_2d.shape[0])
            w1, b1, w2, b2 = self.unpack_all_weights(out_dtype=x.dtype)
            h = F.silu(
                F.linear(
                    x_2d,
                    w1.reshape(n * self.hidden_dim, self.in_dim),
                    b1.reshape(n * self.hidden_dim),
                ).view(b, n, self.hidden_dim)
            )
            y = torch.einsum("bnh,noh->bno", h, w2) + b2.unsqueeze(0)
            return y.reshape(*lead_shape, n, self.out_dim)

    def forward_sum(self, x: torch.Tensor) -> torch.Tensor:
        """Batched additive forward across all `N` organs returning `(*lead, out_dim)` (zero loops)."""
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"Expected input last dim {self.in_dim}, got {x.shape[-1]}")
        if x.device != self.device:
            raise ValueError(f"Input device {x.device} does not match arena device {self.device}")
        lead_shape = x.shape[:-1]
        n = self._count
        if n == 0:
            return torch.zeros((*lead_shape, self.out_dim), dtype=x.dtype, device=self.device)
        with torch.no_grad():
            x_2d = x.reshape(-1, self.in_dim)
            b = int(x_2d.shape[0])
            w1, b1, w2, b2 = self.unpack_all_weights(out_dtype=x.dtype)
            h = F.silu(
                F.linear(
                    x_2d,
                    w1.reshape(n * self.hidden_dim, self.in_dim),
                    b1.reshape(n * self.hidden_dim),
                ).view(b, n, self.hidden_dim)
            )
            y = torch.einsum("bnh,noh->bno", h, w2).sum(dim=1) + b2.sum(dim=0)
            return y.reshape(*lead_shape, self.out_dim)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_sum(x)

    def physical_bytes(self) -> int:
        """Exact physical byte footprint of live packed uint8 weights/biases + scales."""
        if self._count == 0:
            return 0
        scale_itemsize = int(self._scales_buf.element_size())
        return self._count * (self._bytes_per_organ + 4 * scale_itemsize)

    def allocated_buffer_bytes(self) -> int:
        """Actual backing tensor storage bytes including pre-allocated capacity slack."""
        return (
            int(self._blob_buf.untyped_storage().nbytes())
            + int(self._scales_buf.untyped_storage().nbytes())
        )

    def float32_equivalent_bytes(self) -> int:
        """Uncompressed float32 equivalent footprint (4 bytes per parameter)."""
        return self._count * self._params_per_organ * 4

    def compression_ratio(self) -> float:
        phys = self.physical_bytes()
        if phys == 0:
            return 0.0
        return float(self.float32_equivalent_bytes()) / float(phys)

    def save_binary(self, path: str | Path) -> int:
        """Writes zero-JSON compact binary arena (`OCV5ARNA` + struct header + raw bytes)."""
        scale_bits = _SCALE_DTYPE_TO_BITS[self.scale_dtype]
        chunks: list[bytes] = [
            _HEADER_STRUCT.pack(
                BINARY_MAGIC,
                BINARY_VERSION,
                self._count,
                self.in_dim,
                self.hidden_dim,
                self.out_dim,
                scale_bits,
            )
        ]
        for oid in self._organ_ids:
            enc = oid.encode("utf-8")
            if len(enc) > 0xFFFF:
                raise ValueError(f"organ_id UTF-8 length {len(enc)} exceeds uint16 limit (65535)")
            chunks.append(_ID_LEN_STRUCT.pack(len(enc)))
            chunks.append(enc)

        # Contiguous raw uint8 weights + float16/float32 scales + int4-packed biases
        chunks.append(_tensor_to_le_bytes(self.w1_packed))
        chunks.append(_tensor_to_le_bytes(self.w2_packed))
        chunks.append(_tensor_to_le_bytes(self.scales))
        chunks.append(_tensor_to_le_bytes(self.b1_packed))
        chunks.append(_tensor_to_le_bytes(self.b2_packed))

        payload = b"".join(chunks)
        target = Path(path)
        target.write_bytes(payload)
        return len(payload)

    @classmethod
    def load_binary(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> PackedOrganArena:
        """Loads and fail-closed validates a zero-JSON compact `OCV5ARNA` binary arena."""
        raw = Path(path).read_bytes()
        view = memoryview(raw)
        total_len = len(raw)
        if total_len < _HEADER_STRUCT.size:
            raise ValueError(f"Truncated OCV5ARNA file: {total_len} < {_HEADER_STRUCT.size} bytes")

        magic, version, n_organs, in_dim, hidden_dim, out_dim, scale_bits = _HEADER_STRUCT.unpack_from(
            view, 0
        )
        if magic != BINARY_MAGIC:
            raise ValueError(f"Invalid arena binary magic: expected {BINARY_MAGIC!r}, got {magic!r}")
        if version != BINARY_VERSION:
            raise ValueError(f"Unsupported arena binary version: {version}")
        if scale_bits not in _BITS_TO_SCALE_DTYPE:
            raise ValueError(f"Unsupported scale_bits in arena binary header: {scale_bits}")

        scale_dtype = _BITS_TO_SCALE_DTYPE[scale_bits]
        arena = cls(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            scale_dtype=scale_dtype,
            device=device,
            initial_capacity=n_organs,
        )

        offset = _HEADER_STRUCT.size
        organ_ids: list[str] = []
        seen: set[str] = set()
        for _ in range(n_organs):
            if offset + _ID_LEN_STRUCT.size > total_len:
                raise ValueError("Truncated organ ID length table in OCV5ARNA binary")
            (id_len,) = _ID_LEN_STRUCT.unpack_from(view, offset)
            offset += _ID_LEN_STRUCT.size
            if offset + id_len > total_len:
                raise ValueError("Truncated organ ID UTF-8 payload in OCV5ARNA binary")
            oid = bytes(view[offset : offset + id_len]).decode("utf-8")
            offset += id_len
            if not oid or oid in seen:
                raise ValueError(f"Invalid or duplicate organ_id in OCV5ARNA binary: {oid!r}")
            seen.add(oid)
            organ_ids.append(oid)

        scale_itemsize = scale_bits // 8
        n_w1_bytes = n_organs * arena._pw1
        n_w2_bytes = n_organs * arena._pw2
        n_sc_bytes = n_organs * 4 * scale_itemsize
        n_b1_bytes = n_organs * arena._pb1
        n_b2_bytes = n_organs * arena._pb2
        expected_remaining = n_w1_bytes + n_w2_bytes + n_sc_bytes + n_b1_bytes + n_b2_bytes
        if total_len - offset != expected_remaining:
            raise ValueError(
                f"Binary payload size mismatch: remaining {total_len - offset} bytes, "
                f"expected {expected_remaining}"
            )

        w1_t = _le_bytes_to_tensor(view[offset : offset + n_w1_bytes], torch.uint8, (n_organs, arena._pw1))
        offset += n_w1_bytes
        w2_t = _le_bytes_to_tensor(view[offset : offset + n_w2_bytes], torch.uint8, (n_organs, arena._pw2))
        offset += n_w2_bytes
        sc_t = _le_bytes_to_tensor(view[offset : offset + n_sc_bytes], scale_dtype, (n_organs, 4))
        offset += n_sc_bytes
        b1_t = _le_bytes_to_tensor(view[offset : offset + n_b1_bytes], torch.uint8, (n_organs, arena._pb1))
        offset += n_b1_bytes
        b2_t = _le_bytes_to_tensor(view[offset : offset + n_b2_bytes], torch.uint8, (n_organs, arena._pb2))

        if n_organs > 0:
            with torch.no_grad():
                arena._blob_buf[:, : arena._b_w1_end].copy_(w1_t.to(arena.device))
                arena._blob_buf[:, arena._b_w1_end : arena._b_b1_end].copy_(b1_t.to(arena.device))
                arena._blob_buf[:, arena._b_b1_end : arena._b_w2_end].copy_(w2_t.to(arena.device))
                arena._blob_buf[:, arena._b_w2_end : arena._b_b2_end].copy_(b2_t.to(arena.device))
                arena._scales_buf.copy_(sc_t.to(arena.device))

        arena._count = n_organs
        arena._organ_ids = organ_ids
        arena._id_to_index = {oid: i for i, oid in enumerate(organ_ids)}
        return arena


__all__ = [
    "BINARY_MAGIC",
    "BINARY_VERSION",
    "INT4_MAX",
    "INT4_MIN",
    "INT4_OFFSET",
    "PackedInt4Tensor",
    "PackedOrganArena",
    "pack_int4_tensor",
    "unpack_int4_tensor",
]
