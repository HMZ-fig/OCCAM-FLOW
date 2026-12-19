"""OCCAM-FLOW v5 — L3 Bootstrap Organ Apoptosis Manager & O(1) Compact Pool Index.

Pure Python stdlib ONLY (`array`, `dataclasses`, `fractions`, `math`, `struct`, `typing`).
Implements:
  1. `CompactPoolIndex`: Lightweight packed integer-array O(1) pool table using
     `array('I')` / `array('Q')` / `array('B')` (18 bytes/slot), O(1) running `used_bits`,
     O(1) `rid -> slot_idx` lookup, free-list slot recycling, Axiom-II conservation checks,
     and exact `struct`-based binary serialization (`to_bytes()` / `from_bytes()`, zero JSON).
  2. `BootstrapApoptosisManager`: 3-stage Axiom-III lifecycle for L3 scaffolding/bootstrap
     organs (`seed_bootstrap_organ` -> `evaluate_apoptosis` -> `execute_apoptosis`),
     enforcing C29 anti-wireheading kernel protection, C46 dependency-closed active-dependent
     blocking, exact C14/C42 damped apoptosis hysteresis, and C03 multi-tick synchronous
     `D_out` outlet flushing billed strictly inside `ImmutableKernel`'s `FlatBitPool`.

Author: XiaontOVO · AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed with GPT-6.3 (via Codex).
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from fractions import Fraction
import math
import struct
from typing import Sequence

from .immutable_kernel import FlowRecord, ImmutableKernel
from .lyapunov_ledger import OrganDAGLedger, UnifiedLyapunovLedger

FLAG_ACTIVE = 1 << 0
FLAG_FROZEN = 1 << 1
FLAG_TOPOLOGY = 1 << 2
FLAG_PROTECTED_KERNEL = 1 << 3

PROTECTED_KERNEL_IDS = frozenset({"K_min", "K_port", "K_ledg", "K_ref"})

_MAGIC = b"OCPI"
_VERSION = 1
_UINT32_MAX = 0xFFFFFFFF
_UINT64_MAX = 0xFFFFFFFFFFFFFFFF

# Header (48 bytes): magic(4s), version(H), rid_mode(H), capacity_bits(Q), used_bits(Q),
# n_slots(I), n_active(I), n_free(I), next_slot_id(I), next_byte_offset(Q)
_HEADER_STRUCT = struct.Struct("<4sHHQQIIIIQ")
# Packed slot tuple (18 bytes/slot): slot_id(I), byte_offset(Q), bit_len(I), flags(B), is_bootstrap(B)
_SLOT_STRUCT = struct.Struct("<IQIBB")
_U32_STRUCT = struct.Struct("<I")
_I64_STRUCT = struct.Struct("<q")
_U16_STRUCT = struct.Struct("<H")

_RID_MODE_IMPLICIT_SLOT_ID = 0
_RID_MODE_UINT32 = 1
_RID_MODE_UTF8 = 2
_RID_MODE_MIXED = 3


def _F(x: int | float | str | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


def _is_int_rid(rid: object) -> bool:
    return isinstance(rid, int) and not isinstance(rid, bool)


class CompactPoolIndex:
    """Lightweight integer-only O(1) FlatBitPool index (18 bytes/slot in packed arrays).

    Stores `(slot_id, byte_offset, bit_len, flags, is_bootstrap)` across compact stdlib
    integer arrays (`array('I')`, `array('Q')`, `array('B')`), with O(1) `rid -> slot_idx`
    lookup, O(1) running `used_bits`, O(1) free-list slot recycling, Axiom-II conservation
    assertions, and exact `struct` binary export/import (zero JSON).
    """

    SLOT_BYTES = _SLOT_STRUCT.size  # 18 bytes per slot

    def __init__(self, capacity_bits: int) -> None:
        cap = int(capacity_bits)
        if cap < 0 or cap > _UINT64_MAX:
            raise ValueError(f"capacity_bits must be in [0, {_UINT64_MAX}], got {cap}")
        self.capacity_bits: int = cap
        self._slot_ids: array = array("I")
        self._byte_offsets: array = array("Q")
        self._bit_lens: array = array("I")
        self._flags: array = array("B")
        self._is_bootstrap: array = array("B")
        self._free_slots: array = array("I")
        self._rid_to_slot: dict[int | str, int] = {}
        self._slot_to_rid: list[int | str | None] = []
        self._used_bits: int = 0
        self._active_count: int = 0
        self._next_slot_id: int = 1
        self._next_byte_offset: int = 0
        self._recycled_count: int = 0

    @property
    def used_bits(self) -> int:
        return self._used_bits

    @property
    def free_bits(self) -> int:
        return self.capacity_bits - self._used_bits

    @property
    def active_count(self) -> int:
        return self._active_count

    @property
    def slot_count(self) -> int:
        return len(self._slot_ids)

    @property
    def free_slot_count(self) -> int:
        return len(self._free_slots)

    @property
    def recycled_count(self) -> int:
        return self._recycled_count

    @property
    def array_byte_size(self) -> int:
        return (
            len(self._slot_ids) * self._slot_ids.itemsize
            + len(self._byte_offsets) * self._byte_offsets.itemsize
            + len(self._bit_lens) * self._bit_lens.itemsize
            + len(self._flags) * self._flags.itemsize
            + len(self._is_bootstrap) * self._is_bootstrap.itemsize
        )

    @property
    def bytes_per_slot(self) -> float:
        n = len(self._slot_ids)
        return float(self.array_byte_size) / n if n > 0 else float(self.SLOT_BYTES)

    def can_add(self, rid: int | str, bit_len: int) -> tuple[bool, str]:
        if not (_is_int_rid(rid) or isinstance(rid, str)):
            return False, "invalid_rid_type"
        if rid in self._rid_to_slot:
            return False, "duplicate_rid"
        bl = int(bit_len)
        if bl < 0:
            return False, "negative_bits_rejected"
        if bl > _UINT32_MAX:
            return False, "bit_len_overflow"
        if self._used_bits + bl > self.capacity_bits:
            return False, "capacity_exceeded"
        return True, "ok"

    def add(
        self,
        rid: int | str,
        bit_len: int,
        *,
        byte_offset: int | None = None,
        flags: int = 0,
        is_bootstrap: bool = False,
        slot_id: int | None = None,
    ) -> int:
        ok, why = self.can_add(rid, bit_len)
        if not ok:
            raise ValueError(f"CompactPoolIndex.add rejected ({why}) for rid={rid!r}, bit_len={bit_len}")

        bl = int(bit_len)
        fl = (int(flags) & 0xFF) | FLAG_ACTIVE
        boot = 1 if is_bootstrap else 0

        if slot_id is not None:
            sid = int(slot_id)
            if sid < 0 or sid > _UINT32_MAX:
                raise ValueError(f"slot_id out of uint32 range: {sid}")
            if sid >= self._next_slot_id:
                self._next_slot_id = min(_UINT32_MAX, sid + 1)
        elif _is_int_rid(rid) and 0 <= int(rid) <= _UINT32_MAX:
            sid = int(rid)
            if sid >= self._next_slot_id:
                self._next_slot_id = min(_UINT32_MAX, sid + 1)
        else:
            sid = self._next_slot_id
            if sid > _UINT32_MAX:
                raise OverflowError("CompactPoolIndex uint32 slot_id exhausted")
            self._next_slot_id = sid + 1

        if byte_offset is None:
            boff = self._next_byte_offset
            next_off = boff + ((bl + 7) // 8)
            if next_off > _UINT64_MAX:
                raise OverflowError("CompactPoolIndex uint64 byte_offset exhausted")
            self._next_byte_offset = next_off
        else:
            boff = int(byte_offset)
            if boff < 0 or boff > _UINT64_MAX:
                raise ValueError(f"byte_offset out of uint64 range: {boff}")
            end_off = boff + ((bl + 7) // 8)
            if end_off > self._next_byte_offset:
                self._next_byte_offset = min(_UINT64_MAX, end_off)

        if self._free_slots:
            slot_idx = self._free_slots.pop()
            self._slot_ids[slot_idx] = sid
            self._byte_offsets[slot_idx] = boff
            self._bit_lens[slot_idx] = bl
            self._flags[slot_idx] = fl
            self._is_bootstrap[slot_idx] = boot
            self._slot_to_rid[slot_idx] = rid
            self._recycled_count += 1
        else:
            slot_idx = len(self._slot_ids)
            self._slot_ids.append(sid)
            self._byte_offsets.append(boff)
            self._bit_lens.append(bl)
            self._flags.append(fl)
            self._is_bootstrap.append(boot)
            self._slot_to_rid.append(rid)

        self._rid_to_slot[rid] = slot_idx
        self._used_bits += bl
        self._active_count += 1
        return slot_idx

    def evict(self, rid: int | str) -> int:
        slot_idx = self._rid_to_slot.pop(rid, None)
        if slot_idx is None:
            raise KeyError(f"CompactPoolIndex.evict: active rid not found: {rid!r}")
        if (self._flags[slot_idx] & FLAG_ACTIVE) == 0:
            raise AssertionError(f"Corrupted inactive slot at index {slot_idx} for rid={rid!r}")
        freed = int(self._bit_lens[slot_idx])
        self._slot_ids[slot_idx] = 0
        self._byte_offsets[slot_idx] = 0
        self._bit_lens[slot_idx] = 0
        self._flags[slot_idx] = 0
        self._is_bootstrap[slot_idx] = 0
        self._slot_to_rid[slot_idx] = None
        self._free_slots.append(slot_idx)
        self._used_bits -= freed
        self._active_count -= 1
        return freed

    def lookup(self, rid: int | str) -> int | None:
        return self._rid_to_slot.get(rid)

    def get(self, rid: int | str) -> tuple[int, int, int, int, int] | None:
        slot_idx = self._rid_to_slot.get(rid)
        if slot_idx is None:
            return None
        return self.get_slot(slot_idx)

    def get_slot(self, slot_idx: int) -> tuple[int, int, int, int, int]:
        return (
            int(self._slot_ids[slot_idx]),
            int(self._byte_offsets[slot_idx]),
            int(self._bit_lens[slot_idx]),
            int(self._flags[slot_idx]),
            int(self._is_bootstrap[slot_idx]),
        )

    def set_flags(self, rid: int | str, flags: int) -> None:
        slot_idx = self._rid_to_slot.get(rid)
        if slot_idx is None:
            raise KeyError(f"CompactPoolIndex.set_flags: active rid not found: {rid!r}")
        self._flags[slot_idx] = (int(flags) & 0xFF) | FLAG_ACTIVE

    def __contains__(self, rid: object) -> bool:
        return rid in self._rid_to_slot

    def __len__(self) -> int:
        return self._active_count

    def assert_invariants(self) -> bool:
        n = len(self._slot_ids)
        if not (
            len(self._byte_offsets) == n
            and len(self._bit_lens) == n
            and len(self._flags) == n
            and len(self._is_bootstrap) == n
            and len(self._slot_to_rid) == n
        ):
            raise AssertionError("CompactPoolIndex array length mismatch")
        if self._used_bits < 0 or self._used_bits > self.capacity_bits:
            raise AssertionError(
                f"CompactPoolIndex Axiom-II violation: used_bits={self._used_bits}, cap={self.capacity_bits}"
            )
        active_sum = 0
        active_seen = 0
        for i in range(n):
            fl = self._flags[i]
            bl = self._bit_lens[i]
            rid = self._slot_to_rid[i]
            if fl & FLAG_ACTIVE:
                if rid is None:
                    raise AssertionError(f"Active slot {i} missing rid")
                if self._rid_to_slot.get(rid) != i:
                    raise AssertionError(f"Broken rid->slot mapping for rid={rid!r} at slot {i}")
                if self._is_bootstrap[i] not in (0, 1):
                    raise AssertionError(f"Invalid is_bootstrap value at slot {i}")
                active_sum += bl
                active_seen += 1
            else:
                if bl != 0 or self._is_bootstrap[i] != 0 or rid is not None:
                    raise AssertionError(f"Dirty inactive slot {i}")
        if active_sum != self._used_bits:
            raise AssertionError(
                f"CompactPoolIndex conservation broken: sum(active bit_len)={active_sum} != used_bits={self._used_bits}"
            )
        if active_seen != self._active_count or len(self._rid_to_slot) != active_seen:
            raise AssertionError("CompactPoolIndex active_count / rid map mismatch")
        free_set = set(self._free_slots)
        if len(free_set) != len(self._free_slots):
            raise AssertionError("Duplicate index in CompactPoolIndex free_slots")
        if active_seen + len(free_set) != n:
            raise AssertionError("CompactPoolIndex active + free != slot_count")
        for fi in free_set:
            if fi >= n or (self._flags[fi] & FLAG_ACTIVE) != 0:
                raise AssertionError(f"Invalid free slot index {fi}")
        return True

    def to_bytes(self) -> bytes:
        """Exact binary export using stdlib `struct` (zero JSON)."""
        self.assert_invariants()
        n_slots = len(self._slot_ids)
        n_free = len(self._free_slots)
        active_indices = [i for i in range(n_slots) if (self._flags[i] & FLAG_ACTIVE) != 0]

        if all(
            _is_int_rid(self._slot_to_rid[i]) and self._slot_to_rid[i] == self._slot_ids[i]
            for i in active_indices
        ):
            rid_mode = _RID_MODE_IMPLICIT_SLOT_ID
        elif all(
            _is_int_rid(self._slot_to_rid[i]) and 0 <= int(self._slot_to_rid[i]) <= _UINT32_MAX
            for i in active_indices
        ):
            rid_mode = _RID_MODE_UINT32
        elif all(isinstance(self._slot_to_rid[i], str) for i in active_indices):
            rid_mode = _RID_MODE_UTF8
        else:
            rid_mode = _RID_MODE_MIXED

        base_len = _HEADER_STRUCT.size + n_slots * _SLOT_STRUCT.size + n_free * _U32_STRUCT.size
        buf = bytearray(base_len)
        _HEADER_STRUCT.pack_into(
            buf,
            0,
            _MAGIC,
            _VERSION,
            rid_mode,
            self.capacity_bits,
            self._used_bits,
            n_slots,
            self._active_count,
            n_free,
            self._next_slot_id,
            self._next_byte_offset,
        )
        pos = _HEADER_STRUCT.size
        slot_pack = _SLOT_STRUCT.pack_into
        s_ids, b_offs, b_lens, flgs, boots = (
            self._slot_ids,
            self._byte_offsets,
            self._bit_lens,
            self._flags,
            self._is_bootstrap,
        )
        for i in range(n_slots):
            slot_pack(buf, pos, s_ids[i], b_offs[i], b_lens[i], flgs[i], boots[i])
            pos += _SLOT_STRUCT.size
        u32_pack = _U32_STRUCT.pack_into
        for fi in self._free_slots:
            u32_pack(buf, pos, fi)
            pos += _U32_STRUCT.size

        if rid_mode == _RID_MODE_IMPLICIT_SLOT_ID:
            return bytes(buf)
        if rid_mode == _RID_MODE_UINT32:
            tail = bytearray(len(active_indices) * _U32_STRUCT.size)
            tpos = 0
            for i in active_indices:
                u32_pack(tail, tpos, int(self._slot_to_rid[i]))  # type: ignore[arg-type]
                tpos += _U32_STRUCT.size
            buf.extend(tail)
            return bytes(buf)
        if rid_mode == _RID_MODE_UTF8:
            for i in active_indices:
                raw_s = self._slot_to_rid[i].encode("utf-8")  # type: ignore[union-attr]
                slen = len(raw_s)
                if slen < 255:
                    buf.append(slen)
                else:
                    if slen > 0xFFFF:
                        raise ValueError(f"UTF-8 rid exceeds 65535 bytes: {slen}")
                    buf.append(255)
                    buf.extend(_U16_STRUCT.pack(slen))
                buf.extend(raw_s)
            return bytes(buf)

        for i in active_indices:
            rid = self._slot_to_rid[i]
            if isinstance(rid, str):
                raw_s = rid.encode("utf-8")
                slen = len(raw_s)
                buf.append(0)
                if slen < 255:
                    buf.append(slen)
                else:
                    if slen > 0xFFFF:
                        raise ValueError(f"UTF-8 rid exceeds 65535 bytes: {slen}")
                    buf.append(255)
                    buf.extend(_U16_STRUCT.pack(slen))
                buf.extend(raw_s)
            else:
                buf.append(1)
                buf.extend(_I64_STRUCT.pack(int(rid)))  # type: ignore[arg-type]
        return bytes(buf)

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> CompactPoolIndex:
        """Exact binary import using stdlib `struct` (fail-closed validation)."""
        mv = memoryview(data)
        total_len = len(mv)
        if total_len < _HEADER_STRUCT.size:
            raise ValueError(f"CompactPoolIndex binary truncated: {total_len} < {_HEADER_STRUCT.size}")
        (
            magic,
            version,
            rid_mode,
            capacity_bits,
            used_bits,
            n_slots,
            n_active,
            n_free,
            next_slot_id,
            next_byte_offset,
        ) = _HEADER_STRUCT.unpack_from(mv, 0)
        if magic != _MAGIC:
            raise ValueError(f"Invalid CompactPoolIndex magic: {magic!r}")
        if version != _VERSION:
            raise ValueError(f"Unsupported CompactPoolIndex version: {version}")
        if rid_mode not in (
            _RID_MODE_IMPLICIT_SLOT_ID,
            _RID_MODE_UINT32,
            _RID_MODE_UTF8,
            _RID_MODE_MIXED,
        ):
            raise ValueError(f"Invalid CompactPoolIndex rid_mode: {rid_mode}")

        base_end = _HEADER_STRUCT.size + n_slots * _SLOT_STRUCT.size + n_free * _U32_STRUCT.size
        if total_len < base_end:
            raise ValueError(f"CompactPoolIndex binary truncated: {total_len} < {base_end}")

        obj = cls(capacity_bits=capacity_bits)
        obj._used_bits = used_bits
        obj._active_count = n_active
        obj._next_slot_id = next_slot_id
        obj._next_byte_offset = next_byte_offset

        pos = _HEADER_STRUCT.size
        slot_unpack = _SLOT_STRUCT.unpack_from
        active_indices: list[int] = []
        for i in range(n_slots):
            sid, boff, bl, fl, boot = slot_unpack(mv, pos)
            pos += _SLOT_STRUCT.size
            obj._slot_ids.append(sid)
            obj._byte_offsets.append(boff)
            obj._bit_lens.append(bl)
            obj._flags.append(fl)
            obj._is_bootstrap.append(boot)
            obj._slot_to_rid.append(None)
            if fl & FLAG_ACTIVE:
                active_indices.append(i)

        if len(active_indices) != n_active:
            raise ValueError(
                f"CompactPoolIndex active slot count mismatch: header={n_active}, decoded={len(active_indices)}"
            )

        u32_unpack = _U32_STRUCT.unpack_from
        for _ in range(n_free):
            (fi,) = u32_unpack(mv, pos)
            pos += _U32_STRUCT.size
            obj._free_slots.append(fi)

        def _read_str(p: int) -> tuple[str, int]:
            if p >= total_len:
                raise ValueError("CompactPoolIndex truncated in UTF-8 rid table")
            slen = mv[p]
            p += 1
            if slen == 255:
                if p + 2 > total_len:
                    raise ValueError("CompactPoolIndex truncated in extended UTF-8 length")
                (slen,) = _U16_STRUCT.unpack_from(mv, p)
                p += 2
            if p + slen > total_len:
                raise ValueError("CompactPoolIndex truncated in UTF-8 rid payload")
            return bytes(mv[p : p + slen]).decode("utf-8"), p + slen

        if rid_mode == _RID_MODE_IMPLICIT_SLOT_ID:
            for i in active_indices:
                rid: int | str = int(obj._slot_ids[i])
                if rid in obj._rid_to_slot:
                    raise ValueError(f"Duplicate active rid in binary image: {rid!r}")
                obj._rid_to_slot[rid] = i
                obj._slot_to_rid[i] = rid
        elif rid_mode == _RID_MODE_UINT32:
            if pos + n_active * 4 != total_len:
                raise ValueError("CompactPoolIndex uint32 rid section length mismatch")
            for i in active_indices:
                (rid_i,) = u32_unpack(mv, pos)
                pos += 4
                if rid_i in obj._rid_to_slot:
                    raise ValueError(f"Duplicate active rid in binary image: {rid_i!r}")
                obj._rid_to_slot[rid_i] = i
                obj._slot_to_rid[i] = rid_i
        elif rid_mode == _RID_MODE_UTF8:
            for i in active_indices:
                rid_s, pos = _read_str(pos)
                if rid_s in obj._rid_to_slot:
                    raise ValueError(f"Duplicate active rid in binary image: {rid_s!r}")
                obj._rid_to_slot[rid_s] = i
                obj._slot_to_rid[i] = rid_s
        else:
            for i in active_indices:
                if pos >= total_len:
                    raise ValueError("CompactPoolIndex truncated in mixed rid tag")
                tag = mv[pos]
                pos += 1
                if tag == 0:
                    rid_m: int | str
                    rid_m, pos = _read_str(pos)
                elif tag == 1:
                    if pos + 8 > total_len:
                        raise ValueError("CompactPoolIndex truncated in mixed int64 rid")
                    (rid_m,) = _I64_STRUCT.unpack_from(mv, pos)
                    pos += 8
                else:
                    raise ValueError(f"Unknown mixed rid tag: {tag}")
                if rid_m in obj._rid_to_slot:
                    raise ValueError(f"Duplicate active rid in binary image: {rid_m!r}")
                obj._rid_to_slot[rid_m] = i
                obj._slot_to_rid[i] = rid_m

        if pos != total_len:
            raise ValueError(f"CompactPoolIndex trailing bytes: consumed={pos}, total={total_len}")
        try:
            obj.assert_invariants()
        except AssertionError as exc:
            raise ValueError(f"CompactPoolIndex failed conservation check on load: {exc}") from exc
        return obj


@dataclass(frozen=True)
class BootstrapRecord:
    """Registered L3 bootstrap/scaffolding organ (or protected K_min anchor)."""

    organ_id: str
    bits: int
    role: str
    c_rent: Fraction = Fraction(1)
    b_evict: Fraction = Fraction(1, 2)
    protected_kernel: bool = False
    dependents: tuple[str, ...] = ()
    chunk_ids: tuple[str, ...] = ()
    retired: bool = False

    def __post_init__(self) -> None:
        bits_i = int(self.bits)
        if bits_i < 0:
            raise ValueError(f"BootstrapRecord '{self.organ_id}' bits must be >= 0, got {bits_i}")
        cr = _F(self.c_rent)
        be = _F(self.b_evict)
        if cr < 0 or be < 0:
            raise ValueError(f"BootstrapRecord '{self.organ_id}' requires c_rent >= 0 and b_evict >= 0")
        object.__setattr__(self, "bits", bits_i)
        object.__setattr__(self, "c_rent", cr)
        object.__setattr__(self, "b_evict", be)
        object.__setattr__(self, "protected_kernel", bool(self.protected_kernel))
        object.__setattr__(self, "dependents", tuple(dict.fromkeys(str(d) for d in self.dependents)))
        object.__setattr__(self, "chunk_ids", tuple(str(c) for c in self.chunk_ids))
        object.__setattr__(self, "retired", bool(self.retired))


class BootstrapApoptosisManager:
    """L3 Bootstrap/Scaffolding Organ Lifecycle & Automatic Axiom-III Apoptosis Manager.

    Integrates directly with:
      - `ImmutableKernel` (`FlatBitPool`, synchronous `D_out` commits, `C29` protection)
      - `CompactPoolIndex` (O(1) packed integer-array bit accounting synchronized with `FlatBitPool`)
      - `UnifiedLyapunovLedger` (C42) and `OrganDAGLedger` (C46) when supplied.
    """

    def __init__(
        self,
        kernel: ImmutableKernel,
        pool_index: CompactPoolIndex | None = None,
        lyapunov_ledger: UnifiedLyapunovLedger | None = None,
        dag_ledger: OrganDAGLedger | None = None,
    ) -> None:
        self.kernel = kernel
        self.lyapunov_ledger = lyapunov_ledger
        self.dag_ledger = dag_ledger
        if pool_index is None:
            self.pool_index = CompactPoolIndex(capacity_bits=kernel.capacity_bits)
            self.sync_with_kernel()
        else:
            if pool_index.capacity_bits != kernel.capacity_bits:
                raise ValueError(
                    f"CompactPoolIndex capacity ({pool_index.capacity_bits}) != kernel capacity ({kernel.capacity_bits})"
                )
            self.pool_index = pool_index
        self._records: dict[str, BootstrapRecord] = {}
        self._grown_chunks: dict[str, tuple[str, ...]] = {}
        self._last_eval: dict[str, dict] = {}
        self._migrated_from: dict[str, set[str]] = {}
        self.migrations: list[dict] = []
        self.apoptosis_log: list[dict] = []
        self.history: list[dict] = []

    def sync_with_kernel(self) -> dict:
        """Reconciles CompactPoolIndex with ImmutableKernel.pool so used_bits match identically."""
        pool_recs = self.kernel.pool.records
        evicted = 0
        added = 0
        for rid in list(self.pool_index._rid_to_slot.keys()):
            if rid not in pool_recs:
                self.pool_index.evict(rid)
                evicted += 1
        for rid, rec in pool_recs.items():
            if rid not in self.pool_index:
                fl = (FLAG_FROZEN if rec.frozen else 0) | (FLAG_TOPOLOGY if rec.tier == "topology" else 0)
                self.pool_index.add(rid=rid, bit_len=int(rec.bits), flags=fl, is_bootstrap=False)
                added += 1
        self.pool_index.assert_invariants()
        self.kernel.assert_intact()
        assert self.pool_index.used_bits == self.kernel.used_bits
        return {"added": added, "evicted": evicted, "used_bits": self.pool_index.used_bits}

    def _partition_chunks(self, organ_id: str, bits: int) -> list[tuple[str, int]]:
        if bits == 0:
            return []
        d_out = self.kernel.outlet_bits
        if d_out <= 0:
            raise ValueError("ImmutableKernel outlet_bits must be > 0 for chunked retirement")
        chunks: list[tuple[str, int]] = []
        rem = bits
        idx = 0
        while rem > 0:
            cb = min(rem, d_out)
            chunks.append((f"{organ_id}::chunk_{idx}", cb))
            rem -= cb
            idx += 1
        return chunks

    def register_protected_kernel_component(
        self,
        organ_id: str,
        role: str = "immutable_kernel",
        bits: int = 0,
    ) -> dict:
        """Registers an ImmutableKernel component (K_port/K_ledg/K_ref) as permanently non-apoptosable."""
        return self.seed_bootstrap_organ(
            organ_id=organ_id,
            bits=bits,
            role=role,
            c_rent=Fraction(0),
            b_evict=Fraction(0),
            protected_kernel=True,
            dependents=(),
            tier="topology",
        )

    def register_grown_organ(
        self,
        organ_id: str,
        bits: int,
        *,
        role: str = "frozen_int4_organ",
        frozen: bool = True,
        tier: str = "topology",
    ) -> dict:
        """Bills a newly grown (non-bootstrap) organ in both FlatBitPool and CompactPoolIndex."""
        bits_i = int(bits)
        if bits_i <= 0:
            return {"admitted": False, "status": "INVALID_BITS", "organ_id": organ_id}
        if organ_id in self._grown_chunks or organ_id in self._records:
            return {"admitted": False, "status": "DUPLICATE_ORGAN", "organ_id": organ_id}
        if self.kernel.used_bits + bits_i > self.kernel.capacity_bits:
            return {
                "admitted": False,
                "status": "CAPACITY_BLOCKED",
                "reason": "capacity_exceeded",
                "organ_id": organ_id,
                "requested_bits": bits_i,
                "free_bits": self.kernel.free_bits,
            }
        chunks = self._partition_chunks(organ_id, bits_i)
        recs = [FlowRecord(rid=cid, bits=cb, tier=tier, frozen=bool(frozen)) for cid, cb in chunks]
        ok, why = self.kernel.commit_records(add_records=recs)
        if not ok:
            return {"admitted": False, "status": "COMMIT_REJECTED", "reason": why, "organ_id": organ_id}
        fl = (FLAG_FROZEN if frozen else 0) | (FLAG_TOPOLOGY if tier == "topology" else 0)
        for cid, cb in chunks:
            self.pool_index.add(rid=cid, bit_len=cb, flags=fl, is_bootstrap=False)
        self.pool_index.assert_invariants()
        self.kernel.assert_intact()
        self._grown_chunks[organ_id] = tuple(cid for cid, _ in chunks)
        evt = {
            "event": "register_grown_organ",
            "organ_id": organ_id,
            "role": role,
            "bits": bits_i,
            "chunks": self._grown_chunks[organ_id],
            "used_bits": self.kernel.used_bits,
        }
        self.history.append(evt)
        return {"admitted": True, "status": "ADMITTED", **evt}

    def seed_bootstrap_organ(
        self,
        organ_id: str,
        bits: int,
        role: str = "starter_reflex",
        c_rent: int | float | Fraction | None = None,
        b_evict: int | float | Fraction | None = None,
        protected_kernel: bool = False,
        dependents: Sequence[str] = (),
        tier: str = "topology",
    ) -> dict:
        """Stage 1: Admit an L3 bootstrap/scaffolding organ strictly billed inside FlatBitPool."""
        oid = str(organ_id)
        if oid in PROTECTED_KERNEL_IDS and not protected_kernel:
            return {
                "admitted": False,
                "status": "BLOCKED_IMMUTABLE_KERNEL",
                "reason": "cannot_register_reserved_kmin_unprotected",
                "organ_id": oid,
            }
        is_prot = bool(protected_kernel) or (oid in PROTECTED_KERNEL_IDS)
        existing = self._records.get(oid)
        if existing is not None and not existing.retired:
            return {"admitted": False, "status": "DUPLICATE_ORGAN", "organ_id": oid}

        bits_i = int(bits)
        if bits_i < 0 or (bits_i == 0 and not is_prot):
            return {"admitted": False, "status": "INVALID_BITS", "organ_id": oid, "requested_bits": bits_i}

        if c_rent is None:
            cr = self.lyapunov_ledger.prices.c_rent if self.lyapunov_ledger is not None else _F(self.kernel.ledger_j.c)
        else:
            cr = _F(c_rent)
        if b_evict is None:
            be = self.lyapunov_ledger.prices.b_evict if self.lyapunov_ledger is not None else _F(self.kernel.ledger_j.b_act)
        else:
            be = _F(b_evict)

        if self.kernel.used_bits + bits_i > self.kernel.capacity_bits or self.pool_index.used_bits + bits_i > self.pool_index.capacity_bits:
            return {
                "admitted": False,
                "status": "CAPACITY_BLOCKED",
                "reason": "capacity_exceeded",
                "organ_id": oid,
                "requested_bits": bits_i,
                "free_bits": self.kernel.free_bits,
                "capacity_bits": self.kernel.capacity_bits,
            }

        if bits_i > 0:
            if not is_prot and self.kernel.outlet_bits <= 0:
                return {"admitted": False, "status": "INVALID_OUTLET", "reason": "zero_outlet_cannot_retire", "organ_id": oid}
            chunks = (
                [(f"{oid}::chunk_0", bits_i)]
                if is_prot and self.kernel.outlet_bits <= 0
                else self._partition_chunks(oid, bits_i)
            )
            recs = [FlowRecord(rid=cid, bits=cb, tier=tier, frozen=is_prot) for cid, cb in chunks]
            ok, why = self.kernel.commit_records(add_records=recs)
            if not ok:
                return {"admitted": False, "status": "COMMIT_REJECTED", "reason": why, "organ_id": oid}
            fl = (FLAG_TOPOLOGY if tier == "topology" else 0) | (
                (FLAG_FROZEN | FLAG_PROTECTED_KERNEL) if is_prot else 0
            )
            for cid, cb in chunks:
                self.pool_index.add(rid=cid, bit_len=cb, flags=fl, is_bootstrap=(not is_prot))
            chunk_ids = tuple(cid for cid, _ in chunks)
        else:
            chunk_ids = ()

        rec = BootstrapRecord(
            organ_id=oid,
            bits=bits_i,
            role=str(role),
            c_rent=cr,
            b_evict=be,
            protected_kernel=is_prot,
            dependents=tuple(dependents),
            chunk_ids=chunk_ids,
            retired=False,
        )
        self._records[oid] = rec
        self._last_eval.pop(oid, None)
        self.pool_index.assert_invariants()
        self.kernel.assert_intact()

        evt = {
            "event": "seed_bootstrap_organ",
            "organ_id": oid,
            "bits": bits_i,
            "role": rec.role,
            "protected_kernel": is_prot,
            "chunks": chunk_ids,
            "expected_flush_ticks": (math.ceil(bits_i / self.kernel.outlet_bits) if bits_i > 0 and self.kernel.outlet_bits > 0 else 0),
            "pool_used_bits": self.kernel.used_bits,
            "index_used_bits": self.pool_index.used_bits,
        }
        self.history.append(evt)
        return {"admitted": True, "status": "SEEDED", "record": rec, **evt}

    def register_dependent(self, bootstrap_id: str, dependent_id: str) -> BootstrapRecord:
        rec = self._records.get(bootstrap_id)
        if rec is None or rec.retired:
            raise KeyError(f"Active bootstrap organ not found: {bootstrap_id!r}")
        deps = tuple(dict.fromkeys((*rec.dependents, str(dependent_id))))
        updated = BootstrapRecord(
            organ_id=rec.organ_id,
            bits=rec.bits,
            role=rec.role,
            c_rent=rec.c_rent,
            b_evict=rec.b_evict,
            protected_kernel=rec.protected_kernel,
            dependents=deps,
            chunk_ids=rec.chunk_ids,
            retired=rec.retired,
        )
        self._records[bootstrap_id] = updated
        if bootstrap_id in self._migrated_from:
            self._migrated_from[bootstrap_id].discard(str(dependent_id))
        self._last_eval.pop(bootstrap_id, None)
        return updated

    def migrate_dependent(
        self,
        bootstrap_id: str,
        dependent_id: str,
        replacement_organ_id: str,
    ) -> dict:
        """Atomically hands off a downstream dependent from bootstrap_id to replacement_organ_id."""
        rec = self._records.get(bootstrap_id)
        if rec is None or rec.retired:
            raise KeyError(f"Active bootstrap organ not found: {bootstrap_id!r}")
        dep = str(dependent_id)
        rep = str(replacement_organ_id)
        if rep == bootstrap_id:
            raise ValueError("replacement_organ_id must differ from bootstrap_id")
        new_deps = tuple(d for d in rec.dependents if d != dep)
        updated = BootstrapRecord(
            organ_id=rec.organ_id,
            bits=rec.bits,
            role=rec.role,
            c_rent=rec.c_rent,
            b_evict=rec.b_evict,
            protected_kernel=rec.protected_kernel,
            dependents=new_deps,
            chunk_ids=rec.chunk_ids,
            retired=rec.retired,
        )
        self._records[bootstrap_id] = updated
        self._migrated_from.setdefault(bootstrap_id, set()).add(dep)
        self._last_eval.pop(bootstrap_id, None)
        evt = {
            "event": "migrate_dependent",
            "bootstrap_id": bootstrap_id,
            "dependent_id": dep,
            "replacement_organ_id": rep,
            "remaining_dependents": new_deps,
        }
        self.migrations.append(evt)
        self.history.append(evt)
        return evt

    def _resolve_active_dependents(
        self,
        bootstrap_id: str,
        active_dag_dependents: Sequence[str] | set[str],
        migrated_dependents: Sequence[str] | set[str],
        active_dag_ideal: set[str] | None,
    ) -> tuple[str, ...]:
        rec = self._records.get(bootstrap_id)
        deps: set[str] = {str(d) for d in active_dag_dependents}
        if rec is not None:
            deps.update(rec.dependents)
        if self.dag_ledger is not None and bootstrap_id in self.dag_ledger.nodes:
            strict_desc = self.dag_ledger.descendants([bootstrap_id]) - {bootstrap_id}
            already_migrated = self._migrated_from.get(bootstrap_id, set())
            if active_dag_ideal is not None:
                deps.update((strict_desc & active_dag_ideal) - already_migrated)
        deps.discard(bootstrap_id)
        deps.difference_update(str(m) for m in migrated_dependents)
        return tuple(sorted(deps))

    def evaluate_apoptosis(
        self,
        bootstrap_id: str,
        incumbent_loss: int | float | Fraction,
        grown_replacement_loss: int | float | Fraction,
        w_dist: int | float | Fraction,
        t_reuse: int | float | Fraction,
        active_dag_dependents: Sequence[str] | set[str] = (),
        *,
        migrated_dependents: Sequence[str] | set[str] = (),
        active_dag_ideal: set[str] | None = None,
        lambda_t: int | float | Fraction = 0,
    ) -> dict:
        """Stage 2: C29 anti-wireheading + C14/C42 damped apoptosis law + C46 dependent guard."""
        oid = str(bootstrap_id)
        rec = self._records.get(oid)

        # Hard C29 Anti-Wireheading Guard (evaluated FIRST, unconditionally, before any math)
        if oid in PROTECTED_KERNEL_IDS or (rec is not None and rec.protected_kernel):
            res = {
                "approved": False,
                "status": "BLOCKED_IMMUTABLE_KERNEL",
                "bootstrap_id": oid,
                "reason": "c29_immutable_kernel_protected",
                "dangling_organs": 0,
            }
            self._last_eval[oid] = res
            return res

        if rec is None:
            return {
                "approved": False,
                "status": "UNKNOWN_ORGAN",
                "bootstrap_id": oid,
                "reason": "bootstrap_id_not_registered",
                "dangling_organs": 0,
            }
        if rec.retired:
            return {
                "approved": False,
                "status": "ALREADY_RETIRED",
                "bootstrap_id": oid,
                "reason": "bootstrap_already_apoptosed",
                "dangling_organs": 0,
            }

        vals = (incumbent_loss, grown_replacement_loss, w_dist, t_reuse, lambda_t)
        for v in vals:
            if isinstance(v, float) and math.isnan(v):
                res = {
                    "approved": False,
                    "status": "INVALID_PARAMETERS",
                    "bootstrap_id": oid,
                    "reason": "nan_parameter_rejected",
                    "dangling_organs": 0,
                }
                self._last_eval[oid] = res
                return res

        if float(w_dist) < 0.0 or float(t_reuse) < 0.0 or float(lambda_t) < 0.0:
            res = {
                "approved": False,
                "status": "INVALID_PARAMETERS",
                "bootstrap_id": oid,
                "reason": "negative_weight_or_horizon",
                "dangling_organs": 0,
            }
            self._last_eval[oid] = res
            return res

        unresolved_deps = self._resolve_active_dependents(
            oid, active_dag_dependents, migrated_dependents, active_dag_ideal
        )

        # Exact C14 / C42 Damped Apoptosis Law:
        # net_saving = t_reuse * w_dist * (incumbent_loss - grown_replacement_loss)
        #              + (c_rent + lambda_t - b_evict) * bits > 0
        any_inf = any(isinstance(v, float) and math.isinf(v) for v in vals)
        if any_inf:
            loss_delta_f = float(incumbent_loss) - float(grown_replacement_loss)
            if math.isnan(loss_delta_f):
                res = {
                    "approved": False,
                    "status": "INVALID_PARAMETERS",
                    "bootstrap_id": oid,
                    "reason": "indeterminate_infinite_loss_difference",
                    "dangling_organs": 0,
                }
                self._last_eval[oid] = res
                return res
            scale_f = float(t_reuse) * float(w_dist)
            perf_f = 0.0 if (scale_f == 0.0 and not math.isinf(loss_delta_f)) else scale_f * loss_delta_f
            if math.isnan(perf_f):
                res = {
                    "approved": False,
                    "status": "INVALID_PARAMETERS",
                    "bootstrap_id": oid,
                    "reason": "indeterminate_infinite_product",
                    "dangling_organs": 0,
                }
                self._last_eval[oid] = res
                return res
            rent_f = (float(rec.c_rent) + float(lambda_t)) * rec.bits
            damping_f = float(rec.b_evict) * rec.bits
            undamped_saving: Fraction | float = perf_f + rent_f
            net_saving: Fraction | float = perf_f + rent_f - damping_f
            perf_term: Fraction | float = perf_f
            rent_term: Fraction | float = rent_f
            evict_damping: Fraction | float = damping_f
        else:
            loss_delta = _F(incumbent_loss) - _F(grown_replacement_loss)
            lam_f = _F(lambda_t)
            perf_term = _F(t_reuse) * _F(w_dist) * loss_delta
            rent_term = (rec.c_rent + lam_f) * Fraction(rec.bits)
            evict_damping = rec.b_evict * Fraction(rec.bits)
            undamped_saving = perf_term + rent_term
            net_saving = perf_term + (rec.c_rent + lam_f - rec.b_evict) * Fraction(rec.bits)

        if net_saving <= 0:
            subreason = "damping_hysteresis_retained" if undamped_saving > 0 else "replacement_insufficient"
            res = {
                "approved": False,
                "status": "HOLD_BOOTSTRAP",
                "bootstrap_id": oid,
                "reason": subreason,
                "bits": rec.bits,
                "perf_term": perf_term,
                "rent_term": rent_term,
                "evict_damping": evict_damping,
                "undamped_saving": undamped_saving,
                "net_saving": net_saving,
                "active_dependents": unresolved_deps,
                "dangling_organs": 0,
            }
            self._last_eval[oid] = res
            return res

        # Hard C46 Dependency-Closed Safety Guard (0 dangling broken organs)
        if unresolved_deps:
            res = {
                "approved": False,
                "status": "BLOCKED_ACTIVE_DEPENDENTS",
                "bootstrap_id": oid,
                "reason": "c46_active_downstream_dependents",
                "bits": rec.bits,
                "perf_term": perf_term,
                "rent_term": rent_term,
                "evict_damping": evict_damping,
                "undamped_saving": undamped_saving,
                "net_saving": net_saving,
                "active_dependents": unresolved_deps,
                "dangling_organs": 0,
            }
            self._last_eval[oid] = res
            return res

        res = {
            "approved": True,
            "status": "APOPTOSIS_APPROVED",
            "bootstrap_id": oid,
            "reason": "c14_c42_damped_saving_positive_and_dep_free",
            "bits": rec.bits,
            "perf_term": perf_term,
            "rent_term": rent_term,
            "evict_damping": evict_damping,
            "undamped_saving": undamped_saving,
            "net_saving": net_saving,
            "active_dependents": (),
            "dangling_organs": 0,
            "expected_flush_ticks": (math.ceil(rec.bits / self.kernel.outlet_bits) if rec.bits > 0 else 0),
        }
        self._last_eval[oid] = res
        return res

    def execute_apoptosis(
        self,
        bootstrap_id: str,
        incumbent_loss: int | float | Fraction | None = None,
        grown_replacement_loss: int | float | Fraction | None = None,
        w_dist: int | float | Fraction = 1,
        t_reuse: int | float | Fraction = 1,
        active_dag_dependents: Sequence[str] | set[str] = (),
        *,
        replacement_organ_id: str | None = None,
        migrated_dependents: Sequence[str] | set[str] = (),
        active_dag_ideal: set[str] | None = None,
        lambda_t: int | float | Fraction = 0,
        evaluation: dict | None = None,
    ) -> dict:
        """Stage 3: Synchronous multi-tick D_out eviction freeing 100% of bits in Pool & Index."""
        oid = str(bootstrap_id)
        rec = self._records.get(oid)

        # Defense-in-depth C29 check (even against forged evaluation dicts)
        if oid in PROTECTED_KERNEL_IDS or (rec is not None and rec.protected_kernel):
            return {
                "executed": False,
                "status": "BLOCKED_IMMUTABLE_KERNEL",
                "bootstrap_id": oid,
                "freed_bits": 0,
                "flush_ticks": 0,
                "kernel_intact": self.kernel.assert_intact(),
            }
        if rec is None:
            return {
                "executed": False,
                "status": "UNKNOWN_ORGAN",
                "bootstrap_id": oid,
                "freed_bits": 0,
                "flush_ticks": 0,
                "kernel_intact": self.kernel.assert_intact(),
            }
        if rec.retired:
            return {
                "executed": False,
                "status": "ALREADY_RETIRED",
                "bootstrap_id": oid,
                "freed_bits": 0,
                "flush_ticks": 0,
                "kernel_intact": self.kernel.assert_intact(),
            }

        if incumbent_loss is not None and grown_replacement_loss is not None:
            ev = self.evaluate_apoptosis(
                bootstrap_id=oid,
                incumbent_loss=incumbent_loss,
                grown_replacement_loss=grown_replacement_loss,
                w_dist=w_dist,
                t_reuse=t_reuse,
                active_dag_dependents=active_dag_dependents,
                migrated_dependents=migrated_dependents,
                active_dag_ideal=active_dag_ideal,
                lambda_t=lambda_t,
            )
        else:
            ev = evaluation if evaluation is not None else self._last_eval.get(oid)
            if not isinstance(ev, dict) or ev.get("bootstrap_id") != oid:
                return {
                    "executed": False,
                    "status": "UNAPPROVED_APOPTOSIS",
                    "bootstrap_id": oid,
                    "freed_bits": 0,
                    "flush_ticks": 0,
                    "kernel_intact": self.kernel.assert_intact(),
                }

        if ev.get("approved") is not True or ev.get("status") != "APOPTOSIS_APPROVED":
            return {
                "executed": False,
                "status": str(ev.get("status", "UNAPPROVED_APOPTOSIS")),
                "bootstrap_id": oid,
                "freed_bits": 0,
                "flush_ticks": 0,
                "evaluation": ev,
                "kernel_intact": self.kernel.assert_intact(),
            }

        # Defense-in-depth C46 check right before synchronous eviction
        unresolved = self._resolve_active_dependents(
            oid, active_dag_dependents, migrated_dependents, active_dag_ideal
        )
        if unresolved:
            return {
                "executed": False,
                "status": "BLOCKED_ACTIVE_DEPENDENTS",
                "bootstrap_id": oid,
                "active_dependents": unresolved,
                "dangling_organs": 0,
                "freed_bits": 0,
                "flush_ticks": 0,
                "kernel_intact": self.kernel.assert_intact(),
            }

        # Build minimal synchronous <= outlet_bits flush batches (C03)
        d_out = self.kernel.outlet_bits
        batches: list[list[str]] = []
        cur_batch: list[str] = []
        cur_bits = 0
        for cid in rec.chunk_ids:
            if cid not in self.kernel.pool.records:
                raise RuntimeError(f"Bootstrap chunk missing from FlatBitPool: {cid}")
            cb = int(self.kernel.pool.records[cid].bits)
            if cb > d_out:
                raise RuntimeError(f"Bootstrap chunk {cid} ({cb}b) exceeds outlet_bits ({d_out}b)")
            if cur_batch and cur_bits + cb > d_out:
                batches.append(cur_batch)
                cur_batch = [cid]
                cur_bits = cb
            else:
                cur_batch.append(cid)
                cur_bits += cb
        if cur_batch:
            batches.append(cur_batch)

        pool_used_before = self.kernel.used_bits
        index_used_before = self.pool_index.used_bits
        freed_index_bits = 0
        tick_trace: list[dict] = []

        for batch in batches:
            batch_bits = sum(int(self.kernel.pool.records[cid].bits) for cid in batch)
            ok, why = self.kernel.commit_records(evict_ids=batch)
            if not ok:
                raise RuntimeError(f"Synchronous C03 apoptosis flush failed ({why}) for {oid}: {batch}")
            for cid in batch:
                freed_index_bits += self.pool_index.evict(cid)
            assert self.pool_index.assert_invariants() is True
            assert self.kernel.assert_intact() is True
            tick_trace.append(
                {
                    "tick": self.kernel.pool.tick,
                    "evicted_chunks": tuple(batch),
                    "evicted_bits": batch_bits,
                    "pool_used_bits": self.kernel.used_bits,
                    "index_used_bits": self.pool_index.used_bits,
                }
            )

        freed_pool_bits = pool_used_before - self.kernel.used_bits
        assert freed_pool_bits == rec.bits, f"Pool bit recovery mismatch: {freed_pool_bits} != {rec.bits}"
        assert freed_index_bits == rec.bits, f"Index bit recovery mismatch: {freed_index_bits} != {rec.bits}"
        assert index_used_before - self.pool_index.used_bits == rec.bits
        assert self.kernel.assert_intact() is True

        retired_rec = BootstrapRecord(
            organ_id=rec.organ_id,
            bits=rec.bits,
            role=rec.role,
            c_rent=rec.c_rent,
            b_evict=rec.b_evict,
            protected_kernel=False,
            dependents=(),
            chunk_ids=rec.chunk_ids,
            retired=True,
        )
        self._records[oid] = retired_rec
        self._last_eval.pop(oid, None)

        evt = {
            "executed": True,
            "status": "APOPTOSIS_EXECUTED",
            "bootstrap_id": oid,
            "replacement_organ_id": replacement_organ_id,
            "freed_bits": freed_pool_bits,
            "freed_index_bits": freed_index_bits,
            "expected_bits": rec.bits,
            "recovered_fraction": 1.0,
            "flush_ticks": len(tick_trace),
            "expected_flush_ticks": (math.ceil(rec.bits / d_out) if rec.bits > 0 else 0),
            "tick_trace": tick_trace,
            "pool_used_bits_after": self.kernel.used_bits,
            "index_used_bits_after": self.pool_index.used_bits,
            "overflow_attempts": self.kernel.overflow_attempts,
            "kernel_intact": True,
            "dangling_organs": 0,
            "evaluation": ev,
        }
        self.apoptosis_log.append(evt)
        self.history.append({"event": "execute_apoptosis", **evt})
        return evt

    def get_record(self, organ_id: str) -> BootstrapRecord | None:
        return self._records.get(str(organ_id))

    def active_bootstrap_ids(self) -> tuple[str, ...]:
        return tuple(
            oid for oid, rec in self._records.items() if (not rec.retired and not rec.protected_kernel)
        )

    def active_bootstrap_bits(self) -> int:
        return sum(
            rec.bits for rec in self._records.values() if (not rec.retired and not rec.protected_kernel)
        )

    def summary(self) -> dict:
        return {
            "pool_used_bits": self.kernel.used_bits,
            "index_used_bits": self.pool_index.used_bits,
            "capacity_bits": self.kernel.capacity_bits,
            "outlet_bits": self.kernel.outlet_bits,
            "active_bootstrap_ids": self.active_bootstrap_ids(),
            "active_bootstrap_bits": self.active_bootstrap_bits(),
            "apoptosis_count": len(self.apoptosis_log),
            "migration_count": len(self.migrations),
            "overflow_attempts": self.kernel.overflow_attempts,
            "kernel_intact": self.kernel.assert_intact(),
        }


__all__ = [
    "BootstrapApoptosisManager",
    "BootstrapRecord",
    "CompactPoolIndex",
    "FLAG_ACTIVE",
    "FLAG_FROZEN",
    "FLAG_PROTECTED_KERNEL",
    "FLAG_TOPOLOGY",
    "PROTECTED_KERNEL_IDS",
]
