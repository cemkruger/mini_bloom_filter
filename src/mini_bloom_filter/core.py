"""Core Bloom filter implementation.

This module implements a classic Bloom filter: a bit array plus a fixed
number of independent hash functions.  Insertions set bits; membership
queries report "definitely not present" or "possibly present".  The false
positive rate is tunable via the expected capacity and the target error
rate.

The hash functions are derived from a single 128-bit hash (MD5) by taking
successive 32-bit chunks and mixing them with the index.  This avoids
pulling in a third-party hash library while still giving the independence
that the Bloom filter analysis assumes.  MD5 is used here purely as a
fast, well-distributed bit mixer, not for any security property.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Iterator

__all__ = ["BloomFilter"]


class BloomFilter:
    """A Bloom filter with a tunable false positive rate.

    Parameters
    ----------
    expected_items:
        The number of items you expect to insert.  This is used to size the
        underlying bit array.  It must be a positive integer.
    false_positive_rate:
        The desired false positive rate, strictly between 0 and 1.
        Smaller values use more memory.

    The filter is mutable: ``add`` inserts an item, ``__contains__`` and
    ``contains`` test membership.  ``union`` and ``intersection`` combine
    two filters that share the same parameters.
    """

    __slots__ = ("_bit_count", "_hash_count", "_bits", "_expected_items", "_false_positive_rate")

    def __init__(self, expected_items: int, false_positive_rate: float) -> None:
        if not isinstance(expected_items, int) or isinstance(expected_items, bool):
            raise TypeError("expected_items must be an int")
        if expected_items <= 0:
            raise ValueError("expected_items must be positive")
        if not isinstance(false_positive_rate, (int, float)) or isinstance(false_positive_rate, bool):
            raise TypeError("false_positive_rate must be a number")
        if not (0.0 < false_positive_rate < 1.0):
            raise ValueError("false_positive_rate must be strictly between 0 and 1")

        self._expected_items = expected_items
        self._false_positive_rate = float(false_positive_rate)

        # Standard Bloom filter sizing formulas.  ``m`` is the number of
        # bits, ``k`` is the number of hash functions.  We round m up to a
        # whole byte so the bit array is a bytearray.
        m = -(expected_items * math.log(false_positive_rate)) / (math.log(2) ** 2)
        k = max(1, int(round((m / expected_items) * math.log(2))))
        self._bit_count = max(1, int(math.ceil(m)))
        self._hash_count = k
        self._bits = bytearray((self._bit_count + 7) // 8)

    # ------------------------------------------------------------------
    # introspective helpers
    # ------------------------------------------------------------------
    @property
    def expected_items(self) -> int:
        """The capacity the filter was sized for."""
        return self._expected_items

    @property
    def false_positive_rate(self) -> float:
        """The target false positive rate the filter was sized for."""
        return self._false_positive_rate

    @property
    def bit_count(self) -> int:
        """Number of bits in the underlying array."""
        return self._bit_count

    @property
    def hash_count(self) -> int:
        """Number of hash functions used per item."""
        return self._hash_count

    # ------------------------------------------------------------------
    # hashing
    # ------------------------------------------------------------------
    def _hashes(self, item: bytes) -> Iterator[int]:
        """Yield ``hash_count`` bit positions for ``item``.

        We take the 128-bit MD5 digest and slice it into four 32-bit words.
        Each of the k positions is derived from one of those words plus a
        small index-dependent constant, which is the standard Kirsch-Mitzenmacher
        construction (double hashing) with four base hashes instead of two.
        """
        digest = hashlib.md5(item).digest()
        h1 = int.from_bytes(digest[0:4], "little")
        h2 = int.from_bytes(digest[4:8], "little")
        h3 = int.from_bytes(digest[8:12], "little")
        h4 = int.from_bytes(digest[12:16], "little")
        bases = (h1, h2, h3, h4)
        for i in range(self._hash_count):
            base = bases[i % 4]
            mixed = (base + i * 0x9E3779B1) & 0xFFFFFFFF
            yield mixed % self._bit_count

    # ------------------------------------------------------------------
    # mutation
    # ------------------------------------------------------------------
    def add(self, item: object) -> None:
        """Insert ``item`` into the filter.

        ``item`` is converted to bytes.  ``str`` is encoded as UTF-8;
        ``bytes`` and ``bytearray`` are used directly; anything else is
        converted with ``repr`` and encoded as UTF-8.  This makes the
        filter usable with arbitrary hashable-ish Python objects while
        keeping the hashing deterministic.
        """
        data = self._coerce(item)
        for bit in self._hashes(data):
            self._bits[bit // 8] |= 1 << (bit % 8)

    def add_all(self, items: Iterable[object]) -> None:
        """Insert every item from ``items``."""
        for item in items:
            self.add(item)

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------
    def contains(self, item: object) -> bool:
        """Return True if ``item`` may be in the set, False if it is not."""
        data = self._coerce(item)
        for bit in self._hashes(data):
            if not (self._bits[bit // 8] & (1 << (bit % 8))):
                return False
        return True

    def __contains__(self, item: object) -> bool:
        return self.contains(item)

    def __len__(self) -> int:
        """Return the number of bits set.  Not the number of items added."""
        return sum(bin(byte).count("1") for byte in self._bits)

    # ------------------------------------------------------------------
    # set operations
    # ------------------------------------------------------------------
    def union(self, other: "BloomFilter") -> "BloomFilter":
        """Return a new filter containing everything in ``self`` or ``other``.

        Both filters must have been created with the same ``expected_items``
        and ``false_positive_rate``; otherwise the result would silently
        have a different false positive rate than either input.
        """
        self._check_compatible(other)
        result = BloomFilter(self._expected_items, self._false_positive_rate)
        result._bits = bytearray(a | b for a, b in zip(self._bits, other._bits))
        return result

    def intersection(self, other: "BloomFilter") -> "BloomFilter":
        """Return a new filter containing everything in both ``self`` and ``other``.

        The same compatibility rule as ``union`` applies.  Note that the
        intersection of two Bloom filters can have a *lower* false positive
        rate than either input, which is fine.
        """
        self._check_compatible(other)
        result = BloomFilter(self._expected_items, self._false_positive_rate)
        result._bits = bytearray(a & b for a, b in zip(self._bits, other._bits))
        return result

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _check_compatible(self, other: "BloomFilter") -> None:
        if not isinstance(other, BloomFilter):
            raise TypeError("other must be a BloomFilter")
        if (
            self._bit_count != other._bit_count
            or self._hash_count != other._hash_count
            or self._expected_items != other._expected_items
        ):
            raise ValueError("filters must share the same parameters")

    @staticmethod
    def _coerce(item: object) -> bytes:
        if isinstance(item, bytes):
            return item
        if isinstance(item, bytearray):
            return bytes(item)
        if isinstance(item, str):
            return item.encode("utf-8")
        return repr(item).encode("utf-8")

    def __repr__(self) -> str:
        return (
            f"BloomFilter(expected_items={self._expected_items!r}, "
            f"false_positive_rate={self._false_positive_rate!r}, "
            f"bits={self._bit_count}, hashes={self._hash_count})"
        )
