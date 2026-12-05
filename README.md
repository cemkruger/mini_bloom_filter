# mini_bloom_filter

A space-efficient set membership test with a tunable false positive rate.

## Usage

```python
from mini_bloom_filter import BloomFilter

# Size the filter for 10,000 items with a 1% false positive rate.
bf = BloomFilter(expected_items=10_000, false_positive_rate=0.01)

bf.add("alice")
bf.add(b"bob")

assert "alice" in bf          # True: definitely added
assert b"bob" in bf           # True: bytes and str hash the same way
assert "carol" not in bf      # Probably True: no false positive here

# Combine filters that share the same parameters.
other = BloomFilter(10_000, 0.01)
other.add("dave")
merged = bf.union(other)
assert "dave" in merged
```

## Why this exists

A Bloom filter answers "is this item in the set?" using a fixed amount of
memory that is much smaller than storing the items themselves.  The trade-off
is that it can report a false positive: an item that was never added may still
look present.  It never reports a false negative.  This library makes that
trade-off explicit by requiring both the expected capacity and the target false
positive rate at construction time, so the memory cost is predictable up front.

The filter is not safe to use across processes or to serialize without care:
the hash function is fixed, but the bit array layout is an implementation
detail.  Use it as an in-memory membership cache in front of a slower store.

## API

- `BloomFilter(expected_items: int, false_positive_rate: float)`
- `.add(item) -> None`
- `.add_all(items) -> None`
- `.contains(item) -> bool`
- `item in bf`
- `len(bf)` returns the number of set bits, not the number of items added
- `.union(other) -> BloomFilter`
- `.intersection(other) -> BloomFilter`
- `.expected_items`, `.false_positive_rate`, `.bit_count`, `.hash_count`

`item` may be `str` (encoded as UTF-8), `bytes`, `bytearray`, or any other
object (converted with `repr` and encoded as UTF-8).  `union` and
`intersection` require both filters to share the same `expected_items` and
`false_positive_rate`; otherwise they raise `ValueError`.

## The awkward edge

The false positive rate is a target, not a guarantee.  It holds only while the
number of distinct inserted items stays near `expected_items`.  Insert more and
the rate rises; that is inherent to Bloom filters, not a bug in this library.

The sizing formulas also mean that very small capacities with very small rates
produce a filter with many hash functions, which costs CPU per lookup.  If you
need a hard memory bound, check `bit_count` after construction.
