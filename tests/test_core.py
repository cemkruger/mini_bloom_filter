import math
import unittest

from mini_bloom_filter import BloomFilter


class TestConstruction(unittest.TestCase):
    def test_rejects_non_positive_capacity(self):
        with self.assertRaises(ValueError):
            BloomFilter(0, 0.01)
        with self.assertRaises(ValueError):
            BloomFilter(-5, 0.01)

    def test_rejects_out_of_range_rate(self):
        with self.assertRaises(ValueError):
            BloomFilter(100, 0.0)
        with self.assertRaises(ValueError):
            BloomFilter(100, 1.0)
        with self.assertRaises(ValueError):
            BloomFilter(100, 1.5)

    def test_rejects_bad_types(self):
        with self.assertRaises(TypeError):
            BloomFilter(10.5, 0.01)
        with self.assertRaises(TypeError):
            BloomFilter(True, 0.01)
        with self.assertRaises(TypeError):
            BloomFilter(100, "0.01")

    def test_sizing_is_reasonable(self):
        bf = BloomFilter(1000, 0.01)
        self.assertEqual(bf.expected_items, 1000)
        self.assertAlmostEqual(bf.false_positive_rate, 0.01)
        # k = -log2(p) ~= 6.64 -> 7
        self.assertEqual(bf.hash_count, 7)
        # m = -n ln p / (ln 2)^2 ~= 9585 bits
        self.assertGreaterEqual(bf.bit_count, 9000)
        self.assertLessEqual(bf.bit_count, 10000)

    def test_higher_capacity_uses_more_bits(self):
        small = BloomFilter(100, 0.01)
        large = BloomFilter(10000, 0.01)
        self.assertGreater(large.bit_count, small.bit_count)

    def test_lower_rate_uses_more_bits(self):
        loose = BloomFilter(1000, 0.1)
        tight = BloomFilter(1000, 0.001)
        self.assertGreater(tight.bit_count, loose.bit_count)


class TestMembership(unittest.TestCase):
    def test_no_false_negatives(self):
        bf = BloomFilter(500, 0.01)
        items = [f"item-{i}" for i in range(500)]
        for item in items:
            bf.add(item)
        for item in items:
            self.assertIn(item, bf)

    def test_empty_filter_contains_nothing(self):
        bf = BloomFilter(100, 0.01)
        for i in range(100):
            self.assertNotIn(f"absent-{i}", bf)

    def test_str_and_bytes_are_consistent(self):
        bf = BloomFilter(100, 0.01)
        bf.add("hello")
        self.assertIn("hello", bf)
        self.assertIn(b"hello", bf)
        self.assertIn(bytearray(b"hello"), bf)

    def test_add_all(self):
        bf = BloomFilter(100, 0.01)
        bf.add_all(["a", "b", "c"])
        self.assertIn("a", bf)
        self.assertIn("b", bf)
        self.assertIn("c", bf)

    def test_len_counts_set_bits(self):
        bf = BloomFilter(100, 0.01)
        self.assertEqual(len(bf), 0)
        bf.add("x")
        self.assertGreater(len(bf), 0)
        # Adding the same item again must not change the set bits.
        before = len(bf)
        bf.add("x")
        self.assertEqual(len(bf), before)

    def test_false_positive_rate_is_bounded(self):
        # This is a statistical check, but with a fixed seed and a fixed
        # input set it is deterministic.  We only assert a generous upper
        # bound so the test cannot flake on different Python builds.
        bf = BloomFilter(200, 0.05)
        for i in range(200):
            bf.add(f"present-{i}")
        false_positives = 0
        trials = 2000
        for i in range(trials):
            if f"absent-{i}" in bf:
                false_positives += 1
        rate = false_positives / trials
        self.assertLess(rate, 0.15)


class TestSetOperations(unittest.TestCase):
    def test_union(self):
        a = BloomFilter(100, 0.01)
        b = BloomFilter(100, 0.01)
        a.add("alpha")
        b.add("beta")
        u = a.union(b)
        self.assertIn("alpha", u)
        self.assertIn("beta", u)

    def test_intersection(self):
        a = BloomFilter(100, 0.01)
        b = BloomFilter(100, 0.01)
        a.add_all(["shared", "only-a"])
        b.add_all(["shared", "only-b"])
        i = a.intersection(b)
        self.assertIn("shared", i)

    def test_union_rejects_incompatible(self):
        a = BloomFilter(100, 0.01)
        b = BloomFilter(200, 0.01)
        with self.assertRaises(ValueError):
            a.union(b)

    def test_intersection_rejects_incompatible(self):
        a = BloomFilter(100, 0.01)
        b = BloomFilter(100, 0.05)
        with self.assertRaises(ValueError):
            a.intersection(b)

    def test_set_ops_reject_non_filter(self):
        a = BloomFilter(100, 0.01)
        with self.assertRaises(TypeError):
            a.union("not a filter")


class TestRepr(unittest.TestCase):
    def test_repr_mentions_parameters(self):
        bf = BloomFilter(50, 0.02)
        text = repr(bf)
        self.assertIn("BloomFilter", text)
        self.assertIn("expected_items=50", text)
        self.assertIn("hashes=", text)


if __name__ == "__main__":
    unittest.main()
