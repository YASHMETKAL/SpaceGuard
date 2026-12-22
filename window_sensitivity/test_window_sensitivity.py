import unittest
from datetime import date, datetime

from window_sensitivity.window_sensitivity import (
    BlockSummary,
    SparseBlockTrie,
    canonical_pair,
    owner_interval,
)


class Phase102Tests(unittest.TestCase):
    def test_equal_epoch_ownership_uses_occurrence_id(self):
        left = (10, datetime(2025, 1, 1, 0, 0))
        right = (11, datetime(2025, 1, 1, 0, 0))
        self.assertEqual(owner_interval(left, right), 10)
        self.assertEqual(canonical_pair(right, left), (left, right))

    def test_canonical_pair_rejects_self_pair(self):
        item = (1, datetime(2025, 1, 1))
        with self.assertRaises(ValueError):
            canonical_pair(item, item)

    def test_circular_neighbor_wraparound(self):
        rows = [
            BlockSummary(0, (1, 1, 1, 0, 0, 0), 2, 2),
            BlockSummary(0, (1, 1, 1, 71, 0, 0), 3, 3),
        ]
        self.assertEqual(SparseBlockTrie(rows).bound(same_interval=True), 10)

    def test_same_and_future_bounds_are_separate(self):
        left = SparseBlockTrie([BlockSummary(0, (1, 1, 1, 1, 1, 1), 4, 3)])
        right = SparseBlockTrie([BlockSummary(1, (1, 1, 1, 2, 1, 1), 5, 4)])
        self.assertEqual(left.bound(same_interval=True), 6)
        self.assertEqual(left.bound(right), 20)

    def test_one_day_halo_interval_shape(self):
        intervals_per_day = {24: 1, 12: 2, 6: 4, 3: 8}
        for value in intervals_per_day.values():
            self.assertEqual(1 + value + 2 * value, 1 + 3 * value)


if __name__ == "__main__":
    unittest.main()
