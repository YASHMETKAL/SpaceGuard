"""Synthetic-only ownership, boundary, circular-neighbor and trie tests."""
from __future__ import annotations

import itertools
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from windowed_preflight import SparseBlockTrie
from ownership_aware_preflight.ownership_semantics import (
    OwnedBlockTrie,
    canonical_occurrence_pair,
    owner_date,
    within_epoch_window,
)


class OwnershipSemanticsTests(unittest.TestCase):
    def test_exact_one_day_and_window_boundary(self) -> None:
        earlier = datetime(2025, 6, 1, 23, 59, 59)
        exact_limit = earlier + timedelta(days=1)
        beyond = exact_limit + timedelta(microseconds=1)
        self.assertTrue(within_epoch_window(earlier, exact_limit))
        self.assertFalse(within_epoch_window(earlier, beyond))
        self.assertEqual(owner_date(earlier, "z", exact_limit, "a").isoformat(), "2025-06-01")
        self.assertEqual(owner_date(exact_limit, "a", earlier, "z").isoformat(), "2025-06-01")

    def test_equal_epochs_use_stable_occurrence_id(self) -> None:
        epoch = datetime(2025, 10, 6, 12, 0)
        self.assertEqual(owner_date(epoch, "occ-001", epoch, "occ-002"), epoch.date())
        self.assertEqual(owner_date(epoch, "occ-002", epoch, "occ-001"), epoch.date())
        self.assertEqual(canonical_occurrence_pair("occ-002", "occ-001"), ("occ-001", "occ-002"))
        with self.assertRaises(ValueError):
            canonical_occurrence_pair("same", "same")

    def test_circular_block_neighbors_wrap(self) -> None:
        self.assertIn(0, SparseBlockTrie.neighbor_values(4, 71))
        self.assertIn(71, SparseBlockTrie.neighbor_values(4, 0))
        self.assertIn(0, SparseBlockTrie.neighbor_values(5, 71))
        self.assertIn(35, SparseBlockTrie.neighbor_values(6, 0))
        self.assertIn(0, SparseBlockTrie.neighbor_values(6, 35))

    def test_canonical_identity_has_one_owner_across_window_boundaries(self) -> None:
        rows = [
            ("a", datetime(2025, 6, 1, 23, 59, 59)),
            ("b", datetime(2025, 6, 2, 0, 0, 0)),
            ("c", datetime(2025, 6, 2, 23, 59, 59)),
            ("d", datetime(2025, 6, 3, 23, 59, 59)),
            ("e", datetime(2025, 6, 2, 0, 0, 0)),
        ]
        assignments: dict[tuple[str, str], list[str]] = {}
        for (id_a, epoch_a), (id_b, epoch_b) in itertools.combinations(rows, 2):
            if within_epoch_window(epoch_a, epoch_b):
                pair_id = canonical_occurrence_pair(id_a, id_b)
                assignments.setdefault(pair_id, []).append(owner_date(epoch_a, id_a, epoch_b, id_b).isoformat())
        self.assertTrue(assignments)
        self.assertTrue(all(len(owners) == 1 for owners in assignments.values()))
        self.assertEqual(assignments[("b", "e")], ["2025-06-02"])
        self.assertTrue(all(len(set(assignments)) == len(assignments) for _ in [0]))

    def test_aggregated_within_and_cross_date_combinations(self) -> None:
        key_a = (10, 1, 1, 1, 71, 71, 35)
        key_b = (10, 1, 1, 1, 0, 0, 0)
        core = OwnedBlockTrie()
        core.insert(key_a, 3, 2)
        core.insert(key_b, 2, 2)
        same = core.compatible_pair_bound(core, same_endpoint_date=True)
        # The two angular keys wrap into each other's neighboring bins.
        self.assertEqual(same["compatible_block_group_combinations"], 3)
        self.assertEqual(same["observation_pair_upper_bound"], 3 + 6 + 1)

        following = OwnedBlockTrie()
        following.insert(key_b, 4, 3)
        cross = core.compatible_pair_bound(following, same_endpoint_date=False)
        self.assertEqual(cross["compatible_block_group_combinations"], 2)
        self.assertEqual(cross["observation_pair_upper_bound"], 3 * 4 + 2 * 4)


if __name__ == "__main__":
    unittest.main()
