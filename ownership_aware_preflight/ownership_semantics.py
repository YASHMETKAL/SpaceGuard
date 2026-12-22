"""Deterministic pair ownership and aggregated block-frequency bounds.

No observation-pair rows are constructed here. Production use receives only
aggregated block frequencies from Spark.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from windowed_preflight import SparseBlockTrie


@dataclass
class TrieNode:
    observations: int = 0
    object_incidence: int = 0
    children: dict[int, "TrieNode"] = field(default_factory=dict)


class OwnedBlockTrie:
    """Sparse trie over one endpoint-date's occupied seven-feature block keys."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self.group_count = 0

    def insert(self, key: tuple[int, ...], observations: int, object_incidence: int) -> None:
        if len(key) != 7 or observations < 1 or object_incidence < 1:
            raise ValueError("Expected a seven-dimensional occupied block and positive counts")
        node = self.root
        node.observations += observations
        node.object_incidence += object_incidence
        for value in key:
            node = node.children.setdefault(value, TrieNode())
            node.observations += observations
            node.object_incidence += object_incidence
        self.group_count += 1

    def compatible_pair_bound(self, other: "OwnedBlockTrie", same_endpoint_date: bool) -> dict[str, int]:
        """Count compatible occupied block-group combinations and frequency products.

        For the same endpoint date, a block group pairs with itself by n-choose-2
        and distinct groups use canonical block-key order. Across dates, endpoint
        roles distinguish the sides, so every left/right group combination is
        counted once and equal block keys use a cross-product.
        """
        result = {"compatible_block_group_combinations": 0, "observation_pair_upper_bound": 0, "object_pair_incidence_upper_bound": 0}
        visited = 0

        def walk(left: TrieNode, right: TrieNode, depth: int, same_prefix: bool) -> None:
            nonlocal visited
            for left_bin, left_child in left.children.items():
                for right_bin in SparseBlockTrie.neighbor_values(depth, left_bin):
                    right_child = right.children.get(right_bin)
                    if right_child is None or (same_prefix and right_bin < left_bin):
                        continue
                    child_same = same_prefix and left_bin == right_bin
                    next_depth = depth + 1
                    if next_depth == 7:
                        result["compatible_block_group_combinations"] += 1
                        if same_endpoint_date and child_same:
                            obs_pairs = left_child.observations * (left_child.observations - 1) // 2
                            object_pairs = left_child.object_incidence * (left_child.object_incidence - 1) // 2
                        else:
                            obs_pairs = left_child.observations * right_child.observations
                            object_pairs = left_child.object_incidence * right_child.object_incidence
                        result["observation_pair_upper_bound"] += obs_pairs
                        result["object_pair_incidence_upper_bound"] += object_pairs
                    else:
                        walk(left_child, right_child, next_depth, child_same)
                    visited += 1

        walk(self.root, other.root, 0, same_endpoint_date)
        result["occupied_left_block_groups"] = self.group_count
        result["occupied_right_block_groups"] = other.group_count
        return result


def owner_date(epoch_a: datetime, occurrence_id_a: str, epoch_b: datetime, occurrence_id_b: str) -> date:
    """Return the core date of the deterministic earlier (epoch, occurrence ID)."""
    anchor = min((epoch_a, occurrence_id_a), (epoch_b, occurrence_id_b))
    return anchor[0].date()


def canonical_occurrence_pair(id_a: str, id_b: str) -> tuple[str, str]:
    if id_a == id_b:
        raise ValueError("An observation cannot be paired with itself")
    return tuple(sorted((id_a, id_b)))


def within_epoch_window(epoch_a: datetime, epoch_b: datetime, window_days: int = 1) -> bool:
    return abs(epoch_a - epoch_b) <= timedelta(days=window_days)
