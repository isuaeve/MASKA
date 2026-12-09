"""OrdinalCluster — групповая многокритериальная порядковая кластеризация, сортировка
и ранжирование объектов на основе мультимножеств (по А.Б. Петровскому) с модификациями.

Основные классы и функции:
    GroupOrdinalData, make_group_ordinal            — данные и генератор
    Multiset, hyperscale_counts, pooled_counts       — мультимножества
    pairwise_distances, cross_distances              — метрики (d11, d21, d31, wasserstein, ...)
    MultisetAgglomerative, MultisetPartitioning      — кластеризация
    MASKA, CascadeMASKA, OrdinalMASKA, ProfileSorter — сортировка
    lexicographic_rank, wasserstein_rank, ...        — ранжирование
"""
__version__ = "0.1.0"

from .multisets import (Multiset, aggregate, hyperscale_counts, pooled_counts, counts_to_profiles,
                        cumulative_profiles)
from .distances import (pairwise_distances, cross_distances, distance, d1c, d2c, d3c, similarities,
                        ORIGINAL_METRICS, MODIFIED_METRICS)
from .clustering import (MultisetAgglomerative, MultisetPartitioning, petrovsky_hierarchical,
                         enumerate_tie_branches)
from .sorting import MASKA, CascadeMASKA, OrdinalMASKA, ProfileSorter, best_split
from .ranking import (lexicographic_rank, reference_distance_rank, relative_closeness_rank,
                      wasserstein_rank, dominance_rank, rank_agreement, tie_fraction)
from .datasets import GroupOrdinalData, make_group_ordinal, resample_experts

__all__ = [n for n in dir() if not n.startswith("_")]
