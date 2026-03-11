from typing import Dict, List, Optional

from nequip.data import (
    AtomicDataDict,
    DataStatisticsManager,
    Mean,
    NumNeighbors,
    RootMeanSquare,
    StandardDeviation,
)


def AtomicEnergyOnlyDataStatisticsManager(
    dataloader_kwargs: Optional[Dict] = None,
    type_names: Optional[List[str]] = None,
):
    """Statistics manager for datasets with atomic energies and no force labels."""

    metrics = [
        {
            "name": "num_neighbors_mean",
            "field": NumNeighbors(),
            "metric": Mean(),
        },
        {
            "name": "per_type_num_neighbors_mean",
            "field": NumNeighbors(),
            "metric": Mean(),
            "per_type": True,
        },
        {
            "name": "atomic_energy_mean",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "metric": Mean(),
        },
        {
            "name": "atomic_energy_std",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "metric": StandardDeviation(),
        },
        {
            "name": "total_energy_std",
            "field": AtomicDataDict.TOTAL_ENERGY_KEY,
            "metric": StandardDeviation(),
        },
    ]
    return DataStatisticsManager(metrics, dataloader_kwargs, type_names)


def AtomicEnergyForceDataStatisticsManager(
    dataloader_kwargs: Optional[Dict] = None,
    type_names: Optional[List[str]] = None,
):
    """Statistics manager for datasets with atomic energies and forces."""

    metrics = [
        {
            "name": "num_neighbors_mean",
            "field": NumNeighbors(),
            "metric": Mean(),
        },
        {
            "name": "per_type_num_neighbors_mean",
            "field": NumNeighbors(),
            "metric": Mean(),
            "per_type": True,
        },
        {
            "name": "atomic_energy_mean",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "metric": Mean(),
        },
        {
            "name": "atomic_energy_std",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "metric": StandardDeviation(),
        },
        {
            "name": "total_energy_std",
            "field": AtomicDataDict.TOTAL_ENERGY_KEY,
            "metric": StandardDeviation(),
        },
        {
            "name": "forces_rms",
            "field": AtomicDataDict.FORCE_KEY,
            "metric": RootMeanSquare(),
        },
        {
            "name": "per_type_forces_rms",
            "field": AtomicDataDict.FORCE_KEY,
            "metric": RootMeanSquare(),
            "per_type": True,
        },
    ]
    return DataStatisticsManager(metrics, dataloader_kwargs, type_names)
