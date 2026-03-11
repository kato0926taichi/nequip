from typing import Dict, Final, List, Optional

from nequip.data import AtomicDataDict
from nequip.train.metrics import (
    MaximumAbsoluteError,
    MeanAbsoluteError,
    MeanSquaredError,
    RootMeanSquaredError,
)
from nequip.train.metrics_manager import MetricsManager


_ATOMIC_ONLY_METRICS_KEYS: Final[List[str]] = [
    "atomic_energy_rmse",
    "atomic_energy_mae",
    "atomic_energy_maxabserr",
    "total_energy_rmse",
    "total_energy_mae",
    "total_energy_maxabserr",
]

_ATOMIC_FORCE_METRICS_KEYS: Final[List[str]] = _ATOMIC_ONLY_METRICS_KEYS + [
    "forces_rmse",
    "forces_mae",
    "forces_maxabserr",
]


def AtomicEnergyLoss(type_names: Optional[List[str]] = None):
    """Loss for datasets supervised directly by per-atom energy labels."""

    metrics = [
        {
            "name": "atomic_energy_mse",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "coeff": 1.0,
            "metric": MeanSquaredError(),
        },
    ]
    return MetricsManager(metrics, type_names=type_names)


def AtomicEnergyForceLoss(
    coeffs: Dict[str, float] = {
        AtomicDataDict.PER_ATOM_ENERGY_KEY: 1.0,
        AtomicDataDict.FORCE_KEY: 1.0,
    },
    type_names: Optional[List[str]] = None,
):
    """Future-facing loss for combined atomic-energy and force supervision."""

    metrics = [
        {
            "name": "atomic_energy_mse",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "coeff": coeffs[AtomicDataDict.PER_ATOM_ENERGY_KEY],
            "metric": MeanSquaredError(),
        },
        {
            "name": "forces_mse",
            "field": AtomicDataDict.FORCE_KEY,
            "coeff": coeffs[AtomicDataDict.FORCE_KEY],
            "metric": MeanSquaredError(),
        },
    ]
    return MetricsManager(metrics, type_names=type_names)


def AtomicEnergyMetrics(
    coeffs: Dict[str, Optional[float]] = {
        "atomic_energy_rmse": 1.0,
        "atomic_energy_mae": None,
        "atomic_energy_maxabserr": None,
        "total_energy_rmse": None,
        "total_energy_mae": None,
        "total_energy_maxabserr": None,
    },
    type_names: Optional[List[str]] = None,
):
    """Validation/test metrics for atomic-energy-first training."""

    assert all(key in _ATOMIC_ONLY_METRICS_KEYS for key in coeffs), (
        f"Unrecognized key found in `coeffs`, only the following are recognized: {_ATOMIC_ONLY_METRICS_KEYS}"
    )

    metrics = [
        {
            "name": "atomic_energy_rmse",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "metric": RootMeanSquaredError(),
            "coeff": coeffs.get("atomic_energy_rmse"),
        },
        {
            "name": "atomic_energy_mae",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "metric": MeanAbsoluteError(),
            "coeff": coeffs.get("atomic_energy_mae"),
        },
        {
            "name": "atomic_energy_maxabserr",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "metric": MaximumAbsoluteError(),
            "coeff": coeffs.get("atomic_energy_maxabserr"),
        },
        {
            "name": "total_energy_rmse",
            "field": AtomicDataDict.TOTAL_ENERGY_KEY,
            "metric": RootMeanSquaredError(),
            "coeff": coeffs.get("total_energy_rmse"),
        },
        {
            "name": "total_energy_mae",
            "field": AtomicDataDict.TOTAL_ENERGY_KEY,
            "metric": MeanAbsoluteError(),
            "coeff": coeffs.get("total_energy_mae"),
        },
        {
            "name": "total_energy_maxabserr",
            "field": AtomicDataDict.TOTAL_ENERGY_KEY,
            "metric": MaximumAbsoluteError(),
            "coeff": coeffs.get("total_energy_maxabserr"),
        },
    ]
    return MetricsManager(metrics, type_names=type_names)


def AtomicEnergyForceMetrics(
    coeffs: Dict[str, Optional[float]] = {
        "atomic_energy_rmse": 1.0,
        "atomic_energy_mae": None,
        "atomic_energy_maxabserr": None,
        "total_energy_rmse": None,
        "total_energy_mae": None,
        "total_energy_maxabserr": None,
        "forces_rmse": None,
        "forces_mae": None,
        "forces_maxabserr": None,
    },
    type_names: Optional[List[str]] = None,
):
    """Future-facing validation/test metrics for AE+force training."""

    assert all(key in _ATOMIC_FORCE_METRICS_KEYS for key in coeffs), (
        f"Unrecognized key found in `coeffs`, only the following are recognized: {_ATOMIC_FORCE_METRICS_KEYS}"
    )

    metrics = [
        {
            "name": "atomic_energy_rmse",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "metric": RootMeanSquaredError(),
            "coeff": coeffs.get("atomic_energy_rmse"),
        },
        {
            "name": "atomic_energy_mae",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "metric": MeanAbsoluteError(),
            "coeff": coeffs.get("atomic_energy_mae"),
        },
        {
            "name": "atomic_energy_maxabserr",
            "field": AtomicDataDict.PER_ATOM_ENERGY_KEY,
            "metric": MaximumAbsoluteError(),
            "coeff": coeffs.get("atomic_energy_maxabserr"),
        },
        {
            "name": "total_energy_rmse",
            "field": AtomicDataDict.TOTAL_ENERGY_KEY,
            "metric": RootMeanSquaredError(),
            "coeff": coeffs.get("total_energy_rmse"),
        },
        {
            "name": "total_energy_mae",
            "field": AtomicDataDict.TOTAL_ENERGY_KEY,
            "metric": MeanAbsoluteError(),
            "coeff": coeffs.get("total_energy_mae"),
        },
        {
            "name": "total_energy_maxabserr",
            "field": AtomicDataDict.TOTAL_ENERGY_KEY,
            "metric": MaximumAbsoluteError(),
            "coeff": coeffs.get("total_energy_maxabserr"),
        },
        {
            "name": "forces_rmse",
            "field": AtomicDataDict.FORCE_KEY,
            "metric": RootMeanSquaredError(),
            "coeff": coeffs.get("forces_rmse"),
        },
        {
            "name": "forces_mae",
            "field": AtomicDataDict.FORCE_KEY,
            "metric": MeanAbsoluteError(),
            "coeff": coeffs.get("forces_mae"),
        },
        {
            "name": "forces_maxabserr",
            "field": AtomicDataDict.FORCE_KEY,
            "metric": MaximumAbsoluteError(),
            "coeff": coeffs.get("forces_maxabserr"),
        },
    ]
    return MetricsManager(metrics, type_names=type_names)
