# Atomic-Energy NequIP

This clone is the atomic-energy branch of the local NequIP workspace.

## Current assumptions

- The dataset contains per-atom OpenMX labels in `AEnergy`.
- `total_energy` is not stored directly in the current extxyz files.
- `total_energy` is reconstructed as the sum of all `AEnergy` values in each structure.
- Force labels are not used now, but future support should remain possible.

## Local additions

- `nequip_ae/transforms.py`
  - creates `total_energy` from `atomic_energy`
- `nequip_ae/metrics.py`
  - AE-specific loss and validation metric wrappers
- `nequip_ae/stats.py`
  - AE-specific statistics managers
- `configs/ae/base.yaml`
  - starting config for OpenMX `AEnergy` training

## Working rule

If a change is only needed for atomic-energy learning, add it under `nequip_ae/` first. Edit upstream `nequip/` modules only when there is no extension point.
