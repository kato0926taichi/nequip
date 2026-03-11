AE-specific configs live here.

`base.yaml` assumes:

- extxyz contains `AEnergy`
- `AEnergy` should map to NequIP's `atomic_energy`
- `total_energy` is reconstructed as the sum of `atomic_energy`
- force labels are absent for now

When force labels become available, switch the loss/metrics/stats manager targets from the `AtomicEnergy*` energy-only variants to the `AtomicEnergyForce*` variants.
