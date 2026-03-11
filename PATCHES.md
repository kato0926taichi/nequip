# AE Patch Notes

This file tracks the intentional differences between `nequip_te` and `nequip_ae`.

## Initial local extension set

1. Add `nequip_ae.transforms.AddTotalEnergyFromAtomicEnergy`
   - reconstructs `total_energy` from per-atom labels
2. Add AE-specific loss wrappers
   - `AtomicEnergyLoss`
   - `AtomicEnergyForceLoss`
3. Add AE-specific validation metric wrappers
   - `AtomicEnergyMetrics`
   - `AtomicEnergyForceMetrics`
4. Add AE-specific data statistics managers
   - `AtomicEnergyOnlyDataStatisticsManager`
   - `AtomicEnergyForceDataStatisticsManager`
5. Add `configs/ae/base.yaml`
   - OpenMX `AEnergy`-first training template

## Update policy

When upstream is merged into `ae-main`, append a short note here if manual conflict resolution changed behavior.
