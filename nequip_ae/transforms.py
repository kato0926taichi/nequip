import torch

from nequip.data import AtomicDataDict


class AddTotalEnergyFromAtomicEnergy:
    """Populate a graph-level total energy by summing per-atom energy labels."""

    def __init__(
        self,
        atomic_energy_field: str = AtomicDataDict.PER_ATOM_ENERGY_KEY,
        total_energy_field: str = AtomicDataDict.TOTAL_ENERGY_KEY,
        overwrite: bool = False,
    ) -> None:
        self.atomic_energy_field = atomic_energy_field
        self.total_energy_field = total_energy_field
        self.overwrite = overwrite

    def __call__(self, data: AtomicDataDict.Type) -> AtomicDataDict.Type:
        if self.total_energy_field in data and not self.overwrite:
            return data

        atomic_energy = data[self.atomic_energy_field]
        if atomic_energy.ndim == 1:
            atomic_energy = atomic_energy.unsqueeze(-1)

        total_energy = torch.sum(atomic_energy, dim=0, keepdim=True)
        data[self.total_energy_field] = total_energy
        return data
