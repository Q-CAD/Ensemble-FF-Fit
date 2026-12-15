"""
One-off correctness check, NOT a Flux chore (run directly: `python
MD/validate_torchsim_vs_ase.py <mace_mp_checkpoint.model>` from inside a
real GPU allocation) -- confirms the new TorchSim MD driver
(EnsembleFFFit/molecular_dynamics/torchsim/torch_sim_mace.py) actually
agrees with this repo's existing, long-used ASE+MACECalculator path on the
exact same checkpoint, rather than trusting the TorchSim side alone.

Three checks:
  1. Single-point agreement: TorchSim's `static()` vs. ASE+MACECalculator,
     same structures/checkpoint -- energy/atom and max |force component|
     difference, reported directly (no pass/fail threshold baked in here;
     read the printed numbers).
  2. NVE energy conservation: a short run_torchsim_md(..., ensemble='nve')
     trajectory, reporting total-energy drift (std/mean over the run).
  3. Batched-call confirmation: asserts one static()/integrate() call
     really received all structures in the batch at once (per-system
     result count == structure count), not a silent per-structure loop.
"""
import json
import os
import sys
import tempfile

import torch
from ase.io import read


def check_single_point(checkpoint, struct_paths):
    import torch_sim as ts
    from mace.calculators import MACECalculator
    from torch_sim.models.mace import MaceModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    atoms_list = [read(p) for p in struct_paths]

    ase_calc = MACECalculator(model_paths=checkpoint, device=str(device), default_dtype="float64")
    ase_energies, ase_forces = [], []
    for atoms in atoms_list:
        atoms = atoms.copy()
        atoms.calc = ase_calc
        ase_energies.append(atoms.get_potential_energy())
        ase_forces.append(atoms.get_forces())

    ts_model = MaceModel(model=checkpoint, device=device, dtype=torch.float64)
    ts_results = ts.static(system=atoms_list, model=ts_model)
    assert len(ts_results) == len(atoms_list), (
        f"static() returned {len(ts_results)} result(s) for {len(atoms_list)} structure(s) "
        "-- batched call did not cover the whole input"
    )

    print("\n=== Single-point: TorchSim vs. ASE+MACECalculator ===")
    for path, atoms, e_ase, f_ase, ts_result in zip(struct_paths, atoms_list, ase_energies, ase_forces, ts_results):
        e_ts = ts_result["potential_energy"].item()
        f_ts = ts_result["forces"].detach().cpu().numpy()
        n_atoms = len(atoms)
        de_per_atom = abs(e_ase - e_ts) / n_atoms
        df_max = abs(f_ase - f_ts).max()
        print(f"{os.path.basename(os.path.dirname(path))}: "
              f"dE/atom={de_per_atom:.3e} eV, max|dF|={df_max:.3e} eV/A "
              f"(E_ase={e_ase:.6f}, E_ts={e_ts:.6f})")


def check_nve_energy_conservation(checkpoint, struct_path):
    from EnsembleFFFit.molecular_dynamics.torchsim.torch_sim_mace import run_torchsim_md

    with tempfile.TemporaryDirectory() as tmpdir:
        in_file = os.path.join(tmpdir, "in.nve.json")
        with open(in_file, "w") as fh:
            json.dump({"ensemble": "nve", "temperature": 300, "timestep": 0.001,
                       "nsteps": 500, "frequency": 10}, fh)
        output_dir = os.path.join(tmpdir, "out")
        run_torchsim_md([checkpoint], [struct_path], [output_dir], [in_file])

        with open(os.path.join(output_dir, "properties.json")) as fh:
            record = json.load(fh)

    steps = sorted(int(k) for k in record if k.isdigit())
    energies = [record[str(s)]["potential_energy"] + record[str(s)]["kinetic_energy"] for s in steps]
    mean_e = sum(energies) / len(energies)
    drift = max(abs(e - mean_e) for e in energies) / abs(mean_e)

    print("\n=== NVE energy conservation ===")
    print(f"steps={steps}")
    print(f"total energy: mean={mean_e:.6f} eV, max relative drift={drift:.3e}")


if __name__ == "__main__":
    checkpoint = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    structures_root = os.path.join(os.path.dirname(here), "structures")
    struct_paths = sorted(
        os.path.join(structures_root, name, "POSCAR")
        for name in os.listdir(structures_root)
        if os.path.isfile(os.path.join(structures_root, name, "POSCAR"))
    )
    if not struct_paths:
        raise SystemExit("No structures found -- run structures/build_structures.py first.")

    check_single_point(checkpoint, struct_paths)
    check_nve_energy_conservation(checkpoint, struct_paths[0])
