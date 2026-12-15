"""
One-off script: write a handful of small, well-known bulk cells as POSCARs,
one per subdirectory, for the TorchSim+MACE example to run MD/single-point
checks against. Deliberately NOT a Flux chore and NOT wired into
run_pipeline.py -- run this once, by hand, before the torchsim_md stage:

    python structures/build_structures.py

No Materials Project API / structure-generation tooling needed: every cell
here is built directly via ase.build.bulk, matching mace-mp's own
elemental/compound coverage so the foundation model has no out-of-domain
surprises to contend with.
"""
import os

from ase.build import bulk
from ase.io import write

STRUCTURES = {
    'Cu_fcc': lambda: bulk('Cu', 'fcc', a=3.6149, cubic=True),
    'Si_diamond': lambda: bulk('Si', 'diamond', a=5.431, cubic=True),
    'NaCl_rocksalt': lambda: bulk('NaCl', 'rocksalt', a=5.6402, cubic=True),
}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    for name, build in STRUCTURES.items():
        out_dir = os.path.join(here, name)
        os.makedirs(out_dir, exist_ok=True)
        atoms = build()
        write(os.path.join(out_dir, 'POSCAR'), atoms, format='vasp')
        print(f"wrote {out_dir}/POSCAR ({len(atoms)} atoms, {atoms.get_chemical_formula()})")


if __name__ == "__main__":
    main()
