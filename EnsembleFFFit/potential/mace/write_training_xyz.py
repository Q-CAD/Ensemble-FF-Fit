"""
Write completed single-point DFT runs to an extxyz file MACE can train on.

Deliberately MACE-specific (not conserved DFT-agnostic logic, per the general
distinction the rest of this package draws) -- other force-field backends
will need their own parsing/writing conventions instead of this one. Reuses
ASE's own extxyz writer rather than hand-formatting the header line, so the
Lattice=/Properties=/energy=/stress= syntax matches ASE's own convention by
construction rather than by manual replication.
"""
import json
import os
from pathlib import Path

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from ase.stress import voigt_6_to_full_3x3_stress
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.outputs import Vasprun

# 1 kBar = 1e8 Pa = 1e8 / 1.602176634e-19 / 1e30 eV/Angstrom^3 -- same
# constant and ASE-Voigt sign convention (negated) as
# run_pipeline/DFT/ornl_lotf/vasp_driver.py's own parse_results, so a
# vasprun.xml-derived frame and a properties.json-derived frame end up in
# the same stress sign/unit convention when pooled into one training set.
KBAR_TO_EV_PER_A3 = 6.241509074e-4


def write_training_xyz(run_directory, output_xyz_path, structure_filename="POSCAR",
                        properties_filename="properties.json"):
    """
    Walk `run_directory` for every leaf containing both `structure_filename`
    and `properties_filename` (rmg_dft.py's output shape: 'energy'/'fx'/'fy'/
    'fz', plus optional 'stress_voigt' -- ASE Voigt-6, eV/Angstrom^3, absent
    if that run's yaml didn't set stress: True), and append each as one
    extxyz frame to `output_xyz_path`.

    Returns the list of leaf directories actually written, in walk order --
    the caller is responsible for turning that into a METADATA record of
    provenance, since this function only writes the .xyz itself.
    """
    written = []
    for root, _, files in os.walk(run_directory):
        root = Path(root)
        struct_path = root / structure_filename
        props_path = root / properties_filename
        if not (struct_path.exists() and props_path.exists()):
            continue

        with open(props_path) as f:
            props = json.load(f)

        structure = Structure.from_file(struct_path)
        atoms = AseAtomsAdaptor.get_atoms(structure)

        forces = np.column_stack([props['fx'], props['fy'], props['fz']])
        stress = (
            voigt_6_to_full_3x3_stress(np.array(props['stress_voigt']))
            if 'stress_voigt' in props else None
        )
        atoms.calc = SinglePointCalculator(
            atoms, energy=props['energy'], forces=forces, stress=stress,
        )

        write(output_xyz_path, atoms, format='extxyz', append=True)
        written.append(str(root))

    return written


def write_training_xyz_from_vasprun(run_directory, output_xyz_path, vasprun_filename="vasprun.xml"):
    """
    Same contract as write_training_xyz above (walk, parse, append one
    extxyz frame per completed run, return the list of leaf directories
    written), but for a DFT run tree whose only output is a raw
    vasprun.xml -- e.g. the project's own pre-existing AIMD-trajectory
    validation single points, which predate this project's
    properties.json convention and were never converted. Reuses the same
    final-ionic-step extraction EnsembleFFFit.analysis.dict_parsers.
    VASPParser.get_property_values already does (energy/forces/structure),
    plus a stress extraction that one parser does not need (its own
    callers are energy/force-only).
    """
    written = []
    for root, _, files in os.walk(run_directory):
        root = Path(root)
        vasprun_path = root / vasprun_filename
        if not vasprun_path.exists():
            continue

        v = Vasprun(str(vasprun_path), parse_dos=False, parse_eigen=False, parse_potcar_file=False)
        if not v.converged:
            continue

        structure = v.structures[-1]
        atoms = AseAtomsAdaptor.get_atoms(structure)

        final_step = v.ionic_steps[-1]
        forces = np.array(final_step['forces'])
        stress_kbar = final_step.get('stress')
        stress = -np.array(stress_kbar) * KBAR_TO_EV_PER_A3 if stress_kbar is not None else None

        atoms.calc = SinglePointCalculator(
            # float(...) is REQUIRED here (confirmed 2026-12-07): Vasprun.final_energy
            # is a pymatgen FloatWithUnit, not a plain float -- ASE's extxyz writer
            # serializes it via str(), which preserves FloatWithUnit's own " eV" unit
            # suffix, producing a corrupted quoted field (energy="-243.05... eV")
            # instead of a plain numeric one (energy=-243.05...). This silently broke
            # every file this function has ever written (validation.xyz and, via
            # concatenation, every candidate's test.xyz) -- confirmed to be the real
            # root cause of mace-torch's own `TypeError: new(): invalid data type
            # 'str'` RESULTS-stage crash (not the "leftover pt_head" head-evaluation
            # hypothesis floated earlier), since torch.tensor() chokes on the literal
            # string value. write_training_xyz's other path (props['energy'] from a
            # JSON properties.json) was never affected -- JSON has no unit-decorated
            # float type to begin with.
            atoms, energy=float(v.final_energy), forces=forces, stress=stress,
        )

        write(output_xyz_path, atoms, format='extxyz', append=True)
        written.append(str(root))

    return written
