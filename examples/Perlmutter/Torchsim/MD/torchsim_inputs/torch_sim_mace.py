"""
Run a batched TorchSim molecular-dynamics simulation using a MACE model,
dispatched via EnsembleFFFit.base.MDMatEnsemble.run_individual's standard
4-list contract (ffield_list, structure_list, output_list, in_file_list) --
same convention as examples/Perlmutter/MACE_ACE_LAMMPS/MACE/ase_inputs/
ase_mace_md.py's run_finite_temperature_md. Supersedes this file's own
previous CLI-style (sys.argv) draft, which predated that dispatch contract,
was never run end-to-end, and used several TorchSim API calls that turned
out not to match the real, installed package (confirmed directly against
torch-sim-atomistic==0.7.0 and mace-torch==0.3.17 -- see
examples/Perlmutter/Torchsim/README.md for the full list of corrections).

Unlike the per-structure-looping ASE drivers, the whole batch is handed to
ONE torch_sim.integrate(...) call -- batched GPU evaluation across many
structures at once is TorchSim's actual value proposition over ASE+MACE,
so looping here would throw that away.

Prop-calculator helper is defined LOCALLY in this file (not in the shared,
always-imported EnsembleFFFit.molecular_dynamics.helpers), and the
`torch_sim` import is scoped to this module alone -- this file is only ever
loaded dynamically (import_module_from_path) when a TorchSim chore actually
runs, never as a side effect of importing EnsembleFFFit generally, so a
hard `torch_sim` import here is exactly as safe as this same package's
helpers.import_lammps() handling `lammps` (also not a normal pip
dependency). TorchSim must not become a named/forced dependency of
Ensemble-FF-Fit as a whole.
"""
import gc
import json
import os
import sys

import torch
from ase.io import read

from EnsembleFFFit.utilities.general import parse_list


def _make_prop_calculators(names, frequency):
    """
    Build the {frequency: {name: callable}} mapping torch_sim.trajectory.
    TrajectoryReporter's own `prop_calculators` kwarg expects -- each
    callable is a single-arg `lambda state: ...` (confirmed against
    torch_sim.runners._configure_reporter's own internal `possible_
    properties` dict, the library's own built-in equivalent of this
    function, which this mirrors rather than reinvents).

    Field names/signatures confirmed directly against torch_sim==0.7.0's
    real source (not assumed from this file's own prior draft, which used
    the wrong calc_kinetic_energy signature -- `momenta=`/`velocities=None`
    -- that doesn't exist in the installed package):
      state.energy                                        (potential_energy)
      state.forces                                         (forces)
      torch_sim.calc_kinetic_energy(velocities=.., masses=.., system_idx=..,
                                     n_systems=..)          (kinetic_energy)
      state.calc_temperature()                             (temperature)
    """
    import torch_sim as ts

    available = {
        'potential_energy': lambda state: state.energy,
        'forces': lambda state: state.forces,
        'kinetic_energy': lambda state: ts.calc_kinetic_energy(
            velocities=state.velocities, masses=state.masses,
            system_idx=state.system_idx, n_systems=state.n_systems,
        ),
        'temperature': lambda state: state.calc_temperature(),
    }
    unknown = set(names) - set(available)
    if unknown:
        raise ValueError(f"Unknown prop name(s): {sorted(unknown)}; supported: {sorted(available)}")
    return {frequency: {name: available[name] for name in names}}


def _read_properties_from_trajectory(trajectory_path, prop_names):
    """
    Re-open a written .h5md trajectory and pull back whatever
    `prop_calculators` recorded, as a plain {step: {name: value(s)}} dict --
    the same step-keyed shape every other MD driver in this project writes
    to properties.json (e.g. ase_mace_md.py's own property_dict), so
    downstream analysis doesn't need TorchSim-specific reading logic.
    Returns {} if the trajectory has none of the requested arrays (e.g. a
    0-step/single-point-only run).
    """
    from torch_sim.trajectory import TorchSimTrajectory

    record = {}
    with TorchSimTrajectory(trajectory_path, mode='r') as traj:
        available = set(traj.array_registry)
        present = [p for p in prop_names if p in available]
        if not present:
            return record
        steps = traj.get_steps(present[0]).tolist()
        arrays = {p: traj.get_array(p) for p in present}
        for i, step in enumerate(steps):
            entry = {}
            for p in present:
                value = arrays[p][i]
                if p == 'forces':
                    entry['fx'] = value[:, 0].tolist()
                    entry['fy'] = value[:, 1].tolist()
                    entry['fz'] = value[:, 2].tolist()
                else:
                    entry[p] = value.item() if hasattr(value, 'item') else value
            record[step] = entry
    return record


def run_torchsim_md(ff_list, struct_list, output_list, in_file_list):
    """
    All tasks in a batch share one force field and one `in_file` recipe
    (same convention this file's own prior draft used, and the same
    `MDMatEnsemble.build_task_dicts` batch-grouping this project's other
    examples already rely on for grouping chores) -- loads the MACE model
    ONCE, reads every structure in the batch, and runs one batched TorchSim
    MD trajectory across all of them in a single `torch_sim.integrate(...)`
    call, then writes one `properties.json` + one `md_run.h5md` per output
    directory.

    `in_file` is a JSON recipe with:
      ensemble      'nvt' (torch_sim.integrators.Integrator.nvt_langevin,
                    default) or 'nve' (Integrator.nve)
      temperature   target temperature (K) -- ignored for nve beyond the
                    initial velocity draw TorchSim itself performs
      timestep      MD timestep IN PICOSECONDS, not fs -- confirmed against
                    torch_sim.units.MetalUnits (torch_sim.runners.integrate
                    hardcodes `UnitSystem.metal` internally): its `time`
                    base unit is ps, unlike this repo's ASE-based MD
                    drivers (e.g. ase_mace_md.py), which take timestep in
                    fs directly. A 1 fs step is `timestep: 0.001` here, NOT
                    `1.0` -- that would be a 1 ps step, several orders of
                    magnitude too large and immediately unstable.
      nsteps        total steps to run
      frequency     steps between both state snapshots and prop-calculator
                    evaluations (state_frequency / prop_calculators key)
    """
    from torch_sim.integrators import Integrator
    from torch_sim.models.mace import MaceModel
    from torch_sim.runners import integrate

    n = len(ff_list)
    assert all(x == ff_list[0] for x in ff_list), "Not all force fields are the same for each batch"
    assert all(x == in_file_list[0] for x in in_file_list), "Not all in_file recipes are the same for each batch"
    assert all(len(lst) == n for lst in (struct_list, output_list, in_file_list)), \
        "All lists must be same length"

    with open(in_file_list[0]) as fh:
        cfg = json.load(fh)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MaceModel(model=ff_list[0], device=device, dtype=torch.float64,
                       enable_cueq=torch.cuda.is_available())

    init_confs = [read(struct) for struct in struct_list]
    for output in output_list:
        os.makedirs(output, exist_ok=True)
    trajectory_files = [os.path.join(output, 'md_run.h5md') for output in output_list]
    for path in trajectory_files:
        if os.path.exists(path):
            os.remove(path)

    integrator_name = cfg.get('ensemble', 'nvt')
    integrator = {'nvt': Integrator.nvt_langevin, 'nve': Integrator.nve}.get(integrator_name)
    if integrator is None:
        raise ValueError(f"Unknown ensemble {integrator_name!r}; expected 'nvt' or 'nve'")

    prop_names = ['potential_energy', 'forces', 'kinetic_energy', 'temperature']
    prop_calculators = _make_prop_calculators(prop_names, cfg['frequency'])

    final_state = integrate(
        system=init_confs,
        model=model,
        integrator=integrator,
        n_steps=cfg['nsteps'],
        timestep=cfg['timestep'],
        temperature=cfg['temperature'],
        trajectory_reporter={
            'filenames': trajectory_files,
            'state_frequency': cfg['frequency'],
            'prop_calculators': prop_calculators,
        },
    )

    for output, trajectory_path in zip(output_list, trajectory_files):
        record = _read_properties_from_trajectory(trajectory_path, prop_names)
        record['_status'] = 'complete'
        with open(os.path.join(output, 'properties.json'), 'w') as f:
            json.dump(record, f, indent=4)

    if torch.cuda.is_available():
        del model, final_state
        gc.collect()
        torch.cuda.empty_cache()

    return {"status": "complete"}


if __name__ == "__main__":
    run_torchsim_md(parse_list(sys.argv[1]), parse_list(sys.argv[2]),
                     parse_list(sys.argv[3]), parse_list(sys.argv[4]))
