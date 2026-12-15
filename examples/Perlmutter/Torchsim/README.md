# TorchSim + MACE on Perlmutter: closing two open TODO.md items

This example is deliberately small: a single MD stage (no DFT, no fitting) that runs a
pretrained MACE-MP foundation model through TorchSim's batched GPU MD, dispatched via
MatEnsemble/Flux (`MDMatEnsemble`) exactly like every other example here. Its real
purpose is to close two items in this repo's own `TODO.md`:

1. **"Torch Sim compatibility"** -- `EnsembleFFFit/molecular_dynamics/torchsim/
   torch_sim_mace.py` existed only as a stale, never-run, CLI-style (`sys.argv`) draft
   that predated this repo's current function-based dispatch contract, with several
   TorchSim API calls that turned out not to match the real, installed package (see
   "Corrections to the stale draft" below). It is rewritten in place as the real,
   current, function-based `run_torchsim_md` entry point.
2. **"Perlmutter: direct pip install... not yet tried end-to-end"** -- every other
   Perlmutter example here runs inside an already-built container; none has actually
   exercised this repo's own documented 2-step install path (`install_gpu_torch.py`,
   then `pip install -e ".[...]"`) from scratch. `Dockerfile.torchsim` does exactly
   that (see "Container build" below), unlike every sibling Dockerfile in this repo,
   which deliberately skips installing `Ensemble-FF-Fit` itself at build time.

## 0. Scope

Materials: a public, pretrained MACE-MP foundation model (MIT-licensed, no
fine-tuning, no Materials Project API key) against 3 small `ase.build.bulk` cells
(Cu, Si, NaCl) -- enough to exercise single-point agreement, NVE energy conservation,
and a real batched multi-structure MD run, without any of this repo's own
structure-generation tooling.

```
examples/Perlmutter/Torchsim/
  Dockerfile.torchsim
  README.md                          (this file)
  download_checkpoint.py             # one-off: fetch the MACE-MP checkpoint
  run_pipeline.py / workflow_config.yaml
  launch_multi_node.slurm            # single-node/single-GPU is enough here
  structures/build_structures.py     # one-off: ase.build.bulk -> POSCARs
  MD/torchsim_inputs/torch_sim_mace.py   # verbatim copy of the real driver (below)
  MD/torchsim_inputs/in.md_nvt.json
  MD/validate_torchsim_vs_ase.py     # one-off correctness check, not a Flux chore
```

## 1. The real TorchSim driver

`EnsembleFFFit/molecular_dynamics/torchsim/torch_sim_mace.py` (rewritten in place;
`MD/torchsim_inputs/torch_sim_mace.py` here is a verbatim copy, same per-example-copy
convention every other driver in this repo uses -- `MDMatEnsemble`'s `task_command`
resolution needs the file to physically exist relative to this example's own
directory, a symlink isn't used anywhere else in this repo either). Its own docstring
has the full design rationale; in short:

- `run_torchsim_md(ff_list, struct_list, output_list, in_file_list)` -- the standard
  4-list entry point `MDMatEnsemble.run_individual` dispatches to.
- The **whole batch** goes into one `torch_sim.integrate(...)` call -- batched GPU
  evaluation across many structures at once is TorchSim's actual value proposition
  over this repo's existing ASE-based drivers, so looping per-structure here would
  throw that away.
- The prop-calculator helper (`potential_energy`/`forces`/`kinetic_energy`/
  `temperature`) is defined **locally in this one file**, not in the shared,
  always-imported `EnsembleFFFit.molecular_dynamics.helpers` -- so TorchSim never
  becomes a forced/named dependency of `Ensemble-FF-Fit` as a whole. `helpers.py`'s
  own `make_prop_calculators` (all 4 branches, since the whole function's call shape
  was TorchSim-specific regardless of branch) and its commented-out
  `torch_sim.quantities` import were deleted entirely, not just uncommented --
  confirmed via repo-wide grep that this file was `make_prop_calculators`'s only
  caller before deleting it.

### Corrections to the stale draft (confirmed against the real, installed packages)

The old draft was never run and turned out to have several real API mismatches,
found by downloading and reading the actual `torch-sim-atomistic==0.7.0` and
`mace-torch==0.3.17` wheels directly (not assumed from the draft or from memory):

- `nvt_langevin` is **not** a bare, importable callable (`from torch_sim.integrators
  import nvt_langevin` doesn't exist) -- it's a member of the `Integrator` StrEnum
  (`torch_sim.integrators.Integrator.nvt_langevin`), looked up in
  `INTEGRATOR_REGISTRY` to get an `(init_func, step_func)` pair. `integrate(...,
  integrator=...)` accepts either that enum member or a literal `(init_func,
  step_func)` tuple directly -- never a bare function/class.
- `MaceModel` is **not** top-level-exported from `torch_sim` at all (only the whole
  `models` subpackage is). The real import is `from torch_sim.models.mace import
  MaceModel`, and as of mace-torch 0.3.17, `MaceModel` is itself just a thin
  backwards-compatible subclass of `mace.calculators.mace_torchsim.MaceTorchSimModel`
  (first-party, maintained in the `mace` package itself, not torch_sim).
- `MaceModel(model=..., ...)` takes the **checkpoint file path directly** (or an
  already-loaded `torch.nn.Module`) -- it calls `torch.load(...)` internally. The old
  draft's manual `torch.load(ff_list[0], ...)` + `MaceModel(model=<loaded object>)`
  was unnecessary, not wrong, but the rewritten driver just passes the path.
- **Timestep units**: `torch_sim.runners.integrate` hardcodes `UnitSystem.metal`
  internally, whose `time` base unit is **picoseconds**, not femtoseconds -- unlike
  this repo's ASE-based MD drivers (e.g. `MACE_ACE_LAMMPS/MACE/ase_inputs/
  ase_mace_md.py`), which take `timestep` in fs directly. A 1 fs step here is
  `"timestep": 0.001` in the `in_file` JSON, not `1.0` (which would be a 1 ps step --
  several orders of magnitude too large, immediately unstable). Confirmed by reading
  `torch_sim/units.py`'s `MetalUnits` definition directly, not assumed from the name
  "metal" alone (LAMMPS's own "metal" unit style does use ps for time, so this part,
  at least, matches that convention -- the draft's own comment, "metal units (fs)",
  was simply wrong about which metal-units time unit TorchSim uses).
- Prop-calculator callables are **single-argument** (`lambda state: ...`), operating
  directly on `MDState` attributes (`state.energy`, `state.forces`,
  `state.calc_temperature()`, and `torch_sim.calc_kinetic_energy(velocities=...,
  masses=..., system_idx=..., n_systems=...)`) -- not `lambda s, m: m(s)["energy"]`
  (treating the model as callable on the state) or `calc_kinetic_energy(momenta=...,
  velocities=None)` (wrong keyword entirely) as `helpers.py`'s old
  `make_prop_calculators` assumed. Confirmed directly against
  `torch_sim.runners._configure_reporter`'s own internal `possible_properties` dict --
  the library's own built-in equivalent of this function -- which the rewritten
  driver's local helper mirrors rather than reinvents.

### A related, out-of-scope finding worth flagging

While confirming `MACECalculator`'s real constructor signature (needed for
`MD/validate_torchsim_vs_ase.py`, which cross-checks TorchSim against this same
path), `mace.calculators.mace.MACECalculator.__init__` takes `model_paths` (plural)
-- there is no `model_path` (singular) keyword at all. `MACE_ACE_LAMMPS/MACE/
ase_inputs/ase_mace_md.py` (this repo's existing, previously-used driver) calls it
with `MACECalculator(model_path=ff, ...)` (singular). ASE's own base `Calculator.
__init__` accepts arbitrary kwargs without raising (storing them as unread
parameters), so this doesn't crash -- but `model_paths` itself is never set, meaning
that call likely never loads the intended checkpoint the way it looks like it does.
This is a pre-existing issue in a different example, out of scope for this one to
fix, but real and worth a separate look.

## 2. Container build

`Dockerfile.torchsim` is the one Dockerfile in this repo that bakes `Ensemble-FF-Fit`
itself into the image -- via `COPY . .` from the repo root as the build context
(not a GitHub clone/ref -- switched from an earlier `git clone --branch torchsim`
draft since that branch isn't pushed to origin) -- and installs it via the
documented 2-step path: `pip uninstall -y torch torchvision torchaudio` first
(stripping both the base image's own pre-installed torch and whatever
MatEnsemble's own `requirements.txt` pulls in transitively), then
`python install_gpu_torch.py` (auto-detect, no `--platform` override -- detection
itself is part of what's being tested), then `pip install -e ".[mace,torchsim,cuda]"`,
then a build-time `import torch, torch_sim, mace, cuequivariance_torch` sanity check.

```bash
podman-hpc build -f examples/Perlmutter/Torchsim/Dockerfile.torchsim \
    -t matensemble-torchsim:latest .   # from the repo root
podman-hpc migrate matensemble-torchsim:latest   # required -- see pitfall below
```

Confirmed via a real build (2026-12-15):
- The build host reports **CUDA 12.9** via `nvcc --version` (no live GPU device is
  present at `podman-hpc build` time, so the `nvidia-smi` detection signal never
  fires there, confirmed directly -- see `install_gpu_torch.py`'s `detect_cuda`
  docstring). `cuda12.9` was not yet a `PLATFORM_MAP` key, so the first build
  correctly refused to guess rather than resolve an untested stack; a new
  `cuda12.9` entry was added, mapped to the same `torch==2.11.0`/cu126 wheels as
  `cuda12.6` (CUDA's own minor-version driver/toolkit compatibility within the 12.x
  series means a cu126 wheel runs fine against a 12.9 toolkit/driver).
- `pip install -e ".[mace,torchsim,cuda]"` resolved `mace-torch==0.3.14` by
  default -- too old: `torch_sim.models.mace.MaceModel` hard-imports
  `mace.calculators.mace_torchsim.MaceTorchSimModel`, which doesn't exist before
  `mace-torch==0.3.16`. Root cause: `torch-sim-atomistic` only declares its own
  `mace-torch>=0.3.16` constraint under *its* optional `mace` extra
  (`torch-sim-atomistic[mace]`), which this repo's `torchsim` extra wasn't
  requesting, so pip never saw it and fell back to this repo's own unrelated,
  unbounded `mace` extra pin instead. Fixed in `pyproject.toml`: `torchsim = [
  "torch-sim-atomistic[mace]"]`.
- Real resolved versions from the final sanity check (after both fixes above):
  `torch 2.11.0+cu126 12.6`, `torch_sim 0.7.0`, `mace 0.3.17`.
- The sanity check itself does **not** assert `torch.cuda.is_available()` -- a
  plain `podman-hpc build` step has no live GPU device at all (`--gpu`/
  `--privileged` are runtime-only flags), so that assertion fails on every
  correct build, not just a broken one (confirmed directly). It asserts
  `torch.version.cuda is not None` instead (confirms a CUDA build of torch was
  installed, not CPU-only); actual GPU availability is a real-allocation-time
  check (section 3), not a build-time one.

## 3. Running it

```bash
python download_checkpoint.py small        # prints a local .model path (under ~/.cache/mace)
python structures/build_structures.py      # writes structures/{Cu_fcc,Si_diamond,NaCl_rocksalt}/POSCAR
# copy the checkpoint under this example's own directory and point
# workflow_config.yaml's foundation_model at it (see pitfall below -- CFS home
# isn't bind-mounted into the container, only $SCRATCH is)
sbatch launch_multi_node.slurm             # or: bash launch_multi_node.slurm inside an interactive allocation
```

Inside the allocation (or directly, for a quick smoke test without Flux):
```bash
python MD/validate_torchsim_vs_ase.py /path/to/mace_mp_small.model
```

**Confirmed via a real GPU run (2026-12-15, shared `shared_interactive` 1-GPU
allocation)**: the `torchsim_md` stage ran all 3 structures batched into a single
chore (confirmed via `run_pipeline.py`'s own "N structure(s) batched into one
chore" print and the Flux workflow log showing exactly 1 chore dispatched),
completed in under a minute of GPU time, and wrote real, physically sensible
`properties.json` + `md_run.h5md` trajectory output for each structure -- forces
near zero at step 0 for the perfectly symmetric starting lattices, temperature
fluctuating around the 300 K NVT target as steps progress.

**Confirmed via `validate_torchsim_vs_ase.py`** (run directly through the
container on the login node, CPU-only -- no GPU allocation needed for these tiny
structures):
- Single-point agreement with ASE+MACECalculator on the same checkpoint is at
  machine precision for all 3 structures: `dE/atom` 0 to 4.4e-16 eV, max |force
  component| difference 1.5e-15 to 3.7e-15 eV/A.
- The batched-call assertion passed (one `static()` call genuinely covered all 3
  structures at once).
- NVE energy conservation over 500 steps: max relative total-energy drift
  `1.678e-06`.

## 4. Pitfalls / known issues

- **Timestep units** -- see "Corrections to the stale draft" above. `timestep` in
  every `in_file` JSON recipe here is in **picoseconds**, not fs, unlike this repo's
  ASE-based MD drivers.
- **`cores_per_task: 15`, not 16** -- confirmed elsewhere in this project's own
  development: on a single-node allocation, `cores_per_task=16` leaves the node's 1
  GPU idle (a `MatEnsemble` node-sizing quirk, not specific to TorchSim).
- **This Dockerfile deviates from every sibling Dockerfile's own convention** of
  injecting `Ensemble-FF-Fit` via `PYTHONPATH` at launch time rather than baking it
  into the image -- deliberate here, since the whole point is testing the baked-in,
  `pip install -e .`-based install path itself.
- **`podman-hpc migrate` is required after building, before a compute-node run** --
  a plain `podman-hpc build` only stores the image on the login node; a compute-node
  `podman-hpc run` otherwise fails trying to pull `registry.suse.com/<image>` instead
  of using the local build at all (confirmed directly). Every sibling example's own
  README already documents this same step; easy to miss writing a new one from
  scratch.
- **`download_checkpoint.py`'s printed path (under `~/.cache/mace`, i.e. CFS home)
  is not visible inside the container** -- every Flux launch script here only
  bind-mounts `$SCRATCH` (plus a few `/dev`/`/run` device paths), not CFS home.
  Copy the checkpoint under this example's own directory (which lives under
  `$SCRATCH`) before pointing `workflow_config.yaml` at it, or the chore fails with
  a `FileNotFoundError` at `MaceModel` construction time (confirmed directly).
- **A single-GPU R.json resource description (`gpu: "0-0"`) was rejected by Flux's
  resource module** (`error parsing R`) on a `shared_interactive` 1-GPU allocation,
  while the identical shape with 2 GPUs (`gpu: "0-1"`) was accepted -- confirmed
  directly; root cause not isolated further. Worked around by requesting 2 GPUs in
  the shared allocation (`salloc --gpus=2`) and describing both to Flux, even though
  the chore itself only uses 1 (`gpus_per_task: 1`).
- **A `shared_interactive` allocation's accessible cpuset is not a fixed
  node-fraction** -- a `flux-shell[0]: ERROR: cpu-affinity: affinity: core49 not in
  topology` warning appeared on one such allocation (accessible cores varied with
  whatever else was co-resident on the physical node at the time). Confirmed this is
  **harmless** -- `flux-shell` just disables explicit core-pinning and the chore
  still completes correctly; do not "fix" this by dynamically detecting core count
  via `os.sched_getaffinity`/`os.cpu_count()` instead of the hardcoded `ncores = 64`
  -- both report the *logical* (128, SMT-doubled) thread count on these nodes, not
  the physical count Flux's own topology uses, and produced a real, harder failure
  (`core113 not in topology`, chore exit rc=1) when tried.
