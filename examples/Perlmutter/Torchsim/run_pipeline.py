"""
Single entry point for the TorchSim+MACE example -- a deliberately simple,
single-stage pipeline (no DFT, no fitting) whose real purpose is to close
two open TODO.md items: TorchSim compatibility (is there a real, working
TorchSim MD driver in this repo at all), and the direct-pip-install path
(does `install_gpu_torch.py` + `pip install -e ".[...]"` actually produce a
working CUDA+MACE+TorchSim stack, exercised end-to-end rather than inside
an already-built container).

Prereqs (run once, by hand, before this):
    python download_checkpoint.py small          # prints a local .model path
    python structures/build_structures.py        # writes 3 small POSCARs

Then:
    python run_pipeline.py --config workflow_config.yaml --stage torchsim_md
    python run_pipeline.py --config workflow_config.yaml --stage all
"""
import argparse

import yaml


def _require(cfg, stage_name, keys):
    if cfg is None:
        raise ValueError(f"Missing required section '{stage_name}' in the config file.")
    missing = [k for k in keys if cfg.get(k) is None]
    if missing:
        raise ValueError(f"Missing required key(s) {missing} under '{stage_name}' in the config file.")


def torchsim_container_env():
    """
    Same LD_LIBRARY_PATH fix every other GPU-backed example's own
    run_pipeline.py applies (see examples/Perlmutter/MACE_ACE_LAMMPS/
    run_pipeline.py's lammps_container_env for the full story of why) --
    Cray MPICH's yaksa GPU-datatype engine initializes CUDA at MPI_Init()
    time, and the container's own default LD_LIBRARY_PATH can resolve
    libcuda.so.1 to a bundled forward-compatibility shim ahead of
    podman-hpc's real driver injection unless /usr/lib64 is prepended.
    """
    import os

    from EnsembleFFFit.utilities.general import ensemble_fffit_pythonpath

    return {
        'PYTHONPATH': ensemble_fffit_pythonpath(),
        'LD_LIBRARY_PATH': '/usr/lib64:' + os.environ.get('LD_LIBRARY_PATH', ''),
    }


def torchsim_md(config):
    """
    One task_dict per structure under structures_root (MDMatEnsemble.
    build_flat_task_dicts -- a known, flat, explicit structure list, not
    something proximity-matching needs to discover), merged back into ONE
    combined task_dict (MDMatEnsemble.combine_task_dicts) so the whole
    batch runs as a single chore -- batched GPU evaluation across all
    structures at once is TorchSim's own value proposition over ASE+MACE,
    so splitting into one-chore-per-structure here would throw that away.
    """
    from matensemble.model import Resources
    from matensemble.pipeline import Pipeline

    from EnsembleFFFit.base import MDMatEnsemble

    cfg = config.get('torchsim_md')
    _require(cfg, 'torchsim_md', ['structures_root', 'foundation_model', 'task_command',
                                   'output_root', 'in_file'])

    task_dicts = MDMatEnsemble.build_flat_task_dicts(
        structures_root=cfg['structures_root'],
        foundation_model=cfg['foundation_model'],
        in_file=cfg['in_file'],
        output_root=cfg['output_root'],
        task_command=cfg['task_command'],
        entry_point=cfg.get('entry_point', 'run_torchsim_md'),
        structure_filename=cfg.get('structure_filename', 'POSCAR'),
        finished_file=cfg.get('finished_file', 'properties.json'),
    )
    if not task_dicts:
        print("torchsim_md: nothing to do -- every structure already has a properties.json, "
              "or none were found under structures_root (did you run "
              "structures/build_structures.py first?)")
        return

    combined = MDMatEnsemble.combine_task_dicts(task_dicts)
    print(f"torchsim_md: {len(task_dicts)} structure(s) batched into one chore")

    resources_kwargs = dict(num_tasks=cfg.get('num_tasks', 1),
                             cores_per_task=cfg.get('cores_per_task', 15),
                             gpus_per_task=cfg.get('gpus_per_task', 1))

    # reserve_broker_node=False: matensemble's own default (None) reserves
    # a whole broker rank for its own controller once the Flux instance is
    # multi-rank, which would otherwise silently shrink how many GPUs are
    # schedulable -- irrelevant on the single-node allocation this example
    # targets, kept for consistency with every other example's own pipeline.
    pipe = Pipeline(reserve_broker_node=False)

    @pipe.chore(name='torchsim_md', **resources_kwargs)
    def _chore(task_dict):
        """Thin chore wrapper -- the real execution logic lives in MDMatEnsemble.run_individual."""
        return MDMatEnsemble.run_individual(task_dict)

    resources = Resources(**resources_kwargs, env=torchsim_container_env(), inherit_env=True)
    pipe.call('torchsim_md', combined, resources=resources)

    future = pipe.submit(log_delay=25, set_gpu_affinity=True)
    future.result()


STAGES = {
    'torchsim_md': torchsim_md,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='workflow_config.yaml')
    parser.add_argument('--stage', default='all', choices=['all', *STAGES])
    args = parser.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)

    stages = STAGES if args.stage == 'all' else {args.stage: STAGES[args.stage]}
    for name, fn in stages.items():
        print(f"=== stage: {name} ===")
        fn(config)


if __name__ == "__main__":
    main()
