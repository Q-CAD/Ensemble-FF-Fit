"""
One-off script: download (or locate the already-cached) MACE-MP foundation
model checkpoint and print its local path -- run this once, by hand, from
the login node (confirmed internet access there; not relied on from inside
a Flux chore running on a compute node):

    python download_checkpoint.py [small|medium|medium-mpa-0|large|...]

Point workflow_config.yaml's `foundation_model` at the printed path. No
fine-tuning, no Materials Project API key -- this is MACE's own pretrained,
MIT-licensed MP foundation model, used here purely for inference (single
points + MD), matching this example's "keep it simple" scope.
"""
import sys

from mace.calculators.foundations_models import download_mace_mp_checkpoint

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "small"
    path = download_mace_mp_checkpoint(model)
    print(path)
