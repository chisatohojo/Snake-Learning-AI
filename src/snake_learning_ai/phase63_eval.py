"""Endpoint-only evaluation and cache-free confirmation of the F-J trials."""
import torch

from .phase3 import load_state
from .phase52_analysis import run_matrix
from .phase62_analysis import analyze
from .phase63 import BASE, FORMAL, GROUPS, NEW, ROOT, load_agent, trainer_for, weights


def verify_checkpoint(name, device):
    files = sorted((ROOT/name/"checkpoints").glob("step-*.pt"))
    if [f.stem for f in files] != ["step-0990000", "step-1000000"]:
        raise ValueError("Invalid checkpoint rotation")
    trainer = trainer_for(name, device)
    trainer.restore(files[-1])
    if (trainer.steps, trainer.updates) != (1000000, 247501):
        raise ValueError("Incomplete recovery")
    torch.testing.assert_close(trainer.online.state_dict(), load_state(weights(name))["online"],
                               rtol=0, atol=0, check_device=False)
    trainer.env.close()


def fixed(p, verify):
    run_matrix(p, "cuda", verify, root=ROOT, groups=GROUPS, baseline=None, training_seeds=NEW,
               load_model=load_agent, verify_state=verify_checkpoint, expected_count=3000,
               diagnostics=lambda row, group: analyze(row, BASE["rewards"][FORMAL[group]]))
