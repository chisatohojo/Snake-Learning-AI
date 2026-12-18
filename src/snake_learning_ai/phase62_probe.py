"""Measure how hidden activations vary on the same 500 straight-path inputs."""
import numpy as np
import torch

from .observations import BoardObservation
from .phase3 import model_steps
from .phase62 import GROUPS, PUBLIC, STEPS, load_agent
from .protocol import load_protocol
from .training_report import write_csv


@torch.inference_mode()
def probe():
    protocol = load_protocol()
    samples = []
    with BoardObservation(protocol.make_env()) as env:
        for seed in protocol.seeds("development"):
            obs, _ = env.reset(seed=seed)
            for _ in range(10):
                samples.append(obs)
                obs, *_ = env.step(0)
    batch = torch.from_numpy(np.stack(samples))
    rows = []
    reference = None
    for method, names in GROUPS.items():
        for name in names:
            for step in model_steps() if name == "R2-D" else [STEPS]:
                model = load_agent(name, "cpu", step).online
                record = dict(method=method, trial=name, transition=step)
                x = batch
                for i, layer in enumerate(model):
                    x = layer(x)
                    if isinstance(layer, torch.nn.ReLU):
                        record[f"relu_{i}_active"] = (x > 0).float().mean().item()
                        record[f"relu_{i}_varying_units"] = (x.amax(0) != x.amin(0)).sum().item()
                record.update(straights=int((x.argmax(1) == 0).sum()), unique_q=len(torch.unique(x, dim=0)),
                              q_range=(x.amax(0)-x.amin(0)).max().item())
                record["changed_since_50k"] = None
                if name == "R2-D" and step >= 50_000:
                    if reference is None:
                        reference = model.state_dict()
                    record["changed_since_50k"] = " ".join(
                        key for key, weight in model.state_dict().items()
                        if not torch.equal(reference[key], weight))
                rows.append(record)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    write_csv(PUBLIC / "activation_probe.csv", rows)
    return rows
