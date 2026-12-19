"""Reconstruct archived GA populations without playing or selecting new episodes."""
import numpy as np
import torch
from torch.nn.functional import linear

from .evolution import breed, population, ranking_key, IDENTITY as GA_ID
from .phase3 import load_state, read
from .phase71 import ROOT, ga, disagreement
from .training import write_json


@torch.inference_mode()
def actions(genes, observations):
    # Same unbatched float32 Linear and ReLU as the archived CPU policy, including ties.
    w1, b1, w2, b2, w3, b3 = genes.split((1408, 128, 16384, 128, 384, 3))
    w1, w2, w3 = w1.view(128, 11), w2.view(128, 128), w3.view(3, 128)
    return [int(linear(linear(linear(x, w1, b1).relu(), w2, b2).relu(), w3, b3).argmax())
            for x in observations]


def reconstruct(name, bank):
    seed = ga.SEEDS[name[-1]]
    archive = load_state(sorted(ga.checkpoint_dir(name).glob("step-*.pt"))[-1])
    if archive["identity"] != GA_ID or archive["seed"] != seed:
        raise ValueError("Archived GA configuration mismatch")
    draw, selection, variation = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    history = read(ga.ROOT/name/"history.json")
    current = population(seed)
    next_id = len(current)
    metrics = []
    members = None
    for generation, winner in zip(history, archive["winners"], strict=True):
        seeds = draw.choice(1000000, 4, replace=False).tolist()
        rows = generation["rows"]
        if seeds != generation["seeds"] or (members and members != [r["origin"] for r in rows]):
            raise ValueError("GA ancestry mismatch")
        best = min(range(len(rows)), key=lambda j: ranking_key(rows[j]))
        if not torch.equal(current[best], winner):
            raise ValueError("Historical winner mismatch")
        metrics.append(dict(generation=generation["generation"], steps=generation["steps"],
                            disagreement=disagreement([actions(g, bank) for g in current])))
        current, members, next_id = breed(current, rows, next_id, selection, variation)
    draw.choice(1000000, 4, replace=False)
    if (not torch.equal(current, archive["genomes"]) or
            [r.bit_generator.state for r in (draw, selection, variation)] != archive["random"]):
        raise ValueError("GA reconstruction did not recover the archived population")
    return metrics


def run():
    bank = list(torch.from_numpy(np.load(ROOT/"bank.npy")))
    for name in ga.TRIALS:
        result = reconstruct(name, bank)
        write_json(ROOT/f"{name}-diagnostic.json", result)
        print(name, len(result), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
