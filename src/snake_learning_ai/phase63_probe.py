"""Read-only DDQN diagnostics on two fixed development observation banks."""
import hashlib


import numpy as np
import torch
from torch import nn

from .diagnostics import records
from .observations import BoardObservation
from .protocol import load_protocol
from .training import write_json


def make_banks(root):
    protocol = load_protocol()
    straight, diverse, metadata = [], [], []
    with BoardObservation(protocol.make_env()) as env:
        for seed, row in zip(protocol.seeds("development"), records("Wide-A", "development"), strict=True):
            if row["seed"] != seed:
                raise ValueError("Unmatched development trace")
            obs, _ = env.reset(seed=seed)
            for _ in range(10):
                straight.append(obs)
                obs = env.step(0)[0]
            indices = np.linspace(0, len(row["actions"])-1, 10, dtype=int)
            obs, info = env.reset(seed=seed)
            for t, action in enumerate(row["actions"]):
                if t in indices:
                    diverse.append(obs)
                    metadata.append(dict(seed=seed, step=t, length=info["length"], food=int(obs[2].argmax())))
                obs, _, _, _, info = env.step(action)
    bank = np.stack(straight+diverse)
    if bank.shape != (1000, 7, 20, 20) or len(metadata) != 500:
        raise ValueError("Bad probe size")
    np.save(root/"banks.npy", bank.astype(np.uint8))
    write_json(root/"banks.json", metadata)
    return bank


def load_banks(root, device):
    bank = np.load(root/"banks.npy", allow_pickle=False)
    return torch.from_numpy(bank).to(device=device, dtype=torch.float32)


def bank_id(bank):
    return hashlib.sha256(bank.cpu().numpy().astype(np.uint8).tobytes()).hexdigest()


def distribution(x):
    std, avg = torch.std_mean(x, unbiased=False)
    return [float(v) for v in (x.amin(), avg, std, x.amax())]


def classify(hidden, q):
    # Exact comparisons, independent of the chosen activation.
    return dict(zero=bool((hidden == 0).all()), constant_q=bool((q == q[0]).all()),
                single_action=bool((q.argmax(1) == q[0].argmax()).all()))


@torch.inference_mode()
def responses(model, bank, *, details=False, units=None, signed=False):
    """No random sampling, optimizer step, backward pass or mode switch."""
    x = bank
    activations, layers = [], []
    for i, layer in enumerate(model):
        x = layer(x)
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            if details:
                layers.append(dict(layer=i, pre=distribution(x)))
        if isinstance(layer, (nn.ReLU, nn.LeakyReLU)):
            activations.append(x)
            if details:
                # One convolution unit is a channel at a particular spatial position.
                positive = x > 0
                per_unit = positive.float().mean(0)
                if units is not None:
                    units[str(i)] = positive.sum(0).cpu().numpy().astype(np.uint16)
                layers[-1].update(positive=float(per_unit.mean()), inactive_units=float((per_unit == 0).float().mean()),
                                  silent_inputs=float((x.flatten(1) == 0).all(1).float().mean()),
                                  nonpositive_inputs=float((~positive.flatten(1).any(1)).float().mean()))
        if details and signed and (isinstance(layer, (nn.ReLU, nn.LeakyReLU)) or i == len(model)-1):
            layers[-1].update(post=distribution(x), positive=float((x > 0).float().mean()),
                              negative=float((x < 0).float().mean()), zero_rate=float((x == 0).float().mean()))
            if isinstance(layer, nn.LeakyReLU):
                layers[-1]["inactive_units"] = float((x == 0).all(0).float().mean())
    return activations, x, layers


def bank_stats(hidden, q):
    gaps = q.amax(1)-q.amin(1)
    top = q.topk(2, dim=1).values
    return dict(**classify(hidden, q), positive=float((hidden > 0).float().mean()),
                zero_inputs=float((hidden == 0).all(1).float().mean()),
                unit_positive=(hidden > 0).float().mean(0).tolist(),
                greedy=[int((q.argmax(1) == a).sum()) for a in range(3)],
                q_variance=float(q.var(0, unbiased=False).mean()), q_range=float(gaps.mean()),
                q_margin=float((top[:, 0]-top[:, 1]).mean()))


def events(buffer, start):
    """Scan the interval with up to 400 preceding transitions for a partial food segment."""
    stop = buffer.total
    if start == stop:
        return dict(executed=[0]*3, food=0, collisions=0, revisits=0)
    capacity = len(buffer.data)
    begin = max(0, start-400, stop-capacity)
    if begin > start:
        raise ValueError("Interval outside retained replay")
    seen = set()
    revisits = 0
    for t in range(begin, stop):
        row = buffer.data[t % capacity]
        if not seen:
            seen.add(row[:101].tobytes())
        if row[203] == 2:
            seen.clear()
        if row[203] != 0:
            key = row[101:202].tobytes()
            revisits += int(t >= start and key in seen)
            seen.add(key)
        if row[204] or row[205]:
            seen.clear()
    indexes = np.arange(start, stop) % capacity
    reward = buffer.data[indexes, 203]
    return dict(executed=np.bincount(buffer.data[indexes, 202], minlength=3).tolist(),
                food=int((reward == 2).sum()), collisions=int((reward == 0).sum()), revisits=revisits)


@torch.inference_mode()
def measure(trainer, bank, start, previous, losses, *, unit_path=None, signed=False):
    units = {} if unit_path else None
    activations, q, layers = responses(trainer.online, bank, details=True, units=units, signed=signed)
    if unit_path and not signed:
        np.savez(unit_path, **units)
    hidden = activations[-1]
    if signed and unit_path:
        units["hidden_negative"] = (hidden < 0).sum(0).cpu().numpy().astype(np.uint16)
        np.savez(unit_path, **units)
    for stats in layers:
        layer = trainer.online[stats["layer"]]
        gradients = []
        for name, param in layer.named_parameters():
            key = f"{stats['layer']}.{name}"
            stats[name] = distribution(param)
            stats[name+"_delta"] = float((param-previous[key]).norm()) if previous else 0.
            if param.grad is not None:
                gradients.append(param.grad.norm())
        stats["grad_norm"] = float(torch.stack(gradients).norm()) if gradients else None
    buffer = trainer.buffer
    count = min(len(buffer.data), trainer.steps)
    rewards = (buffer.rewards[:count] if hasattr(buffer, "rewards") else
               buffer.data[:count, 203].astype(np.float32)-1)
    values, counts = np.unique(rewards, return_counts=True)
    summary = dict(step=trainer.steps, start=start, updates=trainer.updates, layers=layers,
                   loss=float(np.mean([m[0] for m in losses])) if losses else None,
                   reward_counts={str(v): int(n) for v, n in zip(values, counts)},
                   **events(buffer, start))
    for label, section in (("all", slice(None)), ("straight", slice(500)), ("diverse", slice(500, None))):
        summary[label] = bank_stats(hidden[section], q[section])
    return summary, {key: value.clone() for key, value in trainer.online.state_dict().items()}
