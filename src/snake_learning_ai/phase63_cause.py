"""Post-hoc forward-only checks around the first all-zero observation in D1."""
import torch

from .cnn import PackedReplay
from .phase3 import load_state
from .phase63 import PUBLIC, ROOT, load_agent
from .training_report import write_csv


@torch.inference_mode()
def investigate(bank):
    device = bank.device
    agents = {s: load_agent("D1", str(device), s).online for s in (12000, 13000)}
    rows = []
    for encoder_step, cnn in agents.items():
        features = cnn[:9](bank)
        for linear_step, model in agents.items():
            linear = model[9]
            projected = torch.nn.functional.linear(features, linear.weight)
            for bias_step, other in agents.items():
                pre = projected + other[9].bias
                rows.append(dict(encoder=encoder_step, matrix=linear_step, bias=bias_step,
                                 feature_norm=float(features.norm(dim=1).mean()), mean_pre=float(pre.mean()),
                                 max_pre=float(pre.max()), positive=float((pre > 0).float().mean()),
                                 all_zero_inputs=int((pre <= 0).all(1).sum())))
    write_csv(PUBLIC/"decomposition.csv", rows)
    # The D1 replay was still below capacity at 50k. Chronological prefixes are intact.
    state = load_state(ROOT/"D1/checkpoints/step-0050000.pt")
    data = state["buffer"]
    if len(data) != 50000 or state["steps"] != 50000:
        raise ValueError("Expected an unwrapped 50k replay")
    decoder = PackedReplay(1)
    checks = []
    for step, model in agents.items():
        for lo, hi in ((0, 12000), (12000, 13000), (13000, 50000)):
            active = 0
            peak = float("-inf")
            for batch in data[lo:hi].split(256):
                obs = decoder.tensors(batch.to(device))[0]
                pre = model[:10](obs)
                peak = max(peak, float(pre.max()))
                active += int((pre > 0).any(1).sum())
            checks.append(dict(model=step, start=lo, stop=hi, active_inputs=active, max_pre=peak))
    write_csv(PUBLIC/"replay_probe.csv", checks)
