"""Post-training check of labels and in-sample shift, without stepping any game."""
import numpy as np
import torch

from .cnn import PackedReplay
from .phase3 import load_state
from .phase903 import ROOT, PUBLIC, NAMES, SEEDS, END, HORIZONS, agent, available
from .phase903_metrics import metrics
from .training_report import write_csv


def independent_labels(rows):
    """Walk backwards per episode; invalid suffixes cannot see the next episode."""
    n = len(rows)
    expected = np.zeros((n, 4), np.uint8)
    done = np.flatnonzero(rows[:, 204] | rows[:, 205])
    start = 0
    for last in np.unique(np.append(done, n-1)):
        collision = rows[last, 203] == 0
        complete = bool(rows[last, 204])
        for j, h in enumerate(HORIZONS):
            if collision:
                expected[max(start, last-h+1):last+1, j] = 1
            valid_end = last+1 if complete else max(start, last-h+2)
            expected[start:valid_end, j+2] = 1
        start = last+1
    return expected


@torch.no_grad()
def audit(p):
    stats = []
    for name in NAMES:
        if not available(p):
            return
        p.stage("test", trial=name, seed=SEEDS[name[-1]], detail="最終 Replay の独立ラベル照合と方策差の診断")
        path = ROOT/name/"checkpoints"/f"step-{END}.pt"
        state = load_state(path)
        data = state["buffer"]
        side = state["risk"]
        n = len(data)
        assert n == 200000 and state["steps"] == END
        np.testing.assert_array_equal(side["serial"].numpy(), np.arange(END-n+1, END+1))
        labels = side["labels"].numpy()
        np.testing.assert_array_equal(independent_labels(data.numpy()), labels)
        model = agent(name, "cuda", END)
        torch.testing.assert_close(model.heads.state_dict(), state["heads"], check_device=False, rtol=0, atol=0)
        codec = PackedReplay(1)
        estimates = []
        shared = model.online[:-1]
        for batch in data.split(256):
            obs, _, action, *_ = codec.tensors(batch.to(model.device))
            hidden = shared(obs)
            same = model.online[-1](hidden).argmax(1, keepdim=True) == action
            estimates.append(torch.cat([same, *(head(hidden).gather(1, action).sigmoid()
                                                 for head in model.heads)], 1))
        values = torch.cat(estimates).cpu().numpy()
        for j, h in enumerate(HORIZONS):
            valid = labels[:, j+2].astype(bool)
            same = values[:, 0].astype(bool)
            for group, mask in (("all", valid), ("same", valid & same), ("other", valid & ~same)):
                stats.append(dict(name=name, horizon=h, group=group,
                                  **metrics(labels[mask, j], values[mask, 1+j])))
        print(name, n, "labels verified", flush=True)
        del model, shared, state, data, side, labels, estimates
    write_csv(PUBLIC/"replay-audit.csv", stats)
    p.wait("最終 Replay 100万件の照合完了", "テスト・報告へ")
