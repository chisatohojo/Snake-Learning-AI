"""Exploratory-policy labels for two action-conditional collision heads."""
from collections import deque

import numpy as np
import torch
from torch import nn

from .cnn import CNNTrainer, PackedReplay
from .dqn import td_target

HORIZONS = (10, 50)
COEFFICIENT = .1
SCHEMA = "packed-risk-v1"
METRICS = ("loss", "mean_q", "norm", "bce10", "bce50", "valid10", "valid50",
           "hits10", "hits50", "grad10", "grad50")


class RiskReplay(PackedReplay):
    """Sidecar indexed by absolute 1-based transition number, including pending suffix."""

    def __init__(self, capacity):
        super().__init__(capacity)
        self.serial = np.zeros(capacity, dtype=np.int64)
        self.episode = np.zeros(capacity, dtype=np.int64)
        self.labels = np.zeros((capacity, 4), dtype=np.uint8)  # y10, y50, valid10, valid50
        self.pending = deque()
        self.current = 1

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        i = self.total % len(self.data)
        super().add(obs, action, reward, next_obs, terminated, truncated)
        self.serial[i] = self.total
        self.episode[i] = self.current
        self.labels[i] = 0
        self.pending.append(self.total)
        while self.pending and self.pending[0] <= self.total-len(self.data):
            self.pending.popleft()
        for j, horizon in enumerate(HORIZONS):
            if len(self.pending) >= horizon:
                self._mark(self.pending[-horizon], j, reward == -1)
        if len(self.pending) == HORIZONS[-1]:
            self.pending.popleft()
        if terminated:
            for serial in self.pending:
                for j, horizon in enumerate(HORIZONS):
                    if self.total-serial+1 < horizon:
                        self._mark(serial, j, reward == -1)
        if terminated or truncated:
            self.current += 1
            self.pending.clear()

    def _mark(self, serial, j, collision):
        i = (serial-1) % len(self.data)
        if self.serial[i] != serial or self.episode[i] != self.current:
            raise ValueError("Stale label cursor")
        self.labels[i, j] = collision
        self.labels[i, j+2] = 1

    def sample(self, rng, size, device):
        indices = rng.integers(min(self.total, len(self.data)), size=size)
        batch = np.concatenate((self.data[indices], self.labels[indices]), axis=1)
        return torch.from_numpy(batch).to(device)

    def reconstruct(self, completed):
        """Validate legacy chronology. A truncated or unfinished short suffix stays missing."""
        n = min(len(self.data), self.total)
        if not n:
            self.current = completed+1
            return
        serials = np.arange(self.total-n+1, self.total+1)
        idx = (serials-1) % len(self.data)
        rows = self.data[idx]
        actions, rewards, term, trunc = rows[:, 202:206].T
        ended = (term | trunc).astype(bool)
        if (np.any(actions > 2) or np.any(rewards > 2) or np.any(term+trunc > 1)
                or np.any((rewards == 0) & (term != 1)) or np.any((rewards == 1) & (term == 1))
                or np.any((rewards != 1) & (trunc == 1))
                or np.any(rows[:, (100, 201)] > 3)):
            raise ValueError("Invalid archived flags or R0 rewards")
        for start in range(0, n, 8192):
            block = rows[start:start+8192]
            changed = np.any(block[:, :101] != block[:, 101:202], axis=1)
            apple = block[:, 101:151] & block[:, 151:201]
            taken = np.any((block[:, :50] & block[:, 50:100]) != apple, axis=1)
            clear = ~apple.any(axis=1)
            if (np.any(changed != (block[:, 203] != 0)) or np.any(taken != (block[:, 203] == 2))
                    or np.any(clear != ((block[:, 204] == 1) & (block[:, 203] == 2)))):
                raise ValueError("Inconsistent reward and packed observation")
        if np.any(np.any(rows[:-1, 101:202] != rows[1:, :101], axis=1) & ~ended[:-1]):
            raise ValueError("Discontinuous archived replay")
        ends = np.flatnonzero(ended)
        if len(ends) > completed:
            raise ValueError("Episode count mismatch")
        self.current = completed+1
        self.serial[idx] = serials
        positions = np.arange(n)
        which = np.searchsorted(ends, positions)
        self.episode[idx] = self.current-len(ends)+which
        last = np.append(ends, n-1)[which]
        terminal = term[last].astype(bool)
        collision = rewards[last] == 0
        for j, horizon in enumerate(HORIZONS):
            self.labels[idx, j] = collision & (last-positions < horizon)
            self.labels[idx, j+2] = terminal | (last-positions+1 >= horizon)
        begin = max(0, n-HORIZONS[-1]+1, int(ends[-1]+1) if len(ends) else 0)
        self.pending = deque(serials[begin:].tolist())

    def sidecar(self):
        return dict(labels=torch.from_numpy(self.labels), serial=torch.from_numpy(self.serial),
                    episode=torch.from_numpy(self.episode), pending=list(self.pending), current=self.current)


def heads(seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(9030000+seed)
        return nn.ModuleList(nn.Linear(128, 3) for _ in HORIZONS).to(device)


def selected_bce(logits, actions, labels):
    """No data-dependent indexing: graph-safe even with no valid labels."""
    selected = logits.gather(2, actions[:, None, :].expand(-1, 2, 1)).squeeze(2)
    targets, valid = labels.float().chunk(2, dim=1)
    count = valid.sum(0)
    raw = nn.functional.binary_cross_entropy_with_logits(selected, targets, reduction="none")
    return (raw*valid).sum(0)/count.clamp_min(1), count, (targets*valid).sum(0)


class RiskTrainer(CNNTrainer):
    buffer_type = RiskReplay
    coefficient = COEFFICIENT

    def __init__(self, algorithm, seed, config, device):
        super().__init__(algorithm, seed, config, device)
        self.heads = heads(seed, device)
        self.optimizer.add_param_group(dict(params=self.heads.parameters(), capturable=device == "cuda"))
        self.optimizer.register_load_state_dict_pre_hook(self._legacy_group)
        self.shared = self.online[:-1]
        self.parameters = [*self.online.parameters(), *self.heads.parameters()]

    @staticmethod
    def _legacy_group(optimizer, state):
        if len(state["param_groups"]) == 1:
            return dict(state, param_groups=[*state["param_groups"], optimizer.state_dict()["param_groups"][1]])

    def _gradients(self, batch):
        obs, nxt, actions, rewards, terminated = self.buffer.tensors(batch)
        with torch.no_grad():
            expected = td_target(rewards, terminated, self.target(nxt), self.config["gamma"], self.online(nxt))
        hidden = self.shared(obs)
        predicted = self.online[-1](hidden).gather(1, actions).squeeze(1)
        td = nn.functional.huber_loss(predicted, expected)
        logits = torch.stack([head(hidden) for head in self.heads], 1)
        bce, valid, hits = selected_bce(logits, actions, batch[:, 206:])
        self.optimizer.zero_grad(set_to_none=True)
        (td+self.coefficient*bce.sum()).backward()
        gradients = [torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in head.parameters()]))
                     for head in self.heads]
        norm = nn.utils.clip_grad_norm_(self.parameters, self.config["max_grad_norm"])
        return (td.detach(), predicted.detach().mean(), norm, *bce.detach(), *valid, *hits, *gradients)

    def restore(self, path):
        self.loading = True
        try:
            super().restore(path)
        finally:
            self.loading = False

    def model_extra(self):
        return dict(schema=SCHEMA, coefficient=self.coefficient, heads=self.heads.state_dict())

    def checkpoint_extra(self):
        return dict(**self.model_extra(), risk=self.buffer.sidecar())

    def validate_extra(self, state):
        if getattr(self, "loading", False):
            if "schema" not in state:
                if "risk" in state or "heads" in state or len(state["optimizer"]["param_groups"]) != 1:
                    raise ValueError("Incomplete hybrid checkpoint")
                self.buffer.reconstruct(self.completed_episodes)
                return
            if state["schema"] != SCHEMA or state["coefficient"] != self.coefficient:
                raise ValueError("Unknown auxiliary configuration")
            self.heads.load_state_dict(state["heads"])
            self.buffer.reconstruct(self.completed_episodes)
        torch.testing.assert_close(self.checkpoint_extra()["heads"], state["heads"],
                                   rtol=0, atol=0, check_device=False)
        extra = state["risk"]
        if state["schema"] != SCHEMA or state["coefficient"] != self.coefficient:
            raise ValueError("Wrong collision schema")
        for k, v in self.buffer.sidecar().items():
            if not (torch.equal(v, extra[k]) if torch.is_tensor(v) else v == extra[k]):
                raise ValueError(f"Incorrect replay sidecar: {k}")
