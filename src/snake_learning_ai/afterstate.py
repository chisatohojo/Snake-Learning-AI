"""Pre-draw afterstates. Neither the scalar nor the batched transition reads an RNG."""
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .cnn import CNNTrainer, PackedReplay, cnn_network, pack_into
from .order import LEVELS, OrderObservation, pack_links
from .phase4 import config_for

GAMMA = 0.99
CHANNELS = {"AS1": 7, "AS2": 8}
DELTAS = (-20, 1, 20, -1)
TURNS = (0, -1, 1)


def settings(method, seed):
    cfg = deepcopy(config_for("C"))
    cfg["architecture"]["convolutions"][0][0] = CHANNELS[method]
    cfg["architecture"]["linear"][-1] = 1
    return dict(cfg, method=method, observation="Afterstate", replay_schema="z-links-v1",
                steps=200000, seeds={"pilot": seed})


def initialized(config):
    base = deepcopy(config)
    base["architecture"]["convolutions"][0][0] = 7
    model = cnn_network(base)
    if config["method"] == "AS1":
        return model
    with torch.random.fork_rng(devices=[]):
        extended = cnn_network(config)
    weights = model.state_dict()
    weights["0.weight"] = F.pad(weights["0.weight"], (0, 0, 0, 0, 0, 1))
    extended.load_state_dict(weights)
    return extended


@dataclass
class Branch:
    planes: np.ndarray
    reward: int
    terminated: bool
    truncated: bool
    hunger: int
    reason: str | None


def candidate(obs, hunger, action):
    """One exact deterministic move on O2+order. Collision leaves the old board intact."""
    direction = (int(obs[3:7, 0, 0].argmax()) + TURNS[action]) % 4
    head = int(obs[0].argmax())
    dest = head + DELTAS[direction]
    z = obs.copy()
    if not 0 <= dest < 400 or (direction % 2 and dest//20 != head//20):
        return Branch(z, -1, True, False, hunger, "wall_collision")
    order = obs[7].ravel()
    if order[dest] > LEVELS[1]:
        return Branch(z, -1, True, False, hunger, "self_collision")
    ate = int(obs[2].flat[dest])
    n = int(np.count_nonzero(order)) + ate
    z[3:7].fill(0)
    z[3+direction].fill(1)
    z[0].flat[head] = 0
    z[0].flat[dest] = 1
    z[1].flat[head] = 1
    if ate:
        z[2].fill(0)
    else:
        z[1].ravel()[order == LEVELS[1]] = 0
        z[7] = LEVELS[np.maximum(np.rint(obs[7]*400).astype(np.int32)-1, 0)]
    z[7].flat[dest] = LEVELS[n]
    hunger = 0 if ate else hunger+1
    reason = "board_filled" if n == 400 else "no_food_limit" if hunger == 400 else None
    return Branch(z, ate, n == 400, hunger == 400, hunger, reason)


def candidates(obs, hunger, actions=(0, 1, 2)):
    return [candidate(obs, hunger, action) for action in actions]


def scores(reward, terminal, u):
    return reward + GAMMA * torch.where(terminal, 0., u)


def select_next(reward, terminal, online):
    return scores(reward, terminal, online).argmax(1, keepdim=True)


def teacher(reward, terminal, chosen, target):
    return scores(reward.gather(1, chosen), terminal.gather(1, chosen), target).flatten()


def value_loss(predicted, expected, valid):
    per_sample = F.huber_loss(predicted.flatten(), expected.detach(), reduction="none")
    return per_sample.masked_fill(~valid, 0).sum()/valid.sum().clamp_min(1)


class AfterReplay(PackedReplay):
    """101 B z + 2 B actual food + 100 B path + 2 B hunger + 4 B transition."""
    row_bytes = 209

    def __init__(self, capacity):
        super().__init__(capacity)
        self.tables = None

    def add(self, following, hunger, action, reward, terminated, truncated):
        start = perf_counter()
        row = self.data[self.total % len(self.data)]
        if reward not in (-1, 0, 1):
            raise ValueError("Only R0")
        food = int(following[2].argmax()) if following[2].any() else 65535
        z = following[:7]
        if reward == 1:
            z = z.copy()
            z[2].fill(0)
        pack_into(row[:101], z)
        row[101:103] = food & 255, food >> 8
        row[103:203] = pack_links(following[7])
        row[203:] = hunger & 255, hunger >> 8, action, int(reward) & 255, terminated, truncated
        self.total += 1
        self.encode_seconds += perf_counter()-start

    def decode(self, batch):
        device = batch.device
        if self.tables is None or self.tables[0].device != device:
            codes = (np.arange(256)[:, None] >> np.array([6, 4, 2, 0])) & 3
            self.tables = tuple(torch.as_tensor(a, device=device) for a in (
                np.array(DELTAS)[codes], LEVELS, np.arange(400), np.array(TURNS), np.array(DELTAS)))
            self._bits = self._bits.to(device)
            self._directions = self._directions.to(device)
        offsets, levels, cells, _, _ = self.tables
        bits = self._bits[batch[:, :100].long()].reshape(-1, 2, 400)
        board = bits[:, 0]+2*bits[:, 1]
        start = (board == 1).long().argmax(1, keepdim=True)
        length = (board == 2).sum(1, keepdim=True)+1
        path = offsets[batch[:, 103:203].long()].flatten(1)[:, :399].cumsum(1)
        position = torch.cat((start, start+path), 1)
        value = (length-cells).clamp_min(0)
        rank = torch.zeros((len(batch), 401), dtype=torch.long, device=device)
        rank.scatter_(1, position.masked_fill(value == 0, 400), value)
        direction = batch[:, 100].long()
        z = torch.cat((torch.stack((board == 1, board == 2, board == 3), 1),
                       self._directions[direction, :, None].expand(-1, -1, 400),
                       levels[rank[:, None, :400]]), 1).view(-1, 8, 20, 20)
        # Only next_candidates sees the sampled food location.
        return z, rank[:, :400], start, length, direction

    def next_candidates(self, decoded, batch, channels):
        """Expand the three actions of s' on-device, without any lookahead past the draw."""
        _, rank, head, length, direction = decoded
        _, levels, cells, turns, deltas = self.tables
        food = batch[:, 101:102].long()+256*batch[:, 102:103].long()
        d = (direction[:, None]+turns) % 4
        dest = head+deltas[d]
        invalid = (dest < 0) | (dest >= 400) | ((d % 2 == 1) & (dest//20 != head//20))
        hit = invalid | (rank.gather(1, dest.clamp(0, 399)) > 1)
        ate = (dest == food) & ~hit
        end = hit | (ate & (length == 399))
        reward = ate.float()-hit.float()
        d = torch.where(hit, direction[:, None], d)
        new_head = torch.where(hit, head, dest)
        mask = cells == new_head[..., None]
        # All non-growing old ranks decrease by one. The new head overrides the vacated tail.
        shifted = (rank[:, None, :] - (~(ate | hit)).long()[..., None]).clamp_min(0)
        body = (shifted > 0) & ~mask
        apple = (cells == food[:, :, None]) & ~ate[..., None]
        parts = [torch.stack((mask, body, apple), 2),
                 self._directions[d, :, None].expand(-1, -1, -1, 400)]
        if channels == 8:
            new_rank = torch.where(mask, (length+ate.long())[..., None], shifted)
            parts.append(levels[new_rank].unsqueeze(2))
        return torch.cat(parts, 2).reshape(-1, 3, channels, 20, 20), reward, end

    def tensors(self, batch, channels=8):
        decoded = self.decode(batch)
        return decoded[0][:, :channels], *self.next_candidates(decoded, batch, channels)


class Scorer:
    """Direct inference and value decomposition. All three actions stay eligible."""

    def __init__(self, model, device, game=None):
        self.model, self.device, self.game = model, device, game
        self.channels = model[0].in_channels
        self.graph = None
        self.calls = 0

    @torch.no_grad()
    def infer(self, branches):
        x = torch.from_numpy(np.stack([b.planes[:self.channels] for b in branches]))
        if self.device == "cpu":
            return self.model(x).flatten().numpy()
        if self.graph is None:
            self.input = x.to(self.device)
            for _ in range(3):
                self.model(self.input)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self.model(self.input).flatten()
        self.input.copy_(x)
        self.graph.replay()
        return self.output.cpu().numpy()

    def __call__(self, obs):
        branches = candidates(obs, self.game().steps_without_food)
        self.calls += 1
        return int(np.argmax(evaluate_branches(branches, self.infer(branches))))


def evaluate_branches(branches, values):
    return np.array([b.reward if b.terminated else b.reward + np.float32(GAMMA)*u
                     for b, u in zip(branches, values, strict=True)], dtype=np.float32)


class AfterTrainer(CNNTrainer):
    observation_type = "Afterstate"
    wrapper = OrderObservation
    buffer_type = AfterReplay
    build_network = staticmethod(initialized)

    def inference_type(self, model, device):
        return Scorer(model, device, lambda: self.env.unwrapped._game)

    def __init__(self, method, seed, device="cuda", config=None):
        super().__init__("DDQN", seed, config or settings(method, seed), device)
        self.channels = CHANNELS[method]
        self.skipped = self.valid = self.attempts = 0

    def _record(self, action, reward, next_obs, terminated, truncated, info):
        self.buffer.add(next_obs, info["steps_without_food"], action, reward, terminated, truncated)
        return reward

    def checkpoint_extra(self):
        return dict(schema="z-links-v1", calls=self.greedy.calls, valid=self.valid,
                    skipped=self.skipped, attempts=self.attempts)

    def validate_extra(self, state):
        if state["schema"] != "z-links-v1" or state["attempts"] != state["updates"]+state["skipped"]:
            raise ValueError("Inconsistent afterstate checkpoint")
        if getattr(self, "_loading", False):
            self._pending = state["calls"], state["valid"], state["skipped"], state["attempts"]
        else:
            super().validate_extra(state)

    def restore(self, path):
        # CNNTrainer replaces the inference graph on restore; restore counters afterwards.
        self._loading = True
        try:
            super().restore(path)
        finally:
            self._loading = False
        self.greedy.calls, self.valid, self.skipped, self.attempts = self._pending
        del self._pending

    def _gradients(self, batch):
        z, following, reward, done = self.buffer.tensors(batch, self.channels)
        with torch.no_grad():
            online = self.online(following.flatten(0, 1)).view(-1, 3)
            chosen = select_next(reward, done, online)
            selected = following.gather(1, chosen[:, :, None, None, None].expand(
                -1, 1, self.channels, 20, 20)).squeeze(1)
            y = teacher(reward, done, chosen, self.target(selected))
        pred = self.online(z)
        valid = batch[:, 207] == 0
        loss = value_loss(pred, y, valid)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.config["max_grad_norm"])
        return loss.detach(), (pred.detach().flatten()*valid).sum()/valid.sum(), norm

    def _update(self):
        # Inspect the sampled CPU flags before graph replay. Adam must not step on empty batches.
        sample = self.buffer.sample(self.sampling, self.config["batch_size"], "cpu")
        valid = int(np.count_nonzero(sample.numpy()[:, 207] == 0))
        self.attempts += 1
        self.valid += valid
        if not valid:
            self.skipped += 1
            return None
        if self.device == "cpu" or self._warmup:
            self._warmup = max(0, self._warmup-1)
            metrics = torch.stack(self._gradients(sample.to(self.device)))
            self.optimizer.step()
        else:
            if self._graph is None:
                self._batch = sample.to(self.device)
                self._graph = torch.cuda.CUDAGraph()
                self.optimizer.zero_grad(set_to_none=True)
                with torch.cuda.graph(self._graph):
                    self._metrics = torch.stack(self._gradients(self._batch))
                    self.optimizer.step()
            self._batch.copy_(sample)
            self._graph.replay()
            metrics = self._metrics
        result = metrics.tolist()
        if not np.isfinite(result).all():
            raise FloatingPointError(f"Afterstate update {self.steps} is nonfinite")
        self.updates += 1
        return result
