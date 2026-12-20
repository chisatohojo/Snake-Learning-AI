"""O2-Order uses privileged current body order. No rollout or future food."""
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from gymnasium import spaces

from .cnn import CNNTrainer, PackedReplay, cnn_network
from .observations import BoardObservation
from .phase4 import SEEDS, config_for

LEVELS = np.arange(401, dtype=np.float32) / 400
LINKS = np.zeros(41, dtype=np.uint8)
LINKS[[0, 21, 40, 19]] = np.arange(4)  # N,E,S,W (index = delta + 20)
POWERS = np.array([64, 16, 4, 1], np.uint8)


def settings():
    config = deepcopy(config_for("C"))
    config["architecture"]["convolutions"][0][0] = 8
    return dict(config, observation="O2-Order", seeds=SEEDS, replay_schema="order-links-v1")


class OrderObservation(BoardObservation):
    def __init__(self, env):
        super().__init__(env)
        if self.observation_space.shape != (7, 20, 20):
            raise ValueError("Order encoding requires 20x20")
        self.observation_space = spaces.Box(0, 1, (8, 20, 20), np.float32)

    def observation(self, observation):
        planes = super().observation(observation)
        body = self.unwrapped._game.snake
        for index, (x, y) in enumerate(body):
            planes[7, y, x] = LEVELS[len(body) - index]
        return planes


def pack_links(order):
    """Head -> tail, four 2-bit links per byte. O2 supplies the head and length."""
    flat = order.ravel()
    occupied = np.flatnonzero(flat)
    body = occupied[flat[occupied].argsort()[::-1]]
    codes = np.zeros(400, np.uint8)
    codes[:len(body)-1] = LINKS[20 + np.diff(body)]
    return codes.reshape(100, 4) @ POWERS


class OrderReplay(PackedReplay):
    row_bytes = 406

    def __init__(self, capacity):
        super().__init__(capacity)
        self._decode = None

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        row = self.data[self.total % len(self.data)]
        super().add(obs[:7], action, reward, next_obs[:7], terminated, truncated)
        start = perf_counter()
        row[206:306] = pack_links(obs[7])
        row[306:] = pack_links(next_obs[7])
        self.encode_seconds += perf_counter() - start

    def tensors(self, batch):
        obs, nxt, actions, rewards, ends = super().tensors(batch)
        device = batch.device
        if self._decode is None or self._decode[0].device != device:
            codes = (np.arange(256)[:, None] >> np.array([6, 4, 2, 0])) & 3
            offsets = np.array([-20, 1, 20, -1], np.int64)[codes]
            self._decode = (torch.tensor(offsets, device=device), torch.tensor(LEVELS, device=device),
                            torch.arange(400, device=device))
        offsets, levels, indices = self._decode
        planes = torch.stack((obs, nxt), 1).flatten(0, 1)
        links = batch[:, 206:].reshape(-1, 100).long()
        head = planes[:, 0].flatten(1).argmax(1, keepdim=True)
        length = planes[:, 1].sum((1, 2)).long().unsqueeze(1) + 1
        path = offsets[links].flatten(1)[:, :399].cumsum(1)
        positions = torch.cat((head, head + path), 1)
        order = length - indices
        # Padded positions write only zeros into a discarded sentinel column.
        channel = planes.new_zeros((len(planes), 401))
        channel.scatter_(1, positions.masked_fill(order <= 0, 400), levels[order.clamp_min(0)])
        result = torch.cat((planes, channel[:, :400].reshape(-1, 1, 20, 20)), 1)
        return result[::2], result[1::2], actions, rewards, ends


def initialized(config):
    base = cnn_network(config_for("C"))
    with torch.random.fork_rng(devices=[]):
        model = cnn_network(config)
    state = base.state_dict()
    state["0.weight"] = torch.nn.functional.pad(state["0.weight"], (0, 0, 0, 0, 0, 1))
    model.load_state_dict(state)
    return model


class OrderTrainer(CNNTrainer):
    observation_type = "O2-Order"
    wrapper = OrderObservation
    buffer_type = OrderReplay
    build_network = staticmethod(initialized)

    def __init__(self, seed, device="cuda", config=None):
        super().__init__("DDQN", seed, config or settings(), device)

    def checkpoint_extra(self):
        return {"replay_schema": "order-links-v1"}
