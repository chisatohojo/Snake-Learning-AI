"""O2 replay codec and DDQN with a convolutional encoder."""

import json
import math
from importlib.resources import files
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .dqn import ReplayBuffer, Trainer, settings
from .observations import BoardObservation


def experiment():
    path = files("snake_learning_ai").joinpath("configs", "phase3.json")
    return json.loads(path.read_text(encoding="utf-8"))


def cnn_settings():
    return {**settings(), **experiment()["cnn"]}


def cnn_network(config):
    layers = []
    architecture = config["architecture"]
    for inputs, outputs, kernel, stride, padding in architecture["convolutions"]:
        layers.extend([nn.Conv2d(inputs, outputs, kernel, stride, padding), nn.ReLU()])
    features, hidden, actions = architecture["linear"]
    layers.extend([nn.Flatten(), nn.Linear(features, hidden), nn.ReLU(), nn.Linear(hidden, actions)])
    model = nn.Sequential(*layers)
    if config.get("channels_last"):
        model.to(memory_format=torch.channels_last)
    return model


def pack_into(row, planes):
    """First 50 bytes store low bits, next 50 store high bits, then direction."""
    head, body, food = planes[:3]
    row[:50] = np.packbits(np.logical_or(head, food))
    row[50:100] = np.packbits(np.logical_or(body, food))
    row[100] = planes[3:, 0, 0].argmax()


class PackedReplay(ReplayBuffer):
    """Two 101-byte O2 states followed by action, signed reward and two end flags."""

    def __init__(self, capacity):
        self.data = np.zeros((capacity, 206), dtype=np.uint8)
        self.total = 0
        self.encode_seconds = 0.0
        self._bits = torch.from_numpy(np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1))
        self._directions = torch.eye(4)

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        row = self.data[self.total % len(self.data)]
        start = perf_counter()
        pack_into(row[:101], obs)
        pack_into(row[101:202], next_obs)
        self.encode_seconds += perf_counter() - start
        if reward not in (-1, 0, 1):
            raise ValueError("Expected the v1 reward values")
        row[202:] = action, int(reward) + 1, terminated, truncated
        self.total += 1

    def tensors(self, batch):
        if self._bits.device != batch.device:
            self._bits = self._bits.to(batch.device)
            self._directions = self._directions.to(batch.device)
        states = batch[:, :202].reshape(-1, 101)
        bits = self._bits[states[:, :100].long()].view(-1, 2, 20, 20)
        cells = bits[:, 0] + 2 * bits[:, 1]
        masks = torch.stack((cells == 1, cells == 2, cells == 3), dim=1)
        direction = self._directions[states[:, 100].long()]
        planes = torch.cat((masks, direction[:, :, None, None].expand(-1, -1, 20, 20)), dim=1)
        return (planes[::2], planes[1::2], batch[:, 202:203].long(),
                batch[:, 203].float() - 1, batch[:, 204].bool())


class CNNInference:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.graph = None

    @torch.no_grad()
    def __call__(self, obs):
        sample = torch.from_numpy(obs).unsqueeze(0)
        if self.device == "cpu":
            return self.model(sample).argmax().item()
        if self.graph is None:
            self.image = sample.to(self.device)
            for _ in range(3):
                self.model(self.image)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.action = self.model(self.image).argmax()
        self.image.copy_(sample)
        self.graph.replay()
        return self.action.item()


class CNNTrainer(Trainer):
    observation_type = "O2"
    wrapper = BoardObservation
    buffer_type = PackedReplay
    build_network = staticmethod(cnn_network)

    def __init__(self, algorithm, seed, config, device):
        super().__init__(algorithm, seed, config, device)
        if device == "cuda":
            self.optimizer.param_groups[0]["capturable"] = True
        self._graph = None
        self.greedy = CNNInference(self.online, device)
        self._warmup = 5

    def _update(self):
        if self.device == "cpu" or self._warmup:
            self._warmup = max(0, self._warmup - 1)
            return super()._update()
        # Graph capture records operations. Only replay advances Adam's step counter.
        sample = self.buffer.sample(self.sampling, self.config["batch_size"], "cpu")
        if self._graph is None:
            self._batch = sample.to(self.device)
            self._graph = torch.cuda.CUDAGraph()
            self.optimizer.zero_grad(set_to_none=True)
            with torch.cuda.graph(self._graph):
                self._metrics = torch.stack(self._gradients(self._batch))
                self.optimizer.step()
        self._batch.copy_(sample)
        self._graph.replay()
        metrics = tuple(self._metrics.tolist())
        if not all(map(math.isfinite, metrics)):
            raise FloatingPointError(f"Nonfinite CNN update at step {self.steps}")
        self.updates += 1
        return metrics

    def restore(self, path):
        super().restore(path)
        # Optimizer tensors have new addresses after loading.
        self._graph = None
        self.greedy = CNNInference(self.online, self.device)
        self._warmup = 5
