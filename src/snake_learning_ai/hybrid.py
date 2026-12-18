"""Wide DDQN with privileged, acquisition-time O1 features (no action mask)."""
from copy import deepcopy
from functools import partial
from importlib.resources import files
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from .cnn import CNNInference, CNNTrainer, PackedReplay, cnn_network, pack_into
from .observations import BoardObservation, FeatureObservation
from .phase3 import load_state, read
from .phase4 import SEEDS, config_for
from .protocol import load_protocol

DESIGN = read(files("snake_learning_ai").joinpath("configs", "phase51.json"))
BOARD = 7 * 20 * 20


def hybrid_config(method):
    config = deepcopy(config_for(DESIGN["method"]))
    width = DESIGN["features"][method]
    config.update(observation=method, features=width, seeds=SEEDS)
    config["architecture"]["linear"][0] += width
    return config


class HybridObservation(gym.ObservationWrapper, gym.utils.RecordConstructorArgs):
    """Flat transport format for a single contiguous host-to-device copy."""

    def __init__(self, env, width):
        if width not in (3, 11):
            raise ValueError(width)
        gym.utils.RecordConstructorArgs.__init__(self, width=width)
        super().__init__(env)
        self.board = BoardObservation(env)
        self.o1 = FeatureObservation(env)
        self.width = width
        if self.board.observation_space.shape != (7, 20, 20):
            raise ValueError("Hybrid replay expects a 20 by 20 board")
        low = np.concatenate((np.zeros(BOARD, np.float32), self.o1.observation_space.low[:width]))
        self.observation_space = gym.spaces.Box(low, np.ones_like(low), dtype=np.float32)

    def observation(self, observation):
        planes = self.board.observation(observation)
        features = self.o1.observation(observation)
        return np.concatenate((planes.ravel(), features[:self.width]))


class HybridNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        model = cnn_network(config)
        self.encoder = model[:-3]  # through Flatten, before the two Linear layers
        self.head = model[-3:]

    def forward(self, x):
        encoded = self.encoder(x[:, :BOARD].reshape(-1, 7, 20, 20))
        return self.head(torch.cat((encoded, x[:, BOARD:]), dim=1))


class HybridReplay(PackedReplay):
    """Preserve the 206-byte PackedReplay prefix and append two float32 vectors."""

    def __init__(self, capacity, width):
        super().__init__(0)
        self.width = width
        self.data = np.zeros((capacity, 206 + 8 * width), np.uint8)

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        if reward not in (-1, 0, 1):
            raise ValueError("Expected the v1 reward values")
        row = self.data[self.total % len(self.data)]
        start = perf_counter()
        pack_into(row[:101], obs[:BOARD].reshape(7, 20, 20))
        pack_into(row[101:202], next_obs[:BOARD].reshape(7, 20, 20))
        row[202:206] = action, int(reward) + 1, terminated, truncated
        features = row[206:].view(np.float32).reshape(2, self.width)
        features[0] = obs[BOARD:]
        features[1] = next_obs[BOARD:]
        self.encode_seconds += perf_counter() - start
        self.total += 1

    def tensors(self, batch):
        obs, nxt, actions, rewards, terminated = super().tensors(batch[:, :206])
        # 206 is not float-aligned. Force an aligned copy even for a one-row batch.
        features = batch[:, 206:].clone(memory_format=torch.contiguous_format).view(torch.float32)
        current = torch.cat((obs.flatten(1), features[:, :self.width]), dim=1)
        following = torch.cat((nxt.flatten(1), features[:, self.width:]), dim=1)
        return current, following, actions, rewards, terminated


class HybridTrainer(CNNTrainer):
    build_network = HybridNetwork

    def __init__(self, algorithm, seed, config, device):
        self.observation_type = config["observation"]
        width = DESIGN["features"][self.observation_type]
        self.wrapper = partial(HybridObservation, width=width)
        self.buffer_type = partial(HybridReplay, width=width)
        super().__init__(algorithm, seed, config, device)


class HybridAgent:
    def __init__(self, path, device):
        state = load_state(path)
        self.name = state["name"]
        self.steps = state["transition"]
        self.seed = state["seed"]
        self.protocol = load_protocol()
        self.config = state["config"]
        if self.config != hybrid_config(self.name.split("-")[0]) or self.seed != SEEDS[self.name[-1]]:
            raise ValueError("Unexpected hybrid model")
        self.wrapper = partial(HybridObservation, width=self.config["features"])
        self.online = HybridNetwork(self.config)
        self.online.load_state_dict(state["online"])
        self.online.to(device).eval().requires_grad_(False)
        self.greedy = CNNInference(self.online, device)
