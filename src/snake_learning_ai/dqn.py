"""Single-environment DQN and Double DQN with transition-exact recovery."""

import json
import math
import os
from copy import deepcopy
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .observations import FeatureObservation
from .protocol import load_protocol


def settings() -> dict:
    path = files("snake_learning_ai").joinpath("configs", "training-v1.json")
    return json.loads(path.read_text(encoding="utf-8"))


def epsilon(completed: int, config: dict) -> float:
    remaining = max(0.0, 1 - completed / config["decay_steps"])
    return config["epsilon_end"] + (config["epsilon_start"] - config["epsilon_end"]) * remaining


def network(config: dict) -> nn.Sequential:
    inputs, hidden1, hidden2, outputs = config["architecture"]
    return nn.Sequential(
        nn.Linear(inputs, hidden1), nn.ReLU(),
        nn.Linear(hidden1, hidden2), nn.ReLU(),
        nn.Linear(hidden2, outputs),
    )


@torch.no_grad()
def td_target(rewards, terminated, target_q, gamma, online_q=None):
    if online_q is None:
        bootstrap = target_q.amax(dim=1)
    else:
        choices = online_q.argmax(dim=1, keepdim=True)
        bootstrap = target_q.gather(1, choices).squeeze(1)
    return rewards + gamma * bootstrap.masked_fill(terminated, 0.0)


class ReplayBuffer:
    """One contiguous row per transition. Keep the actual next O1 even at timeouts."""

    def __init__(self, capacity: int):
        self.data = np.zeros((capacity, 26), dtype=np.float32)
        self.total = 0

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        row = self.data[self.total % len(self.data)]
        row[:11] = obs
        row[11:22] = next_obs
        row[22:] = action, reward, terminated, truncated
        self.total += 1

    def sample(self, rng, size, device):
        indices = rng.integers(min(self.total, len(self.data)), size=size)
        return torch.from_numpy(self.data[indices]).to(device)

    def snapshot(self):
        return torch.from_numpy(self.data[:self.total])

    def tensors(self, batch):
        return batch[:, :11], batch[:, 11:22], batch[:, 22:23].long(), batch[:, 23], batch[:, 24].bool()


class Trainer:
    observation_type = "O1"
    wrapper = FeatureObservation
    buffer_type = ReplayBuffer
    build_network = staticmethod(network)

    def __init__(self, algorithm: str, seed: int, config: dict, device: str):
        if algorithm not in ("DQN", "DDQN"):
            raise ValueError(algorithm)
        self.algorithm = algorithm
        self.seed = seed
        self.config = config
        self.device = device
        self.protocol = load_protocol()
        if config["protocol"] != self.protocol.settings["protocol_id"] or config["observation"] != self.observation_type:
            raise ValueError("Unexpected observation or evaluation protocol")
        self.env = self.wrapper(self.protocol.make_env())
        self.seed_range = self.protocol.seeds("training")
        self.rngs = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3)]
        self.episodes, self.explore, self.sampling = self.rngs
        torch.manual_seed(seed)
        self.online = self.build_network(config).to(device)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config["learning_rate"], fused=True)
        self.buffer = self.buffer_type(config["capacity"])
        self.updates = 0
        self.completed_episodes = 0
        self._reset_episode()

    @property
    def steps(self):
        return self.buffer.total

    def _reset_episode(self):
        self.episode_seed = int(self.episodes.integers(self.seed_range.start, self.seed_range.stop))
        self.obs, _ = self.env.reset(seed=self.episode_seed)
        self.actions = []
        self.episode_return = 0.0

    def _random_action(self):
        return int(self.explore.integers(3))

    def _next_online(self, next_obs, batch):
        return self.online(next_obs)

    def _gradients(self, batch):
        config = self.config
        obs, next_obs, actions, rewards, terminated = self.buffer.tensors(batch)
        with torch.no_grad():
            target_q = self.target(next_obs)
            online_q = self._next_online(next_obs, batch) if self.algorithm == "DDQN" else None
            expected = td_target(rewards, terminated, target_q, config["gamma"], online_q)
        predicted = self.online(obs).gather(1, actions).squeeze(1)
        loss = nn.functional.huber_loss(predicted, expected)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.online.parameters(), config["max_grad_norm"])
        return loss.detach(), predicted.detach().mean(), norm

    def _update(self):
        batch = self.buffer.sample(self.sampling, self.config["batch_size"], self.device)
        metrics = tuple(value.item() for value in self._gradients(batch))
        if not all(map(math.isfinite, metrics)):
            raise FloatingPointError(f"Nonfinite loss, Q or gradient at step {self.steps}")
        self.optimizer.step()
        self.updates += 1
        return metrics

    @torch.no_grad()
    def greedy(self, obs):
        return self.online(torch.from_numpy(obs).to(self.device)).argmax().item()

    def _record(self, action, reward, next_obs, terminated, truncated, info):
        self.buffer.add(self.obs, action, reward, next_obs, terminated, truncated)
        return reward

    def advance(self, until: int, *, progress=None):
        config = self.config
        finished = []
        losses = []
        while self.steps < until:
            if self.explore.random() < epsilon(self.steps, config):
                action = self._random_action()
            else:
                action = self.greedy(self.obs)
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            reward = self._record(action, reward, next_obs, terminated, truncated, info)
            self.actions.append(action)
            self.episode_return += reward
            self.obs = next_obs
            step = self.steps
            if step >= config["learning_starts"] and step % config["update_interval"] == 0:
                losses.append(self._update())
            if step % config["target_interval"] == 0:
                self.target.load_state_dict(self.online.state_dict())
            if terminated or truncated:
                self.completed_episodes += 1
                finished.append(dict(info, episode=self.completed_episodes, transition=step,
                                     episode_reward=self.episode_return))
                self._reset_episode()
            if progress is not None and (step % 32 == 0 or step == until):
                progress.tick(step, self.updates)
        return finished, losses

    def identity(self):
        return (self.algorithm, self.seed, self.config, self.protocol.settings, self.device)

    def checkpoint_extra(self):
        return {}

    def validate_extra(self, state):
        if any(state.get(key) != value for key, value in self.checkpoint_extra().items()):
            raise ValueError("Checkpoint extension mismatch")

    def save(self, path: Path):
        state = {
            "identity": self.identity(), "steps": self.steps, "updates": self.updates,
            "completed_episodes": self.completed_episodes, "episode_seed": self.episode_seed,
            "actions": self.actions, "episode_return": self.episode_return,
            "online": self.online.state_dict(), "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(), "buffer": self.buffer.snapshot(),
            "generators": [rng.bit_generator.state for rng in self.rngs],
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if self.device == "cuda" else None,
        }
        state.update(self.checkpoint_extra())
        tmp = path.with_suffix(".partial")
        torch.save(state, tmp)
        os.replace(tmp, path)

    def restore(self, path: Path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["identity"] != self.identity():
            raise ValueError("Checkpoint configuration mismatch")
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.buffer.total = state["steps"]
        self.buffer.data[:self.steps] = state["buffer"].numpy()
        self.updates = state["updates"]
        self.completed_episodes = state["completed_episodes"]
        self.episode_seed = state["episode_seed"]
        self.actions = state["actions"]
        self.episode_return = state["episode_return"]
        # Rebuild the body order, food RNG and timeout counter from the active episode alone.
        self.obs, _ = self.env.reset(seed=self.episode_seed)
        for action in self.actions:
            self.obs, _, terminated, truncated, _ = self.env.step(action)
            if terminated or truncated:
                raise ValueError("Checkpoint contains a finished active episode")
        self.validate_extra(state)
        for rng, saved in zip(self.rngs, state["generators"], strict=True):
            rng.bit_generator.state = saved
        torch.set_rng_state(state["torch_rng"])
        if self.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
