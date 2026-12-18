"""Training-only reward changes. Evaluation always uses the unmodified game."""
import gymnasium as gym
import numpy as np
import torch

from .cnn import CNNTrainer, PackedReplay, pack_into
from .observations import BoardObservation


def packed_key(obs):
    row = np.empty(101, dtype=np.uint8)
    pack_into(row, obs)
    return row.tobytes()


def learning_reward(rule, game_reward, revisit):
    if game_reward:
        return game_reward
    # R1 applies on every successful non-food step, including a timeout.
    return rule["move"] or (rule["revisit"] if revisit else 0.0)


class RewardHistory(gym.Wrapper):
    """Keep complete keys, not digests. Replaying the active episode rebuilds the set."""

    def __init__(self, env, rule):
        super().__init__(env)
        self.rule = rule

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.seen = {packed_key(obs)} if self.rule["revisit"] else set()
        self.game_return = 0.0
        self.revisits = 0
        return obs, info

    def step(self, action):
        obs, original, terminated, truncated, info = self.env.step(action)
        revisit = False
        if self.rule["revisit"] and original >= 0:
            key = packed_key(obs)
            if original > 0:
                self.seen.clear()
            revisit = key in self.seen
            self.seen.add(key)
            self.revisits += int(revisit)
        self.game_return += original
        info.update(game_reward=original, game_return=self.game_return)
        if self.rule["revisit"]:
            info["o2_revisits"] = self.revisits
        return obs, learning_reward(self.rule, original, revisit), terminated, truncated, info


class RewardReplay(PackedReplay):
    """V2 retains the v1 prefix, two alignment bytes and the float32 TD reward."""

    row_bytes = 212

    def __init__(self, capacity):
        super().__init__(capacity)
        self.rewards = self.data[:, 208:212].view(np.float32).reshape(-1)

    def add(self, obs, action, reward, next_obs, terminated, truncated, *, game_reward):
        index = self.total % len(self.data)
        super().add(obs, action, game_reward, next_obs, terminated, truncated)
        self.rewards[index] = reward

    def tensors(self, batch):
        obs, following, actions, _, ended = super().tensors(batch)
        return obs, following, actions, batch[:, 208:212].view(torch.float32).flatten(), ended


class RewardTrainer(CNNTrainer):
    buffer_type = RewardReplay

    def wrapper(self, env):
        return RewardHistory(BoardObservation(env), self.config["reward_rule"])

    def _record(self, action, reward, next_obs, terminated, truncated, info):
        self.buffer.add(self.obs, action, reward, next_obs, terminated, truncated,
                        game_reward=info["game_reward"])
        return reward

    def checkpoint_extra(self):
        # Store sorted lossless keys as hex for weights_only=True compatibility.
        return dict(replay_version=2, visited=[k.hex() for k in sorted(self.env.seen)],
                    revisits=self.env.revisits, game_return=self.env.game_return)
