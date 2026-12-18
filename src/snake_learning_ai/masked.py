"""Three-bit masks for relative actions. Only O2 goes through the wide CNN."""
from functools import partial
from importlib.resources import files

import gymnasium as gym
import torch

from .cnn import CNNInference, CNNTrainer, PackedReplay
from .observations import BoardObservation
from .phase3 import read
from .phase4 import SEEDS, config_for
from .phase43 import ALL, board_mask, exact_mask, pick

DESIGN = read(files("snake_learning_ai").joinpath("configs", "phase52.json"))
ACTIONS = tuple(tuple(a for a in range(3) if (bits or ALL) & (1 << a)) for bits in range(8))


def masked_config(method):
    return dict(config_for(DESIGN["method"]), seeds=SEEDS,
                training_mask=DESIGN["training_masks"][method])


class MaskedObservation(gym.ObservationWrapper):
    def __init__(self, env, mode):
        if mode not in ("M1", "M2"):
            raise ValueError(mode)
        super().__init__(env)
        self.mode = mode
        self.encoder = BoardObservation(env)
        self.observation_space = gym.spaces.Tuple((self.encoder.observation_space, gym.spaces.Discrete(8)))

    def observation(self, observation):
        board = self.encoder.observation(observation)
        bits = board_mask(board) if self.mode == "M1" else exact_mask(self.unwrapped._game)
        return board, bits


class MaskedReplay(PackedReplay):
    row_bytes = 208

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        board, current = obs
        following, nxt = next_obs
        if action not in ACTIONS[current]:
            raise ValueError("Action excluded by training mask")
        self.data[self.total % len(self.data), 206:] = current, nxt
        super().add(board, action, reward, following, terminated, truncated)


def masked_values(q, bits):
    """Mask online Q only. Empty candidate sets keep all three actions."""
    blocked = torch.stack([(bits & bit) == 0 for bit in (1, 2, 4)], dim=1)
    return q.masked_fill(blocked & (bits[:, None] != 0), -torch.inf)


class MaskedInference(CNNInference):
    def __call__(self, obs):
        board, bits = obs
        raw = super().__call__(board)
        if not bits or bits & (1 << raw):
            return raw
        return pick(self.last_q[0].tolist(), bits)


class MaskedTrainer(CNNTrainer):
    inference_type = MaskedInference
    buffer_type = MaskedReplay

    def __init__(self, algorithm, seed, config, device):
        if algorithm != "DDQN":
            raise ValueError(algorithm)
        self.wrapper = partial(MaskedObservation, mode=config["training_mask"])
        super().__init__(algorithm, seed, config, device)

    def _random_action(self):
        choices = ACTIONS[self.obs[1]]
        return choices[int(self.explore.integers(len(choices)))]

    def _next_online(self, next_obs, batch):
        return masked_values(self.online(next_obs), batch[:, 207])
