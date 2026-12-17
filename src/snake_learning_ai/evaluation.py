"""Run an episode and export game metrics independently of learning rewards."""

import csv
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from time import perf_counter

import gymnasium as gym


@dataclass(frozen=True)
class EpisodeResult:
    food_eaten: int
    length: int
    occupancy: float
    steps: int
    survival_steps: int
    end_reason: str
    won: bool
    seed: int
    duration_seconds: float

    @classmethod
    def from_info(cls, info: dict, *, terminated: bool, duration_seconds: float) -> "EpisodeResult":
        return cls(
            food_eaten=info["food_eaten"],
            length=info["length"],
            occupancy=info["occupancy"],
            steps=info["steps"],
            survival_steps=info["survival_steps"],
            end_reason=info["end_reason"] or ("external_termination" if terminated else "external_truncation"),
            won=info["won"],
            seed=info["seed"],
            duration_seconds=duration_seconds,
        )


def evaluate_episode(env: gym.Env, policy: Callable[[dict], int], *, seed: int) -> EpisodeResult:
    start = perf_counter()
    observation, _ = env.reset(seed=seed)
    while True:
        observation, _, terminated, truncated, info = env.step(policy(observation))
        if terminated or truncated:
            return EpisodeResult.from_info(
                info, terminated=terminated,
                duration_seconds=perf_counter() - start,
            )


def write_results(
    results: Iterable[EpisodeResult], *, csv_path: Path | None = None, json_path: Path | None = None
) -> None:
    if csv_path is not None and json_path is not None and csv_path.resolve() == json_path.resolve():
        raise ValueError("CSV and JSON outputs must use different paths")
    rows = [asdict(result) for result in results]
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=[field.name for field in fields(EpisodeResult)])
            writer.writeheader()
            writer.writerows(rows)
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
