"""Run the baseline comparison and save results and representative replays."""

import csv
import json
import platform
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median, pstdev
from time import perf_counter

import gymnasium as gym
import numpy as np

from .evaluation import EpisodeResult
from .policies import POLICIES, PolicySpec, make_policy, policy_seed
from .protocol import EvaluationProtocol
from .replay import Replay

END_REASONS = ("wall_collision", "self_collision", "board_filled", "no_food_limit",
               "external_termination", "external_truncation")


def run_baseline(env: gym.Env, name: str, seed: int, *, record: bool = False) -> tuple[dict, list[int]]:
    start = perf_counter()
    observation, _ = env.reset(seed=seed)
    after_reset = perf_counter()
    env_seconds = after_reset - start
    policy = make_policy(name, env, episode_seed=seed)
    policy_seconds = perf_counter() - after_reset
    rewards = 0.0
    actions = []
    while True:
        start_policy = perf_counter()
        action = policy(observation)
        start_env = perf_counter()
        observation, reward, terminated, truncated, info = env.step(action)
        end_step = perf_counter()
        policy_seconds += start_env - start_policy
        env_seconds += end_step - start_env
        rewards += reward
        if record:
            actions.append(int(action))
        if terminated or truncated:
            episode = EpisodeResult.from_info(info, terminated=terminated, duration_seconds=end_step - start)
            return {
                "policy": name,
                "policy_seed": policy_seed(seed),
                **asdict(episode),
                "reward_total": rewards,
                "steps_per_food": episode.steps / episode.food_eaten if episode.food_eaten else None,
                "policy_seconds": policy_seconds,
                "env_seconds": env_seconds,
            }, actions


def summarize(name: str, rows: list[dict], *, spec: PolicySpec | None = None) -> dict:
    if spec is None:
        spec = POLICIES[name]
    scores = [row["food_eaten"] for row in rows]
    efficiency = [row["steps_per_food"] for row in rows if row["steps_per_food"] is not None]
    reasons = Counter(row["end_reason"] for row in rows)
    steps = sum(row["steps"] for row in rows)
    policy_seconds = sum(row["policy_seconds"] for row in rows)
    env_seconds = sum(row["env_seconds"] for row in rows)
    duration = sum(row["duration_seconds"] for row in rows)
    return {
        "policy": name,
        "name": spec.name,
        "information": spec.information,
        "privileged": spec.privileged,
        "episodes": len(rows),
        "score_mean": mean(scores),
        "score_median": median(scores),
        "score_stddev": pstdev(scores),
        "score_max": max(scores),
        "score_min": min(scores),
        "length_mean": mean(row["length"] for row in rows),
        "occupancy_mean": mean(row["occupancy"] for row in rows),
        "clear_rate": mean(row["won"] for row in rows),
        "survival_steps_mean": mean(row["survival_steps"] for row in rows),
        "steps_per_food_mean": mean(efficiency) if efficiency else None,
        "zero_score_episodes": len(rows) - len(efficiency),
        **{reason: reasons[reason] for reason in END_REASONS},
        "steps": steps,
        "policy_seconds": policy_seconds,
        "env_seconds": env_seconds,
        "duration_seconds": duration,
        "policy_steps_per_second": steps / policy_seconds,
        "env_steps_per_second": steps / env_seconds,
        "end_to_end_steps_per_second": steps / duration,
    }


def write_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    _write_json(path.with_suffix(".json"), rows)


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def representative_episode(rows: list[dict]) -> dict:
    median_score = median(row["food_eaten"] for row in rows)
    median_steps = median(row["steps"] for row in rows)
    return min(rows, key=lambda row: (
        abs(row["food_eaten"] - median_score), abs(row["steps"] - median_steps), row["seed"]
    ))


def _record_representative(env: gym.Env, name: str, rows: list[dict], directory: Path) -> dict:
    representative = representative_episode(rows)
    seed = representative["seed"]
    result, actions = run_baseline(env, name, seed, record=True)
    result_fields = ("food_eaten", "steps", "end_reason", "won")
    if any(result[field] != representative[field] for field in result_fields):
        raise RuntimeError(f"Representative replay did not reproduce {name} on seed {seed}")
    path = directory / "replays" / f"{name}-{seed}.json"
    Replay(seed, env.unwrapped.config, tuple(actions)).save(path)
    return {"policy": name, "seed": seed, "file": path.relative_to(directory).as_posix(),
            **{field: result[field] for field in result_fields}}


def run_comparison(
    protocol: EvaluationProtocol, output: Path, *, split: str = "comparison", limit: int | None = None
) -> tuple[list[dict], list[dict]]:
    if split not in ("development", "comparison"):
        raise ValueError("This runner accepts only development and comparison seeds")
    seeds = protocol.seeds(split)
    if limit is not None:
        if split != "development" or not 1 <= limit <= len(seeds):
            raise ValueError("A partial run is available only on the development split")
        seeds = seeds[:limit]

    rows = []
    summaries = []
    representatives = []
    with protocol.make_env() as env:
        # Detect a configuration that cannot support the Hamiltonian baseline before evaluating.
        env.reset(seed=seeds.start)
        make_policy("B5", env, episode_seed=seeds.start)
        for name in protocol.settings["baseline_ids"]:
            group = [run_baseline(env, name, seed)[0] for seed in seeds]
            summary = summarize(name, group)
            rows.extend(group)
            summaries.append(summary)
            print(f'{name} {len(group)} episodes | score {summary["score_mean"]:.3f} | '
                  f'clear {summary["clear_rate"]:.1%} | {summary["duration_seconds"]:.3f} s', flush=True)
            if split == "comparison":
                representatives.append(_record_representative(env, name, group, output))

    write_table(output / "episodes", rows)
    write_table(output / "summary", summaries)
    _write_json(output / "run.json", {
        "protocol": protocol.settings, "split": split, "seeds": list(seeds),
        "python": platform.python_version(), "platform": platform.platform(),
        "gymnasium": gym.__version__, "numpy": np.__version__,
    })
    if representatives:
        write_table(output / "representatives", representatives)
    return rows, summaries
