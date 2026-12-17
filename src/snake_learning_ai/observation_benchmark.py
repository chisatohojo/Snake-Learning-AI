"""Measure observation generation on a shared deterministic move sequence."""

from pathlib import Path
from time import perf_counter

from .comparison import write_table
from .observations import BoardObservation, FeatureObservation, RGBObservation
from .policies import make_policy
from .protocol import EvaluationProtocol


def benchmark_observations(
    protocol: EvaluationProtocol, output: Path, *, steps: int = 10_000, height: int = 84, width: int = 84
) -> list[dict]:
    if steps < 1:
        raise ValueError("Observation benchmark requires at least one step")
    seed = protocol.seeds("development").start
    actions = []
    with protocol.make_env() as env:
        original, _ = env.reset(seed=seed)
        policy = make_policy("B5", env, episode_seed=seed)
        for _ in range(steps):
            action = policy(original)
            actions.append(action)
            original, _, terminated, truncated, expected = env.step(action)
            if terminated or truncated:
                break

    factories = {
        "base": None,
        "O1": FeatureObservation,
        "O2": BoardObservation,
        "O3": lambda env: RGBObservation(env, height=height, width=width),
    }
    rows = []
    for name, factory in factories.items():
        with protocol.make_env() as env:
            wrapper = factory(env) if factory is not None else None
            raw, _ = env.reset(seed=seed)
            sample = wrapper.observation(raw) if wrapper is not None else raw["board"]
            observation_seconds = 0.0
            start = perf_counter()
            for action in actions:
                raw, _, _, _, info = env.step(action)
                if wrapper is not None:
                    transform_start = perf_counter()
                    wrapper.observation(raw)
                    observation_seconds += perf_counter() - transform_start
            duration = perf_counter() - start
            if info != expected:
                raise RuntimeError(f"Observation benchmark trajectory diverged for {name}")
            rows.append({
                "observation": name,
                "seed": seed,
                "steps": len(actions),
                "array_shape": "x".join(map(str, sample.shape)),
                "array_dtype": str(sample.dtype),
                "duration_seconds": duration,
                "steps_per_second": len(actions) / duration,
                "transform_seconds": observation_seconds,
                "transform_microseconds_per_step": observation_seconds / len(actions) * 1_000_000,
            })
    write_table(output / "observations", rows)
    return rows
