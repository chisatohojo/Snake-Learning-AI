"""Manual play, replay and a headless random-policy baseline."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import gymnasium as gym

from . import ENV_ID, Action, GameConfig
from .evaluation import evaluate_episode, write_results
from .game import EAST, NORTH, SOUTH, WEST
from .policies import policy_seed
from .replay import Replay


def _human_loop(env, direction: int, fps: int, replay_steps=None) -> tuple[int, ...]:
    import pygame

    directions = {
        pygame.K_UP: NORTH, pygame.K_w: NORTH,
        pygame.K_RIGHT: EAST, pygame.K_d: EAST,
        pygame.K_DOWN: SOUTH, pygame.K_s: SOUTH,
        pygame.K_LEFT: WEST, pygame.K_a: WEST,
    }
    faster = (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS)
    slower = (pygame.K_MINUS, pygame.K_KP_MINUS)
    clock = pygame.time.Clock()
    pygame.display.set_caption(f"Snake Grid | {fps} steps/s")
    next_step_at = perf_counter() + 1 / fps
    actions = []
    pending_turn = Action.STRAIGHT
    finished = False

    while True:
        clock.tick(120)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return tuple(actions)
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return tuple(actions)
            if event.key in faster or event.key in slower:
                fps = min(60, max(1, fps + (1 if event.key in faster else -1)))
                pygame.display.set_caption(f"Snake Grid | {fps} steps/s")
                next_step_at = perf_counter() + 1 / fps
            if replay_steps is None and pending_turn == Action.STRAIGHT and event.key in directions:
                turn = (directions[event.key] - direction) % 4
                if turn in (1, 3):
                    pending_turn = Action.RIGHT if turn == 1 else Action.LEFT

        now = perf_counter()
        if finished or now < next_step_at:
            continue
        next_step_at = max(next_step_at + 1 / fps, now)

        if replay_steps is None:
            result = env.step(pending_turn)
            actions.append(int(pending_turn))
            pending_turn = Action.STRAIGHT
        else:
            result = next(replay_steps, None)
            if result is None:
                finished = True
                continue
        observation, _, terminated, truncated, _ = result
        direction = observation["direction"]
        finished = terminated or truncated
        if finished and replay_steps is not None:
            next(replay_steps, None)  # Detect invalid actions after the terminal step.


def _game_config(args: argparse.Namespace) -> GameConfig:
    return GameConfig(args.width, args.height, args.no_food_limit or None)


def _play(args: argparse.Namespace) -> None:
    config = _game_config(args)
    with gym.make(ENV_ID, config=config, render_mode="human") as env:
        observation, info = env.reset(seed=args.seed)
        print(f'Seed {info["seed"]} | arrows/WASD to turn | +/- speed | Esc to finish')
        actions = _human_loop(env, observation["direction"], args.fps)
    if args.record is not None:
        Replay(info["seed"], config, actions).save(args.record)
        print(f"Replay saved to {args.record}")


def _replay(args: argparse.Namespace) -> None:
    record = Replay.load(args.path)
    with gym.make(ENV_ID, config=record.config, render_mode="human" if args.human else None) as env:
        (observation, info), steps = record.play(env)
        if args.human:
            print(f"Seed {record.seed} | +/- speed | Esc to finish")
            _human_loop(env, observation["direction"], args.fps, replay_steps=steps)
        else:
            for _, _, _, _, info in steps:
                pass
            print(json.dumps(info, indent=2))


def _evaluate(args: argparse.Namespace) -> None:
    config = _game_config(args)
    start = perf_counter()
    results = []
    with gym.make(ENV_ID, config=config) as env:
        for seed in range(args.seed, args.seed + args.episodes):
            env.action_space.seed(policy_seed(seed))
            results.append(evaluate_episode(env, lambda _: env.action_space.sample(), seed=seed))
    elapsed = perf_counter() - start
    steps = sum(result.steps for result in results)
    write_results(results, csv_path=args.csv, json_path=args.json)
    print(f"{len(results):,} episodes | {steps:,} steps | {elapsed:.3f} s | {steps / elapsed:,.0f} steps/s")
    print(f"Mean food {mean(result.food_eaten for result in results):.3f} | "
          f"Wins {sum(result.won for result in results):,}")


def _compare(args: argparse.Namespace) -> None:
    from .comparison import run_comparison
    from .protocol import load_protocol

    output = args.output or Path("outputs/phase1") / args.split
    rows, summaries = run_comparison(load_protocol(), output, split=args.split, limit=args.limit)
    if args.plots:
        from .plots import plot_comparison

        plot_comparison(rows, summaries, output / "comparison.svg")
    print(f"Results saved to {output}")


def _benchmark_observations(args: argparse.Namespace) -> None:
    from .observation_benchmark import benchmark_observations
    from .protocol import load_protocol

    rows = benchmark_observations(load_protocol(), args.output, steps=args.steps, height=args.height, width=args.width)
    for row in rows:
        print(f'{row["observation"]} | {row["steps_per_second"]:,.0f} steps/s | '
              f'{row["transform_microseconds_per_step"]:.2f} us/transform')


def _add_board_args(parser: argparse.ArgumentParser) -> None:
    defaults = GameConfig()
    parser.add_argument("--width", type=int, default=defaults.width)
    parser.add_argument("--height", type=int, default=defaults.height)
    parser.add_argument("--no-food-limit", type=int, default=defaults.max_steps_without_food,
                        help="consecutive moves without food (0 disables the limit)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="snake-ai")
    commands = parser.add_subparsers(required=True)

    play = commands.add_parser("play", help="play with the keyboard")
    _add_board_args(play)
    play.add_argument("--seed", type=int)
    play.add_argument("--fps", type=int, default=12, metavar="1-60")
    play.add_argument("--record", type=Path, help="save seed, config and actions as JSON")
    play.set_defaults(run=_play)

    replay = commands.add_parser("replay", help="load a recorded action sequence")
    replay.add_argument("path", type=Path)
    replay.add_argument("--human", action="store_true", help="show the game window")
    replay.add_argument("--fps", type=int, default=12, metavar="1-60")
    replay.set_defaults(run=_replay)

    evaluate = commands.add_parser("evaluate", help="run the seeded random baseline headlessly")
    _add_board_args(evaluate)
    evaluate.add_argument("--episodes", type=int, default=100)
    evaluate.add_argument("--seed", type=int, default=0, help="first seed in a consecutive range")
    evaluate.add_argument("--csv", type=Path)
    evaluate.add_argument("--json", type=Path)
    evaluate.set_defaults(run=_evaluate)

    compare = commands.add_parser("compare", help="evaluate B0-B5 with the fixed protocol")
    compare.add_argument("--split", choices=("comparison", "development"), default="comparison")
    compare.add_argument("--limit", type=int, help="episode limit for a development pilot")
    compare.add_argument("--output", type=Path, help="defaults to outputs/phase1/<split>")
    compare.add_argument("--plots", action="store_true", help="write a comparison SVG (requires analysis extra)")
    compare.set_defaults(run=_compare)

    benchmark = commands.add_parser("benchmark-observations", help="measure O1-O3 on a shared trajectory")
    benchmark.add_argument("--steps", type=int, default=10_000)
    benchmark.add_argument("--height", type=int, default=84)
    benchmark.add_argument("--width", type=int, default=84)
    benchmark.add_argument("--output", type=Path, default=Path("outputs/phase1/observation-benchmark"))
    benchmark.set_defaults(run=_benchmark_observations)

    args = parser.parse_args(argv)
    if getattr(args, "seed", None) is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if getattr(args, "episodes", 1) < 1:
        parser.error("--episodes must be positive")
    if not 1 <= getattr(args, "fps", 12) <= 60:
        parser.error("--fps must be between 1 and 60")
    try:
        args.run(args)
    except (OSError, ValueError, gym.error.Error) as error:
        parser.error(str(error))
