"""Read-only replay diagnostics. Neither training nor evaluation actions use this file."""
import numpy as np

from .diagnostics import GRID
from .game import FOOD
from .observations import BoardObservation
from .planning import safe_moves
from .protocol import load_protocol
from .reward_ddqn import learning_reward, packed_key


def analyze(row, rule, frames=None):
    """Reconstruct from actions, observing both the initial and timeout board.

    A spatial recurrence includes the ordered body. The episode clock advances
    monotonically and is deliberately not part of a spatial recurrence.
    """
    revisits = repeats = o2_only = 0
    away = necessary = recovered = detours = 0
    first = period = None
    segment_forced = segment_away = 0
    bands = [0]*7
    with BoardObservation(load_protocol().make_env()) as env:
        obs, _ = env.reset(seed=row["seed"])
        game = env.unwrapped._game
        key = packed_key(obs)
        seen = {key}
        ordered = {(key, tuple(game.snake)): 0}
        food = int(np.flatnonzero(game.board.ravel() == FOOD)[0])
        for step, action in enumerate(row["actions"], 1):
            bands[min(len(game.snake)//10, 6)] += 1
            head = GRID.index(game.snake[0])
            distance = GRID.distance(head, food)
            direction = game.direction
            tail = GRID.index(game.snake[-1])
            # Check all immediately safe choices on the pre-action board.
            choices = safe_moves(GRID, game.board, head, direction, tail)
            obs, original, ended, truncated, info = env.step(action)
            revisit = False
            gap = 0
            if original >= 0:
                key = packed_key(obs)
                state = (key, tuple(game.snake))
                if original > 0:
                    recovered += segment_forced
                    detours += int(segment_away > 0)
                    segment_forced = segment_away = 0
                    seen.clear()
                    ordered.clear()
                    if not ended:
                        food = int(np.flatnonzero(game.board.ravel() == FOOD)[0])
                elif GRID.distance(GRID.index(game.snake[0]), food) > distance:
                    away += 1
                    segment_away += 1
                    if not any(GRID.distance(pos, food) < distance for _, pos in choices):
                        necessary += 1
                        segment_forced += 1
                revisit = key in seen
                seen.add(key)
                if revisit:
                    revisits += 1
                    if state in ordered:
                        gap = step - ordered[state]
                        repeats += 1
                        if period is None:
                            period, first = gap, step
                    else:
                        o2_only += 1
                ordered[state] = step
            if frames is not None:
                frames[step-1].extend([original, learning_reward(rule, original, revisit),
                                       int(revisit), gap])
            if (ended or truncated) != (step == row["steps"]) or info["food_eaten"] != row["scores"][step-1]:
                raise ValueError("Replay differs from evaluated actions")
    if info["end_reason"] != row["end_reason"]:
        raise ValueError("Unexpected replay endpoint")
    return dict(o2_revisits=revisits, o2_only=o2_only, ordered_revisits=repeats,
                cycle_period=period, first_repeat=first, completed_laps=1+(row["steps"]-first)//period if period else 0,
                away_steps=away, required_away=necessary, required_then_food=recovered,
                foods_with_detour=detours, **{f"steps_band_{i}": n for i, n in enumerate(bands)})
