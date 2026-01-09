from __future__ import annotations

from functools import lru_cache
from typing import List, Protocol, Tuple

import numpy as np

from az import game


class AgentLike(Protocol):
    def act(self, state: "game.EnvState") -> int: ...


@lru_cache(maxsize=None)
def _env_for(max_age: int, max_steps: int) -> "game.AgingTTTEnv":
    return game.AgingTTTEnv(max_age=int(max_age), max_steps=int(max_steps))


def _fast_step_state(env: "game.AgingTTTEnv", state: "game.EnvState", action: int) -> Tuple["game.EnvState", bool, int]:
    """
    Fast, reward-free transition matching primeri/game.py rules:
      - place new piece (age 0)
      - end-of-turn aging for that player
      - win check after aging
      - draw at max_steps
    """
    player = int(state.current_player)
    owner = np.asarray(state.owner, dtype=np.int8).copy()
    age = np.asarray(state.age, dtype=np.int8).copy()
    step_count = int(state.step_count) + 1

    r = int(action) // 3
    c = int(action) % 3
    if int(owner[r, c]) != 0:
        return (
            game.EnvState(owner=owner, age=age, current_player=player, step_count=step_count),
            True,
            -player,
        )

    owner[r, c] = player
    age[r, c] = 0

    mask = owner == player
    age[mask] += 1
    age[r, c] = 0

    vanish = (owner == player) & (age >= int(env.max_age))
    owner[vanish] = 0
    age[vanish] = 0

    if env.check_win(owner, player):
        return game.EnvState(owner=owner, age=age, current_player=player, step_count=step_count), True, player
    if step_count >= int(env.max_steps):
        return game.EnvState(owner=owner, age=age, current_player=player, step_count=step_count), True, 0
    return game.EnvState(owner=owner, age=age, current_player=-player, step_count=step_count), False, 0


def play_game_from_state(
    state: "game.EnvState",
    agent_p1: AgentLike,
    agent_p2: AgentLike,
    *,
    max_age: int = 3,
    max_steps: int = 50,
) -> Tuple[int, List[int], int]:
    env = _env_for(int(max_age), int(max_steps))
    moves: List[int] = []

    cur = state
    done = False
    winner = 0
    illegal_by_player_sign = 0
    while not done:
        if int(cur.current_player) == 1:
            a = int(agent_p1.act(cur))
        else:
            a = int(agent_p2.act(cur))
        r = int(a) // 3
        c = int(a) % 3
        if int(illegal_by_player_sign) == 0 and int(cur.owner[r, c]) != 0:
            illegal_by_player_sign = int(cur.current_player)
        moves.append(int(a))
        cur, done, winner = _fast_step_state(env, cur, int(a))

    return int(winner), moves, int(illegal_by_player_sign)
