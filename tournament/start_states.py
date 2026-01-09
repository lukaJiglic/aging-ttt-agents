from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


from az import game

from tournament.match import _fast_step_state


def _legal_moves(owner: np.ndarray) -> List[int]:
    flat = owner.reshape(-1)
    return [i for i in range(9) if int(flat[i]) == 0]


def _canonical_owner_age_bytes(owner: np.ndarray, age: np.ndarray) -> Tuple[bytes, bytes]:
    best: bytes | None = None
    best_owner: bytes = b""
    best_age: bytes = b""
    for k in range(8):
        o_t = game.apply_symmetry_np(owner, k)
        a_t = game.apply_symmetry_np(age, k)
        o_b = np.asarray(o_t, dtype=np.int8).tobytes()
        a_b = np.asarray(a_t, dtype=np.int8).tobytes()
        flat = o_b + a_b
        if best is None or flat < best:
            best = flat
            best_owner = o_b
            best_age = a_b
    return best_owner, best_age


def canonical_key(state: "game.EnvState") -> Tuple[bytes, bytes, int, int]:
    owner_b, age_b = _canonical_owner_age_bytes(state.owner, state.age)
    return (owner_b, age_b, int(state.current_player), int(state.step_count))


def states_filename(*, seed: int, k: int, tmax: int) -> str:
    return f"start_states_seed_{int(seed)}_K_{int(k)}_tmax_{int(tmax)}.jsonl"


@dataclass(frozen=True)
class StartStatesStats:
    num_current_player_pos: int
    num_current_player_neg: int


def _has_win_in_1(env: "game.AgingTTTEnv", state: "game.EnvState", player_sign: int) -> bool:
    player_sign = int(player_sign)
    state_view = state
    if int(state_view.current_player) != int(player_sign):
        state_view = game.EnvState(
            owner=state.owner,
            age=state.age,
            current_player=int(player_sign),
            step_count=int(state.step_count),
        )

    for action in _legal_moves(state_view.owner):
        _, done, winner = _fast_step_state(env, state_view, int(action))
        if bool(done) and int(winner) == int(player_sign):
            return True
    return False


def _is_win_in_1(state: "game.EnvState", *, env: "game.AgingTTTEnv") -> bool:
    return _has_win_in_1(env, state, int(state.current_player))


def _flip_sign_state(state: "game.EnvState") -> "game.EnvState":
    return game.EnvState(
        owner=(np.asarray(state.owner, dtype=np.int8) * np.int8(-1)).copy(),
        age=np.asarray(state.age, dtype=np.int8).copy(),
        current_player=-int(state.current_player),
        step_count=int(state.step_count),
    )


def _suite_is_sign_symmetric(states: Sequence["game.EnvState"]) -> bool:
    keys = {canonical_key(s) for s in states}
    missing = 0
    for s in states:
        if canonical_key(_flip_sign_state(s)) not in keys:
            missing += 1
            if missing > 1:
                return False
    if (len(states) % 2) == 0:
        return missing == 0
    return missing <= 1


def compute_suite_meta(states: List["game.EnvState"], *, max_age: int, max_steps: int) -> Dict[str, int | float]:
    env = game.AgingTTTEnv(max_age=int(max_age), max_steps=int(max_steps))
    k = int(len(states))

    num_cp_pos = sum(1 for s in states if int(s.current_player) == 1)
    num_cp_neg = sum(1 for s in states if int(s.current_player) == -1)
    num_step_even = sum(1 for s in states if (int(s.step_count) % 2) == 0)
    num_step_odd = int(k) - int(num_step_even)
    num_win1 = sum(1 for s in states if _is_win_in_1(s, env=env))
    win1_fraction = float(num_win1) / float(k) if k > 0 else 0.0

    return {
        "num_cp_pos": int(num_cp_pos),
        "num_cp_neg": int(num_cp_neg),
        "num_step_even": int(num_step_even),
        "num_step_odd": int(num_step_odd),
        "num_win1": int(num_win1),
        "win1_fraction": float(win1_fraction),
    }


@dataclass(frozen=True)
class StartStateRecord:
    id: int
    owner: List[int]
    age: List[int]
    current_player: int
    step_count: int

    def to_state(self) -> "game.EnvState":
        owner2 = np.asarray(self.owner, dtype=np.int8).reshape(3, 3)
        age2 = np.asarray(self.age, dtype=np.int8).reshape(3, 3)
        return game.EnvState(owner=owner2, age=age2, current_player=int(self.current_player), step_count=int(self.step_count))

    @staticmethod
    def from_state(state_id: int, state: "game.EnvState") -> "StartStateRecord":
        return StartStateRecord(
            id=int(state_id),
            owner=[int(x) for x in state.owner.reshape(-1).tolist()],
            age=[int(x) for x in state.age.reshape(-1).tolist()],
            current_player=int(state.current_player),
            step_count=int(state.step_count),
        )


def load_start_states(path: Path) -> List["game.EnvState"]:
    out: List["game.EnvState"] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            rec = StartStateRecord(
                id=int(obj["id"]),
                owner=list(obj["owner"]),
                age=list(obj["age"]),
                current_player=int(obj["current_player"]),
                step_count=int(obj["step_count"]),
            )
            out.append(rec.to_state())
    return out


def _write_start_states(path: Path, records: Sequence[StartStateRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(
                json.dumps(
                    {
                        "id": int(rec.id),
                        "owner": list(rec.owner),
                        "age": list(rec.age),
                        "current_player": int(rec.current_player),
                        "step_count": int(rec.step_count),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )


def generate_start_states(
    *,
    k: int,
    tmax: int,
    seed: int,
    max_age: int = 3,
    max_steps: int = 50,
) -> Tuple[List[StartStateRecord], StartStatesStats]:
    rng = random.Random(int(seed))
    env = game.AgingTTTEnv(max_age=int(max_age), max_steps=int(max_steps))

    k = int(k)
    tmax = int(tmax)
    t_values = list(range(int(tmax) + 1))
    evens = [t for t in t_values if (int(t) % 2) == 0]
    odds = [t for t in t_values if (int(t) % 2) == 1]

    start = game.EnvState(
        owner=np.zeros((3, 3), dtype=np.int8),
        age=np.zeros((3, 3), dtype=np.int8),
        current_player=1,
        step_count=0,
    )

    seen = set()
    records: List[StartStateRecord] = []
    attempts = 0

    # Build a sign-symmetric suite: for each sampled state S, include also S' where owner/current_player are sign-flipped.
    # This removes systematic "+1 sign" bias caused by always rolling out from current_player=+1.
    num_pairs = int(k) // 2
    remainder = int(k) - 2 * int(num_pairs)
    desired_even_pairs = int(num_pairs) // 2
    desired_odd_pairs = int(num_pairs) - int(desired_even_pairs)
    count_even_pairs = 0
    count_odd_pairs = 0

    def choose_t(*, want_even: bool) -> int:
        if bool(want_even) and evens:
            return int(rng.choice(evens))
        if (not bool(want_even)) and odds:
            return int(rng.choice(odds))
        return int(rng.choice(t_values))

    max_attempts_balanced = max(20_000, int(num_pairs) * 500)
    max_attempts_relaxed = max(100_000, int(num_pairs) * 2_500)

    def try_add_pair(t: int) -> bool:
        nonlocal count_even_pairs, count_odd_pairs
        state = start
        done = False
        winner = 0
        for _ in range(int(t)):
            legal = _legal_moves(state.owner)
            if not legal:
                done = True
                winner = 0
                break
            a = rng.choice(legal)
            state, done, winner = _fast_step_state(env, state, int(a))
            if done:
                break
        if done:
            return False
        cp = int(state.current_player)
        if cp not in (-1, 1):
            return False

        if _has_win_in_1(env, state, int(state.current_player)):
            return False
        if _has_win_in_1(env, state, -int(state.current_player)):
            return False

        key = canonical_key(state)
        flipped = _flip_sign_state(state)
        key_flip = canonical_key(flipped)
        if key in seen or key_flip in seen:
            return False

        seen.add(key)
        seen.add(key_flip)
        records.append(StartStateRecord.from_state(len(records), state))
        records.append(StartStateRecord.from_state(len(records), flipped))
        if (int(state.step_count) % 2) == 0:
            count_even_pairs += 1
        else:
            count_odd_pairs += 1
        return True

    # Phase 1: try to balance even/odd step_count via rollout length parity.
    while (len(records) // 2) < int(num_pairs) and attempts < max_attempts_balanced:
        attempts += 1

        if int(count_even_pairs) < int(desired_even_pairs) and int(count_odd_pairs) < int(desired_odd_pairs):
            want_even = bool(rng.random() < 0.5)
        elif int(count_even_pairs) < int(desired_even_pairs):
            want_even = True
        elif int(count_odd_pairs) < int(desired_odd_pairs):
            want_even = False
        else:
            want_even = bool(rng.random() < 0.5)

        t = choose_t(want_even=bool(want_even))
        try_add_pair(t)

    # Phase 2: fill remaining pairs, still preferring the rarer parity.
    while (len(records) // 2) < int(num_pairs) and attempts < max_attempts_relaxed:
        attempts += 1

        if int(count_even_pairs) < int(count_odd_pairs):
            want_even = True
        elif int(count_odd_pairs) < int(count_even_pairs):
            want_even = False
        else:
            want_even = bool(rng.random() < 0.5)

        t = choose_t(want_even=bool(want_even))
        try_add_pair(t)

    if (len(records) // 2) < int(num_pairs):
        raise RuntimeError(
            f"Failed to generate {2*num_pairs} sign-symmetric start states (got {len(records)}) after {attempts} attempts. "
            f"(pairs={len(records)//2}/{num_pairs}, even_pairs={count_even_pairs}, odd_pairs={count_odd_pairs})"
        )

    # If K is odd, add one extra (unpaired) state, preferring to keep current_player roughly 50/50.
    if int(remainder) == 1:
        desired_pos = int(k) // 2
        desired_neg = int(k) - int(desired_pos)
        max_attempts_extra = max(50_000, int(tmax) * 5_000)
        for _ in range(int(max_attempts_extra)):
            attempts += 1
            want_cp = 1 if rng.random() < 0.5 else -1
            t = choose_t(want_even=(int(want_cp) == 1))
            state = start
            done = False
            winner = 0
            for _ in range(int(t)):
                legal = _legal_moves(state.owner)
                if not legal:
                    done = True
                    winner = 0
                    break
                a = rng.choice(legal)
                state, done, winner = _fast_step_state(env, state, int(a))
                if done:
                    break
            if done:
                continue
            cp = int(state.current_player)
            if cp not in (-1, 1):
                continue
            if _has_win_in_1(env, state, int(state.current_player)):
                continue
            if _has_win_in_1(env, state, -int(state.current_player)):
                continue
            key = canonical_key(state)
            if key in seen:
                continue

            # Keep cp balance as close as possible to desired.
            cur_pos = sum(1 for r in records if int(r.current_player) == 1)
            cur_neg = int(len(records)) - int(cur_pos)
            if int(cp) == 1 and int(cur_pos) >= int(desired_pos):
                continue
            if int(cp) == -1 and int(cur_neg) >= int(desired_neg):
                continue

            seen.add(key)
            records.append(StartStateRecord.from_state(len(records), state))
            break

    states = [r.to_state() for r in records]
    meta = compute_suite_meta(states, max_age=max_age, max_steps=max_steps)
    if int(meta["num_step_odd"]) == 0 or int(meta["num_cp_neg"]) == 0:
        raise RuntimeError(f"Generated suite is biased (missing odd/neg): {meta}")
    if int(meta["num_win1"]) != 0:
        raise RuntimeError(f"Generated suite contains win-in-1 states (expected 0): {meta}")
    if not _suite_is_sign_symmetric(states):
        raise RuntimeError("Generated suite is not sign-symmetric; this will cause P1-sign bias.")

    if len(records) != int(k):
        raise RuntimeError(f"Generated suite size mismatch: expected k={k}, got {len(records)}")

    return records, StartStatesStats(num_current_player_pos=int(meta["num_cp_pos"]), num_current_player_neg=int(meta["num_cp_neg"]))


def load_or_generate_start_states(
    *,
    out_dir: Path,
    k: int,
    tmax: int,
    seed: int,
    max_age: int = 3,
    max_steps: int = 50,
) -> Tuple[Path, List["game.EnvState"], StartStatesStats]:
    out_dir = Path(out_dir)
    path = out_dir / states_filename(seed=seed, k=k, tmax=tmax)
    if path.is_file():
        states = load_start_states(path)
        meta = compute_suite_meta(states, max_age=max_age, max_steps=max_steps)
        is_sign_symmetric = _suite_is_sign_symmetric(states)
        k2 = int(k)
        want_half = int(k2) // 2
        tol = 1
        if (
            len(states) == int(k2)
            and int(meta["num_cp_pos"]) > 0
            and int(meta["num_cp_neg"]) > 0
            and int(meta["num_cp_pos"]) >= int(want_half) - int(tol)
            and int(meta["num_cp_neg"]) >= int(want_half) - int(tol)
            and int(meta["num_step_even"]) > 0
            and int(meta["num_step_odd"]) > 0
            and int(meta["num_win1"]) == 0
            and bool(is_sign_symmetric)
        ):
            return (
                path,
                states,
                StartStatesStats(num_current_player_pos=int(meta["num_cp_pos"]), num_current_player_neg=int(meta["num_cp_neg"])),
            )
    records, stats = generate_start_states(k=k, tmax=tmax, seed=seed, max_age=max_age, max_steps=max_steps)
    _write_start_states(path, records)
    return path, [r.to_state() for r in records], stats
