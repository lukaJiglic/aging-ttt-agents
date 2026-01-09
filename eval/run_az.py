from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import torch


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(msg: str) -> None:
    print(f"[{_utc_timestamp()}] {msg}", flush=True)


def _format_seconds(seconds: float) -> str:
    if seconds != seconds or seconds <= 0:
        return "0s"
    seconds_i = int(seconds)
    m, s = divmod(seconds_i, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _maybe_log_progress(
    desc: str,
    done: int,
    total: int,
    start_t: float,
    last_log_t: float,
    *,
    min_interval_s: float = 10.0,
    extra: str = "",
) -> float:
    now = time.time()
    if int(done) >= int(total) or (now - float(last_log_t)) >= float(min_interval_s):
        total_i = int(total)
        done_i = int(done)
        pct = (100.0 * float(done_i) / float(total_i)) if total_i > 0 else 100.0
        elapsed = max(0.0, now - float(start_t))
        rate = (float(done_i) / elapsed) if (elapsed > 0 and done_i > 0) else float("nan")
        eta = (float(total_i - done_i) / rate) if (rate == rate and rate > 0 and total_i > done_i) else float("nan")
        eta_s = _format_seconds(eta) if eta == eta else "?"
        suffix = f" {extra}".rstrip() if str(extra).strip() else ""
        _log(f"{desc}: {done_i}/{total_i} ({pct:.1f}%) elapsed={_format_seconds(elapsed)} eta={eta_s}{suffix}")
        return now
    return last_log_t


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(device_cfg: str) -> torch.device:
    device_cfg = str(device_cfg).lower().strip()
    if device_cfg == "cpu":
        return torch.device("cpu")
    if device_cfg == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device=cuda requested but CUDA is not available.")
        return torch.device("cuda")
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise SystemExit(f"Invalid --device {device_cfg!r} (expected: auto|cpu|cuda).")


def find_repo_root_with_az(start_path: Path) -> Path:
    start_path = Path(start_path).resolve()
    if start_path.is_file():
        start_dir = start_path.parent
    else:
        start_dir = start_path

    for candidate in [start_dir, *start_dir.parents]:
        if (candidate / "az").is_dir():
            return candidate

    raise RuntimeError(
        "Could not find repo root containing az/ when searching upwards from "
        f"{str(start_path)!r}. Are you running eval/run_az.py from within the repo?"
    )


def _ensure_repo_root_on_path() -> Path:
    repo_root = find_repo_root_with_az(Path(__file__).resolve())
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return repo_root


_ensure_repo_root_on_path()
try:
    from az import az_league, game, models
except Exception as e:  # pragma: no cover
    raise SystemExit(f"Failed to import AZ modules (az/*): {e}") from e


def _load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location=device)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Checkpoint {path} did not load to a dict (got {type(ckpt)}).")
    return ckpt


def _fresh_env_like(env: "game.AgingTTTEnv") -> "game.AgingTTTEnv":
    return game.AgingTTTEnv(
        max_age=int(env.max_age),
        max_steps=int(env.max_steps),
        step_penalty=float(env.step_penalty),
        shaping_gamma=float(env.shaping_gamma),
        shaping_scale=float(env.shaping_scale),
        shaping_clip=float(env.shaping_clip),
    )


def run_regression_tests(env: "game.AgingTTTEnv") -> tuple[bool, Dict[str, Any]]:
    report: Dict[str, Any] = {"tests": []}

    def record(name: str, ok: bool, details: Dict[str, Any] | None = None) -> None:
        entry: Dict[str, Any] = {"name": str(name), "ok": bool(ok)}
        if details:
            entry["details"] = details
        report["tests"].append(entry)

    # --- Aging expiry correctness (max_age=3) ---
    try:
        if int(env.max_age) != 3:
            raise AssertionError(f"expected max_age=3, got {int(env.max_age)}")
        e = _fresh_env_like(env)
        e.reset(start_player=1)
        # X:0, O:2, X:4, O:6, X:3, O:1, X:8
        moves = [0, 2, 4, 6, 3, 1, 8]
        for a in moves:
            _, done, winner = e.step(int(a))
            if done:
                raise AssertionError(f"unexpected terminal during aging test: winner={winner}, step_count={e.step_count}")

        r0, c0 = 0, 0
        # After X1: age0 at (0,0)
        e2 = _fresh_env_like(env)
        e2.reset(start_player=1)
        e2.step(0)  # X1
        if not (int(e2.owner[r0, c0]) == 1 and int(e2.age[r0, c0]) == 0):
            raise AssertionError(f"after placement expected X age0 at (0,0), got owner={int(e2.owner[r0,c0])} age={int(e2.age[r0,c0])}")

        # After X2: (0,0) age1
        e2.step(2)  # O1
        e2.step(4)  # X2
        if not (int(e2.owner[r0, c0]) == 1 and int(e2.age[r0, c0]) == 1):
            raise AssertionError(f"after 1 additional X move expected age1 at (0,0), got owner={int(e2.owner[r0,c0])} age={int(e2.age[r0,c0])}")

        # After X3: (0,0) age2
        e2.step(6)  # O2
        e2.step(3)  # X3
        if not (int(e2.owner[r0, c0]) == 1 and int(e2.age[r0, c0]) == 2):
            raise AssertionError(f"after 2 additional X moves expected age2 at (0,0), got owner={int(e2.owner[r0,c0])} age={int(e2.age[r0,c0])}")

        # After X4: (0,0) vanished
        e2.step(1)  # O3
        e2.step(8)  # X4
        if not (int(e2.owner[r0, c0]) == 0 and int(e2.age[r0, c0]) == 0):
            raise AssertionError(f"after 3 additional X moves expected vanish at (0,0), got owner={int(e2.owner[r0,c0])} age={int(e2.age[r0,c0])}")

        record("aging_expiry_correctness_max_age_3", True, {"max_age": int(env.max_age)})
    except Exception as exc:
        record("aging_expiry_correctness_max_age_3", False, {"error": str(exc), "max_age": int(env.max_age)})

    # --- Legal moves correctness ---
    try:
        e = _fresh_env_like(env)
        e.reset(start_player=1)
        e.step(0)  # occupy cell 0
        mask = e.legal_mask(int(e.current_player))
        if float(mask[0]) > 0.5:
            raise AssertionError("occupied cell marked legal")
        record("legal_moves_correctness", True, {"occupied_action": 0})
    except Exception as exc:
        record("legal_moves_correctness", False, {"error": str(exc)})

    # --- Illegal action semantics ---
    try:
        e = _fresh_env_like(env)
        e.reset(start_player=1)
        _, done0, _ = e.step(0)  # occupy cell 0
        if bool(done0):
            raise AssertionError("unexpected terminal after first move (needed for illegal-move test)")

        st = e.clone_state()
        illegal_action = 0

        ref = _fresh_env_like(env)
        ref.load_state(st)

        env_exc: Exception | None = None
        fast_exc: Exception | None = None

        try:
            reward_ref, done_ref, winner_ref = ref.step(int(illegal_action))
            st_ref_next = ref.clone_state()
        except Exception as exc:
            env_exc = exc
            reward_ref, done_ref, winner_ref = 0.0, False, 0
            st_ref_next = st

        try:
            st_fast_next, done_fast, winner_fast = _fast_step_state(env, st, int(illegal_action))
        except Exception as exc:
            fast_exc = exc
            st_fast_next, done_fast, winner_fast = st, False, 0

        if env_exc is not None or fast_exc is not None:
            if (env_exc is None) != (fast_exc is None):
                raise AssertionError(f"exception mismatch: env_exc={env_exc!r} fast_exc={fast_exc!r}")
            if env_exc is not None and fast_exc is not None and type(env_exc) is not type(fast_exc):
                raise AssertionError(f"exception type mismatch: env={type(env_exc)} fast={type(fast_exc)}")
            record(
                "illegal_action_semantics",
                True,
                {"illegal_action": int(illegal_action), "exception": type(env_exc).__name__ if env_exc is not None else ""},
            )
        else:
            if bool(done_ref) != bool(done_fast):
                raise AssertionError(f"done mismatch: ref={done_ref} fast={done_fast}")
            if int(winner_ref) != int(winner_fast):
                raise AssertionError(f"winner mismatch: ref={winner_ref} fast={winner_fast}")
            if int(st_ref_next.current_player) != int(st_fast_next.current_player):
                raise AssertionError(f"current_player mismatch: ref={st_ref_next.current_player} fast={st_fast_next.current_player}")
            if int(st_ref_next.step_count) != int(st_fast_next.step_count):
                raise AssertionError(f"step_count mismatch: ref={st_ref_next.step_count} fast={st_fast_next.step_count}")
            if not np.array_equal(st_ref_next.owner, st_fast_next.owner):
                raise AssertionError("owner mismatch")
            if not np.array_equal(st_ref_next.age, st_fast_next.age):
                raise AssertionError("age mismatch")
            record(
                "illegal_action_semantics",
                True,
                {"illegal_action": int(illegal_action), "reward": float(reward_ref), "winner": int(winner_ref)},
            )
    except Exception as exc:
        record("illegal_action_semantics", False, {"error": str(exc)})

    # --- Win check correctness ---
    try:
        e = _fresh_env_like(env)
        e.reset(start_player=1)
        e.step(0)  # X
        e.step(3)  # O
        e.step(1)  # X
        e.step(4)  # O
        _, done, winner = e.step(2)  # X wins (row 0)
        if not done or int(winner) != 1:
            raise AssertionError(f"expected X win after move 2, got done={done} winner={winner}")
        record("win_check_correctness", True, {"winning_action": 2})
    except Exception as exc:
        record("win_check_correctness", False, {"error": str(exc)})

    # --- Draw at 50 ---
    try:
        if int(env.max_steps) != 50:
            raise AssertionError(f"expected max_steps=50, got {int(env.max_steps)}")
        e = _fresh_env_like(env)
        e.reset(start_player=1)
        scratch = _fresh_env_like(env)

        def pick_nonwinning_action(state: "game.EnvState") -> int:
            player = int(state.current_player)
            legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
            legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
            for a in legal:
                scratch.load_state(state)
                _, done, winner = scratch.step(int(a))
                if done and int(winner) == player:
                    continue
                return int(a)
            return int(legal[0]) if legal else 0

        max_steps = int(e.max_steps)
        done = False
        winner = 0
        for t in range(max_steps):
            st = e.clone_state()
            a = pick_nonwinning_action(st)
            _, done, winner = e.step(int(a))
            if t < max_steps - 1 and done:
                raise AssertionError(f"ended early at t={t} winner={winner}")

        if not done or int(winner) != 0 or int(e.step_count) != max_steps:
            raise AssertionError(f"expected draw at {max_steps}, got done={done} winner={winner} step_count={e.step_count}")
        record("draw_at_50", True, {"max_steps": max_steps})
    except Exception as exc:
        record("draw_at_50", False, {"error": str(exc), "max_steps": int(env.max_steps)})

    # --- Fast transition equivalence (sanity) ---
    try:
        rng = np.random.RandomState(0)
        ref = _fresh_env_like(env)
        state = game.EnvState(
            owner=np.zeros((3, 3), dtype=np.int8),
            age=np.zeros((3, 3), dtype=np.int8),
            current_player=1,
            step_count=0,
        )
        checks = 0
        while checks < 100:
            legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
            legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
            if not legal:
                state = game.EnvState(
                    owner=np.zeros((3, 3), dtype=np.int8),
                    age=np.zeros((3, 3), dtype=np.int8),
                    current_player=1 if float(rng.rand()) < 0.5 else -1,
                    step_count=0,
                )
                continue

            a = int(legal[int(rng.randint(0, len(legal)))])

            ref.load_state(state)
            _, done_ref, winner_ref = ref.step(a)
            next_ref = ref.clone_state()

            next_fast, done_fast, winner_fast = _fast_step_state(env, state, a)

            if bool(done_ref) != bool(done_fast):
                raise AssertionError(f"done mismatch: ref={done_ref} fast={done_fast}")
            if int(winner_ref) != int(winner_fast):
                raise AssertionError(f"winner mismatch: ref={winner_ref} fast={winner_fast}")
            if int(next_ref.current_player) != int(next_fast.current_player):
                raise AssertionError(f"current_player mismatch: ref={next_ref.current_player} fast={next_fast.current_player}")
            if int(next_ref.step_count) != int(next_fast.step_count):
                raise AssertionError(f"step_count mismatch: ref={next_ref.step_count} fast={next_fast.step_count}")
            if not np.array_equal(next_ref.owner, next_fast.owner):
                raise AssertionError("owner mismatch")
            if not np.array_equal(next_ref.age, next_fast.age):
                raise AssertionError("age mismatch")

            checks += 1
            state = next_fast
            if done_fast:
                state = game.EnvState(
                    owner=np.zeros((3, 3), dtype=np.int8),
                    age=np.zeros((3, 3), dtype=np.int8),
                    current_player=1 if float(rng.rand()) < 0.5 else -1,
                    step_count=0,
                )

        record("fast_step_equivalence", True, {"checks": checks})
    except Exception as exc:
        record("fast_step_equivalence", False, {"error": str(exc)})

    ok = all(bool(t.get("ok")) for t in report["tests"])
    report["ok"] = bool(ok)
    return bool(ok), report


class OracleSolver:
    def __init__(self, env: "game.AgingTTTEnv", cache_path: Path | None = None):
        self.env = _fresh_env_like(env)
        self._scratch = _fresh_env_like(env)
        self._cache: Dict[tuple[bytes, bytes, int, int, int], tuple[int, tuple[int, ...]]] = {}
        self.cache_path = cache_path

        if cache_path is not None and cache_path.exists():
            self.load_cache(cache_path)

    def _key_and_sym(self, state: "game.EnvState", remaining_moves: int) -> tuple[tuple[bytes, bytes, int, int, int], int]:
        owner_b, age_b, sym_k = _canonical_owner_age_bytes_and_sym(state.owner, state.age)
        return (owner_b, age_b, int(state.current_player), int(remaining_moves), int(state.step_count)), int(sym_k)

    def _key(self, state: "game.EnvState", remaining_moves: int) -> tuple[bytes, bytes, int, int, int]:
        key, _ = self._key_and_sym(state, remaining_moves)
        return key

    def load_cache(self, path: Path) -> None:
        try:
            obj = torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(str(path), map_location="cpu")

        if not isinstance(obj, dict) or "cache" not in obj:
            return

        meta = obj.get("meta") or {}
        key_version = 0
        if isinstance(meta, dict):
            key_version = int(meta.get("key_version", 0))
            if key_version not in (2, 3):
                return
            if int(meta.get("max_age", self.env.max_age)) != int(self.env.max_age):
                return
            if int(meta.get("max_steps", self.env.max_steps)) != int(self.env.max_steps):
                return

        cache = obj.get("cache")
        if isinstance(cache, dict):
            # v2 stored actions in an orientation-dependent way under canonicalized keys.
            # We can safely reuse values, but MUST drop actions to avoid illegal moves.
            if int(key_version) == 2:
                cleaned: Dict[tuple[bytes, bytes, int, int, int], tuple[int, tuple[int, ...]]] = {}
                for k, v in cache.items():
                    try:
                        val, _acts = v
                        cleaned[k] = (int(val), tuple())
                    except Exception:
                        continue
                self._cache = cleaned
            else:
                self._cache = cache

    def save_cache(self, path: Path | None = None) -> None:
        if path is None:
            path = self.cache_path
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"meta": {"key_version": 3, "max_age": int(self.env.max_age), "max_steps": int(self.env.max_steps)}, "cache": self._cache},
            str(path),
        )

    def oracle_eval(self, state: "game.EnvState", remaining_moves: int, *, need_actions: bool = True) -> tuple[int, List[int]]:
        remaining_moves = int(remaining_moves)
        if remaining_moves < 0:
            raise ValueError("remaining_moves must be >= 0")

        player = int(state.current_player)

        if self.env.check_win(state.owner, player):
            return 1, []
        if self.env.check_win(state.owner, -player):
            return -1, []
        if remaining_moves == 0 or int(state.step_count) >= int(self.env.max_steps):
            return 0, []

        key, sym_k = self._key_and_sym(state, remaining_moves)
        cached = self._cache.get(key)
        if cached is not None:
            v, acts_canon = cached
            if not bool(need_actions):
                return int(v), []
            if acts_canon:
                _, inv_maps = _symmetry_action_maps()
                inv = inv_maps[int(sym_k)]
                acts = [int(inv[int(a)]) for a in acts_canon]

                legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
                legal_set = {i for i in range(9) if float(legal_mask[i]) > 0.5}
                if acts and all(int(a) in legal_set for a in acts):
                    return int(v), list(acts)
            # Cached value may still be useful, but actions are missing/unsafe; recompute actions below.

        legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
        legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
        if not legal:
            self._cache[key] = (0, tuple())
            return 0, []

        best_val = -2
        best_actions: List[int] = []
        for a in legal:
            next_state, done, winner = _fast_step_state(self.env, state, int(a))

            if done:
                if int(winner) == 0:
                    val = 0
                elif int(winner) == player:
                    val = 1
                else:
                    val = -1
            else:
                child_val, _ = self.oracle_eval(next_state, remaining_moves - 1, need_actions=False)
                val = -int(child_val)

            if val > best_val:
                best_val = int(val)
                best_actions = [int(a)]
            elif val == best_val:
                best_actions.append(int(a))

        maps, _ = _symmetry_action_maps()
        map_k = maps[int(sym_k)]
        best_actions_canon = tuple(int(map_k[int(a)]) for a in best_actions)
        self._cache[key] = (int(best_val), best_actions_canon)
        return int(best_val), list(best_actions)

def _serialize_state(state: "game.EnvState") -> Dict[str, Any]:
    return {
        "owner": np.asarray(state.owner, dtype=np.int8).tolist(),
        "age": np.asarray(state.age, dtype=np.int8).tolist(),
        "current_player": int(state.current_player),
        "step_count": int(state.step_count),
    }


def _serialize_state_flat(state: "game.EnvState") -> Dict[str, Any]:
    """
    Canonical replay-friendly state format:
      owner/age are flattened 9-int lists (row-major).
    """
    owner = np.asarray(state.owner, dtype=np.int8).reshape(-1)
    age = np.asarray(state.age, dtype=np.int8).reshape(-1)
    return {
        "owner": [int(x) for x in owner.tolist()],
        "age": [int(x) for x in age.tolist()],
        "current_player": int(state.current_player),
        "step_count": int(state.step_count),
    }


def _deserialize_state(obj: Dict[str, Any]) -> "game.EnvState":
    owner = np.asarray(obj["owner"], dtype=np.int8)
    age = np.asarray(obj["age"], dtype=np.int8)
    return game.EnvState(
        owner=owner,
        age=age,
        current_player=int(obj["current_player"]),
        step_count=int(obj["step_count"]),
    )


_SYM_ACTION_MAPS: List[List[int]] | None = None
_SYM_ACTION_INV_MAPS: List[List[int]] | None = None


def _symmetry_action_maps() -> tuple[List[List[int]], List[List[int]]]:
    """
    Precompute action index mappings for game.apply_symmetry_np.

    For each symmetry k:
      - map_k[a] = a' where action a in the original board corresponds to action a' in the transformed board
      - inv_k[a'] = a (inverse mapping)
    """
    global _SYM_ACTION_MAPS, _SYM_ACTION_INV_MAPS
    if _SYM_ACTION_MAPS is not None and _SYM_ACTION_INV_MAPS is not None:
        return _SYM_ACTION_MAPS, _SYM_ACTION_INV_MAPS

    base = np.arange(9, dtype=np.int8).reshape(3, 3)
    maps: List[List[int]] = []
    inv_maps: List[List[int]] = []

    for k in range(8):
        transformed = np.asarray(game.apply_symmetry_np(base, k), dtype=np.int8).reshape(-1)
        # transformed[pos] == original_action that moved to pos
        map_k = [0] * 9
        for pos, orig in enumerate(transformed.tolist()):
            map_k[int(orig)] = int(pos)
        inv_k = [0] * 9
        for orig, pos in enumerate(map_k):
            inv_k[int(pos)] = int(orig)
        maps.append(map_k)
        inv_maps.append(inv_k)

    _SYM_ACTION_MAPS = maps
    _SYM_ACTION_INV_MAPS = inv_maps
    return maps, inv_maps


def _canonical_owner_age_bytes_and_sym(owner: np.ndarray, age: np.ndarray) -> tuple[bytes, bytes, int]:
    """
    Canonicalize (owner, age) under symmetries for cache keys.

    Returns (owner_bytes, age_bytes, sym_k) where sym_k is the symmetry index
    used to transform the *input* arrays into the canonical orientation.

    IMPORTANT: If you cache actions alongside values, you must map action indices
    to/from canonical orientation using sym_k, otherwise cached actions can be illegal.
    """
    best: bytes | None = None
    best_owner: bytes = b""
    best_age: bytes = b""
    best_k: int = 0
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
            best_k = int(k)
    return best_owner, best_age, int(best_k)


def _canonical_owner_age_bytes(owner: np.ndarray, age: np.ndarray) -> tuple[bytes, bytes]:
    owner_b, age_b, _ = _canonical_owner_age_bytes_and_sym(owner, age)
    return owner_b, age_b


def _fast_step_state(env: "game.AgingTTTEnv", state: "game.EnvState", action: int) -> tuple["game.EnvState", bool, int]:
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


def _suite_state_key(state: "game.EnvState") -> tuple[bytes, bytes, int, int]:
    owner_b, age_b = _canonical_owner_age_bytes(state.owner, state.age)
    return (owner_b, age_b, int(state.current_player), int(state.step_count))


@dataclass(frozen=True)
class SuiteItem:
    state: Dict[str, Any]
    remaining_moves: int
    oracle_value: int
    oracle_optimal_actions: List[int]

    @property
    def is_critical(self) -> bool:
        return len(self.oracle_optimal_actions) == 1


def generate_suite(env: "game.AgingTTTEnv", suite_size: int, suite_seed: int, oracle: OracleSolver | None = None) -> List[SuiteItem]:
    suite_size = int(suite_size)
    if suite_size <= 0:
        return []

    suite_seed = int(suite_seed)
    rng = np.random.RandomState(suite_seed)

    if oracle is None:
        oracle = OracleSolver(env)

    # Targets: ~1/3 WIN/DRAW/LOSS and >=25% critical (len(optimal)==1) if possible.
    base = suite_size // 3
    desired = {1: base, 0: base, -1: base}
    for v in [1, 0, -1][: suite_size - 3 * base]:
        desired[v] += 1
    critical_target = int(math.ceil(0.25 * suite_size))
    need_per_value = {v: int(desired[v] * 2) for v in (-1, 0, 1)}
    need_total = int(suite_size * 3)

    buckets: Dict[int, List[SuiteItem]] = {1: [], 0: [], -1: []}
    seen: set[tuple[bytes, bytes, int, int]] = set()

    def add_state(st: "game.EnvState") -> None:
        if st.step_count >= env.max_steps:
            return
        if env.check_win(st.owner, 1) or env.check_win(st.owner, -1):
            return
        mask = (st.owner.reshape(-1) == 0).astype(np.float32)
        if float(mask.sum()) <= 0.5:
            return

        key = _suite_state_key(st)
        if key in seen:
            return
        seen.add(key)

        remaining = int(env.max_steps) - int(st.step_count)
        v, opt = oracle.oracle_eval(st, remaining_moves=remaining)
        if int(v) not in (-1, 0, 1):
            return

        # Defensive: ensure cached optimal actions are legal for this exact orientation.
        # (A previous cache-version bug could otherwise poison suite caches.)
        legal = [i for i in range(9) if float(mask[i]) > 0.5]
        opt = [int(a) for a in opt if int(a) in set(int(x) for x in legal)]
        if not opt:
            return

        buckets[int(v)].append(
            SuiteItem(
                state=_serialize_state(st),
                remaining_moves=remaining,
                oracle_value=int(v),
                oracle_optimal_actions=[int(a) for a in opt],
            )
        )

    # Collect reachable states from baseline rollouts:
    #   A) Random vs Random
    #   B) WinBlock vs WinBlock
    #   C) ExpiryGreedy vs ExpiryGreedy
    max_games = max(200, suite_size)
    max_rollouts = int(max_games) * 5
    max_unique = max(need_total * 4, suite_size * 10, suite_size + 2000)

    start_t = time.time()
    last_log_t = start_t
    rollouts_done = 0

    def log_progress(stage: str, *, force: bool = False) -> None:
        nonlocal last_log_t
        now = time.time()
        if not force and (now - last_log_t) < 10.0:
            return
        total = sum(len(buckets[v]) for v in (-1, 0, 1))
        crit = sum(1 for v in (-1, 0, 1) for it in buckets[v] if it.is_critical)
        _log(
            f"suite_gen[{stage}]: rollouts={int(rollouts_done)}/{int(max_rollouts)} "
            f"seen={len(seen)} total={int(total)} crit={int(crit)} "
            f"buckets(win/draw/loss)={len(buckets[1])}/{len(buckets[0])}/{len(buckets[-1])} "
            f"elapsed={_format_seconds(now - start_t)}"
        )
        last_log_t = now

    winblock = WinBlock(env)
    expiry = ExpiryGreedy(env)

    def have_enough() -> bool:
        total = sum(len(buckets[v]) for v in (-1, 0, 1))
        crit = sum(1 for v in (-1, 0, 1) for it in buckets[v] if it.is_critical)
        return (
            total >= need_total
            and crit >= critical_target
            and all(len(buckets[v]) >= need_per_value[v] for v in (-1, 0, 1))
        )

    def rollout_game(kind: str) -> None:
        start_player = 1 if float(rng.rand()) < 0.5 else -1
        state = game.EnvState(
            owner=np.zeros((3, 3), dtype=np.int8),
            age=np.zeros((3, 3), dtype=np.int8),
            current_player=int(start_player),
            step_count=0,
        )
        done = False
        while not done and len(seen) < max_unique and not have_enough():
            add_state(state)

            legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
            legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
            if not legal:
                break

            if kind == "random":
                a = int(rng.choice(np.asarray(legal, dtype=np.int64)))
            elif kind == "winblock":
                a = int(winblock.choose_action(state))
            elif kind == "expiry":
                a = int(expiry.choose_action(state))
            else:
                raise ValueError(f"unknown rollout kind: {kind!r}")

            if a not in legal:
                a = int(min(legal))

            state, done, _ = _fast_step_state(env, state, a)

    # Ensure each baseline appears at least once (deterministic order).
    warmup = ["random", "winblock", "expiry"]
    rng.shuffle(warmup)
    for kind in warmup:
        if len(seen) >= max_unique or have_enough():
            break
        rollout_game(kind)
        rollouts_done += 1
        log_progress(f"warmup:{kind}")

    for _ in range(int(max_rollouts)):
        if len(seen) >= max_unique or have_enough():
            break
        r = float(rng.rand())
        if r < 1.0 / 3.0:
            kind = "random"
        elif r < 2.0 / 3.0:
            kind = "winblock"
        else:
            kind = "expiry"
        rollout_game(kind)
        rollouts_done += 1
        log_progress("rollouts")

    log_progress("rollouts_end", force=True)

    # Shuffle buckets deterministically.
    for v in (1, 0, -1):
        rng.shuffle(buckets[v])
        # Stable partition (preserves shuffled order within each group).
        items = buckets[v]
        buckets[v] = [it for it in items if it.is_critical] + [it for it in items if not it.is_critical]

    selected: List[SuiteItem] = []
    counts = {1: 0, 0: 0, -1: 0}
    for v in (1, 0, -1):
        want = desired[v]
        picked = buckets[v][: int(want)]
        selected.extend(picked)
        counts[v] = len(picked)

    # If some bucket was short, fill from the remaining pool.
    if len(selected) < suite_size:
        remaining_pool: List[SuiteItem] = []
        for v in (1, 0, -1):
            remaining_pool.extend(buckets[v][counts[v] :])
        rng.shuffle(remaining_pool)
        selected.extend(remaining_pool[: suite_size - len(selected)])

    # If we can, bump critical share by swapping in extra critical items.
    crit_selected = sum(1 for it in selected if it.is_critical)
    if crit_selected < critical_target:
        extra_crit: List[SuiteItem] = []
        for v in (1, 0, -1):
            extra_crit.extend([it for it in buckets[v] if it.is_critical and it not in selected])
        rng.shuffle(extra_crit)

        noncrit_idx = [i for i, it in enumerate(selected) if not it.is_critical]
        rng.shuffle(noncrit_idx)

        swaps = min(len(extra_crit), len(noncrit_idx), critical_target - crit_selected)
        for k in range(int(swaps)):
            selected[noncrit_idx[k]] = extra_crit[k]

    final = selected[:suite_size]
    win_n = sum(1 for it in final if int(it.oracle_value) == 1)
    draw_n = sum(1 for it in final if int(it.oracle_value) == 0)
    loss_n = sum(1 for it in final if int(it.oracle_value) == -1)
    crit_n = sum(1 for it in final if bool(it.is_critical))
    _log(f"suite_gen[selected]: size={len(final)} win/draw/loss={win_n}/{draw_n}/{loss_n} critical={crit_n}")
    return final


def _load_suite_jsonl(path: Path) -> tuple[Dict[str, Any], List[SuiteItem]]:
    meta: Dict[str, Any] = {}
    items: List[SuiteItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict) and obj.get("type") == "meta":
                meta = obj
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("type") == "item":
                obj = {k: v for k, v in obj.items() if k != "type"}
            items.append(
                SuiteItem(
                    state=dict(obj["state"]),
                    remaining_moves=int(obj["remaining_moves"]),
                    oracle_value=int(obj["oracle_value"]),
                    oracle_optimal_actions=[int(a) for a in obj["oracle_optimal_actions"]],
                )
            )
    return meta, items


def _save_suite_jsonl(path: Path, meta: Dict[str, Any], items: Sequence[SuiteItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"type": "meta", **meta}, ensure_ascii=False) + "\n")
        for it in items:
            f.write(
                json.dumps(
                    {
                        "type": "item",
                        "state": it.state,
                        "remaining_moves": int(it.remaining_moves),
                        "oracle_value": int(it.oracle_value),
                        "oracle_optimal_actions": [int(a) for a in it.oracle_optimal_actions],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _outcome_value(winner: int, player: int) -> int:
    if int(winner) == 0:
        return 0
    return 1 if int(winner) == int(player) else -1


def _action_result_value(
    env: "game.AgingTTTEnv",
    oracle: OracleSolver,
    state: "game.EnvState",
    remaining_moves: int,
    action: int,
) -> int:
    player = int(state.current_player)
    next_state, done, winner = _fast_step_state(env, state, int(action))

    if done:
        return _outcome_value(int(winner), player)

    child_val, _ = oracle.oracle_eval(next_state, int(remaining_moves) - 1, need_actions=False)
    return -int(child_val)


def evaluate_suite_metrics(
    agent: AgentPolicy,
    env: "game.AgingTTTEnv",
    oracle: OracleSolver,
    suite: Sequence[SuiteItem],
    traces_dir: Path,
    save_traces: int,
    suite_seed: int,
    policy_mode: str,
    *,
    record_blunder_games: bool = True,
    blunder_games_limit: int = 20,
    ckpt_name: str = "",
    trace_tag: str = "",
) -> Dict[str, Any]:
    n_total = int(len(suite))
    n_critical = 0
    n_win = 0
    n_draw = 0
    n_loss = 0

    top1_hits = 0
    critical_hits = 0
    win_blunders = 0
    draw_to_loss_blunders = 0

    trace_rows: List[Dict[str, Any]] = []
    punish_saved = 0
    policy_mode = str(policy_mode).strip().lower() or "logits"
    trace_tag = str(trace_tag)
    punish_trace_path = traces_dir / f"blunder_punish_seed_{int(suite_seed)}_{agent.ref.agent_id}{trace_tag}.jsonl"
    if bool(record_blunder_games):
        traces_dir.mkdir(parents=True, exist_ok=True)
        # Start fresh each run (avoid silently appending across reruns in the same out_dir).
        if punish_trace_path.exists():
            try:
                punish_trace_path.unlink()
            except Exception:
                pass

    start_t = time.time()
    last_log_t = start_t
    _log(f"suite_metrics[{agent.ref.agent_id}:{policy_mode}]: start n={n_total}")

    for idx, item in enumerate(suite, start=1):
        st = _deserialize_state(item.state)
        oracle_value = int(item.oracle_value)
        optimal = set(int(a) for a in item.oracle_optimal_actions)

        legal_mask = (st.owner.reshape(-1) == 0).astype(np.float32)
        legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
        a = int(agent.choose_action_eval(st, legal_moves=legal, mode=policy_mode))
        hit = a in optimal
        top1_hits += int(hit)

        if item.is_critical:
            n_critical += 1
            critical_hits += int(hit)

        if oracle_value == 1:
            n_win += 1
            if not hit:
                chosen_val = _action_result_value(env, oracle, st, item.remaining_moves, a)
                win_blunders += 1
                if len(trace_rows) < int(save_traces):
                    trace_rows.append(
                        {
                            "kind": "blunder_win",
                            "suite_seed": int(suite_seed),
                            "agent_id": agent.ref.agent_id,
                            "state": item.state,
                            "remaining_moves": int(item.remaining_moves),
                            "oracle_value": oracle_value,
                            "oracle_optimal_actions": list(item.oracle_optimal_actions),
                            "chosen_action": a,
                            "chosen_value": chosen_val,
                        }
                    )
                if bool(record_blunder_games) and int(punish_saved) < int(blunder_games_limit) and int(chosen_val) < int(oracle_value):
                    traces_dir.mkdir(parents=True, exist_ok=True)
                    record = rollout_punish_game(
                        env=env,
                        oracle=oracle,
                        agent_policy=agent,
                        start_state=st,
                        start_remaining=int(item.remaining_moves),
                        agent_player=int(st.current_player),
                        forced_first_action=int(a),
                        seed=int(suite_seed),
                        ckpt_name=str(ckpt_name) if str(ckpt_name).strip() else str(Path(agent.ref.ckpt_path).name),
                        policy_mode=str(policy_mode),
                        notes={
                            "blunder_at_ply": int(st.step_count),
                            "oracle_before": int(oracle_value),
                            "oracle_after": int(chosen_val),
                            "chosen_action": int(a),
                            "optimal_actions": [int(x) for x in item.oracle_optimal_actions],
                            "remaining_moves": int(item.remaining_moves),
                        },
                    )
                    with punish_trace_path.open("a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    punish_saved += 1
        elif oracle_value == 0:
            n_draw += 1
            if not hit:
                chosen_val = _action_result_value(env, oracle, st, item.remaining_moves, a)
                if chosen_val == -1:
                    draw_to_loss_blunders += 1
                    if len(trace_rows) < int(save_traces):
                        trace_rows.append(
                            {
                                "kind": "blunder_draw_to_loss",
                                "suite_seed": int(suite_seed),
                                "agent_id": agent.ref.agent_id,
                                "state": item.state,
                                "remaining_moves": int(item.remaining_moves),
                                "oracle_value": oracle_value,
                                "oracle_optimal_actions": list(item.oracle_optimal_actions),
                                "chosen_action": a,
                                "chosen_value": chosen_val,
                            }
                        )
                    if bool(record_blunder_games) and int(punish_saved) < int(blunder_games_limit) and int(chosen_val) < int(oracle_value):
                        traces_dir.mkdir(parents=True, exist_ok=True)
                        record = rollout_punish_game(
                            env=env,
                            oracle=oracle,
                            agent_policy=agent,
                            start_state=st,
                            start_remaining=int(item.remaining_moves),
                            agent_player=int(st.current_player),
                            forced_first_action=int(a),
                            seed=int(suite_seed),
                            ckpt_name=str(ckpt_name) if str(ckpt_name).strip() else str(Path(agent.ref.ckpt_path).name),
                            policy_mode=str(policy_mode),
                            notes={
                                "blunder_at_ply": int(st.step_count),
                                "oracle_before": int(oracle_value),
                                "oracle_after": int(chosen_val),
                                "chosen_action": int(a),
                                "optimal_actions": [int(x) for x in item.oracle_optimal_actions],
                                "remaining_moves": int(item.remaining_moves),
                            },
                        )
                        with punish_trace_path.open("a", encoding="utf-8", newline="\n") as f:
                            f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        punish_saved += 1
        else:
            n_loss += 1
        last_log_t = _maybe_log_progress(
            f"suite_metrics[{agent.ref.agent_id}:{policy_mode}]",
            idx,
            n_total,
            start_t,
            last_log_t,
            extra=f"top1_hits={top1_hits}/{idx}",
        )

    def safe_div(num: int, den: int) -> float:
        return float(num) / float(den) if den > 0 else float("nan")

    metrics = {
        "policy_mode": str(policy_mode),
        "suite_seed": int(suite_seed),
        "suite_size": n_total,
        "n_win": n_win,
        "n_draw": n_draw,
        "n_loss": n_loss,
        "n_critical": n_critical,
        "top1_optimal_move_acc": safe_div(top1_hits, n_total),
        "critical_top1_acc": safe_div(critical_hits, n_critical),
        "blunder_win_rate": safe_div(win_blunders, n_win),
        "blunder_draw_to_loss_rate": safe_div(draw_to_loss_blunders, n_draw),
        "blunder_punish_saved": int(punish_saved),
        "blunder_punish_trace_path": str(punish_trace_path) if int(punish_saved) > 0 else "",
        "counts": {
            "top1_hits": int(top1_hits),
            "critical_hits": int(critical_hits),
            "win_blunders": int(win_blunders),
            "draw_to_loss_blunders": int(draw_to_loss_blunders),
        },
    }

    traces_dir.mkdir(parents=True, exist_ok=True)
    trace_path = traces_dir / f"suite_blunders_seed_{int(suite_seed)}_{agent.ref.agent_id}{trace_tag}.jsonl"
    with trace_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in trace_rows:
            row = dict(row)
            row.setdefault("policy_mode", str(policy_mode))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics["trace_path"] = str(trace_path)
    _log(
        f"suite_metrics[{agent.ref.agent_id}:{policy_mode}]: done "
        f"top1_acc={float(metrics['top1_optimal_move_acc']):.4f} "
        f"critical_acc={float(metrics['critical_top1_acc']):.4f} "
        f"blunder_win={float(metrics['blunder_win_rate']):.4f} "
        f"blunder_draw_to_loss={float(metrics['blunder_draw_to_loss_rate']):.4f}"
    )
    return metrics


class BestResponseSolver:
    def __init__(self, env: "game.AgingTTTEnv", agent: AgentPolicy, agent_player: int, policy_mode: str = "logits"):
        self.env = _fresh_env_like(env)
        self._scratch = _fresh_env_like(env)
        self.agent = agent
        self.agent_player = int(agent_player)
        self.policy_mode = str(policy_mode).strip().lower() or "logits"
        self._cache: Dict[tuple[bytes, bytes, int, int, int], tuple[int, tuple[int, ...]]] = {}

    def _key_and_sym(self, state: "game.EnvState", remaining_moves: int) -> tuple[tuple[bytes, bytes, int, int, int], int]:
        owner_b, age_b, sym_k = _canonical_owner_age_bytes_and_sym(state.owner, state.age)
        return (owner_b, age_b, int(state.current_player), int(remaining_moves), int(state.step_count)), int(sym_k)

    def _key(self, state: "game.EnvState", remaining_moves: int) -> tuple[bytes, bytes, int, int, int]:
        key, _ = self._key_and_sym(state, remaining_moves)
        return key

    def best_response_eval(self, state: "game.EnvState", remaining_moves: int) -> tuple[int, List[int]]:
        remaining_moves = int(remaining_moves)
        if remaining_moves < 0:
            raise ValueError("remaining_moves must be >= 0")

        player = int(state.current_player)

        if self.env.check_win(state.owner, player):
            return 1, []
        if self.env.check_win(state.owner, -player):
            return -1, []
        if remaining_moves == 0 or int(state.step_count) >= int(self.env.max_steps):
            return 0, []

        key, sym_k = self._key_and_sym(state, remaining_moves)
        cached = self._cache.get(key)
        if cached is not None:
            v, acts_canon = cached
            if acts_canon:
                _, inv_maps = _symmetry_action_maps()
                inv = inv_maps[int(sym_k)]
                acts = [int(inv[int(a)]) for a in acts_canon]

                legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
                legal_set = {i for i in range(9) if float(legal_mask[i]) > 0.5}
                if acts and all(int(a) in legal_set for a in acts):
                    return int(v), list(acts)
            # Cached value may still be useful, but actions are missing/unsafe; recompute actions below.

        legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
        legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
        if not legal:
            self._cache[key] = (0, tuple())
            return 0, []

        if player == int(self.agent_player):
            a_forced = int(self.agent.choose_action_eval(state, legal_moves=legal, mode=str(self.policy_mode)))
            if a_forced not in legal:
                a_forced = int(min(legal))
            next_state, done, winner = _fast_step_state(self.env, state, int(a_forced))
            if done:
                val = _outcome_value(int(winner), player)
            else:
                child_val, _ = self.best_response_eval(next_state, remaining_moves - 1)
                val = -int(child_val)

            maps, _ = _symmetry_action_maps()
            map_k = maps[int(sym_k)]
            a_forced_canon = int(map_k[int(a_forced)])
            self._cache[key] = (int(val), (int(a_forced_canon),))
            return int(val), [int(a_forced)]

        best_val = -2
        best_actions: List[int] = []
        for a in legal:
            next_state, done, winner = _fast_step_state(self.env, state, int(a))
            if done:
                val = _outcome_value(int(winner), player)
            else:
                child_val, _ = self.best_response_eval(next_state, remaining_moves - 1)
                val = -int(child_val)

            if val > best_val:
                best_val = int(val)
                best_actions = [int(a)]
            elif val == best_val:
                best_actions.append(int(a))

        maps, _ = _symmetry_action_maps()
        map_k = maps[int(sym_k)]
        best_actions_canon = tuple(int(map_k[int(a)]) for a in best_actions)
        self._cache[key] = (int(best_val), best_actions_canon)
        return int(best_val), list(best_actions)


def _legal_actions_from_state(state: "game.EnvState") -> List[int]:
    legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
    return [int(i) for i in range(9) if float(legal_mask[i]) > 0.5]


def rollout_punish_game(
    env: "game.AgingTTTEnv",
    oracle: OracleSolver,
    agent_policy: AgentPolicy,
    start_state: "game.EnvState",
    start_remaining: int,
    agent_player: int,
    forced_first_action: int,
    seed: int,
    *,
    ckpt_name: str,
    policy_mode: str = "logits",
    notes: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Roll out a deterministic "punish" game from a given state:
      - first move is forced to `forced_first_action` (agent turn)
      - afterwards: agent plays logits; opponent plays best-response (BestResponseSolver)

    Returns a canonical ReplayRecord dict (one JSONL line).
    """
    _ = oracle  # oracle is passed for parity with spec; rollout uses BestResponseSolver.
    policy_mode = str(policy_mode).strip().lower() or "logits"

    start_state = game.EnvState(
        owner=np.asarray(start_state.owner, dtype=np.int8).copy(),
        age=np.asarray(start_state.age, dtype=np.int8).copy(),
        current_player=int(start_state.current_player),
        step_count=int(start_state.step_count),
    )
    agent_player = int(agent_player)
    forced_first_action = int(forced_first_action)

    moves: List[int] = []
    states_before: List[Dict[str, Any]] = []

    state = start_state
    done = False
    winner = 0

    # Best-response solver assumes the agent follows its deterministic policy (logits).
    br = BestResponseSolver(env, agent=agent_policy, agent_player=agent_player, policy_mode=str(policy_mode))

    first_forced_used = False
    remaining_moves = int(start_remaining)
    while not done and remaining_moves > 0:
        states_before.append(_serialize_state_flat(state))

        player = int(state.current_player)
        legal = _legal_actions_from_state(state)
        if not legal:
            break

        if player == agent_player:
            if not first_forced_used:
                action = int(forced_first_action)
                first_forced_used = True
                if action not in set(legal):
                    action = int(min(legal))
            else:
                action = int(agent_policy.choose_action_eval(state, legal_moves=legal, mode=str(policy_mode)))
                if action not in set(legal):
                    action = int(min(legal))
        else:
            _, best_actions = br.best_response_eval(state, remaining_moves=remaining_moves)
            if best_actions:
                action = int(min(int(a) for a in best_actions))
            else:
                action = int(min(legal))

        moves.append(int(action))
        state, done, winner = _fast_step_state(env, state, int(action))
        remaining_moves -= 1

    record: Dict[str, Any] = {
        "kind": "blunder_punish",
        "seed": int(seed),
        "agent_id": str(agent_policy.ref.agent_id),
        "ckpt_name": str(ckpt_name),
        "policy_mode": str(policy_mode),
        "agent_player": int(agent_player),
        "winner": int(winner),
        "moves": [int(a) for a in moves],
        "states_before": states_before,
        "notes": dict(notes or {}),
        "max_age": int(env.max_age),
        "max_steps": int(env.max_steps),
        "start_remaining": int(start_remaining),
    }
    return record


def evaluate_exploitability(
    agent: AgentPolicy,
    env: "game.AgingTTTEnv",
    exploit_games: int,
    seed: int,
    policy_mode: str,
    traces_dir: Path,
    save_traces: int,
    *,
    trace_tag: str = "",
) -> Dict[str, Any]:
    exploit_games = int(exploit_games)
    if exploit_games <= 0:
        return {
            "games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "win_rate": float("nan"),
            "loss_rate": float("nan"),
            "trace_path": "",
        }

    policy_mode = str(policy_mode).strip().lower() or "logits"
    trace_tag = str(trace_tag)
    loss_traces: List[Dict[str, Any]] = []
    trace_path = traces_dir / f"exploit_losses_seed_{int(seed)}_{agent.ref.agent_id}{trace_tag}.jsonl"

    orig_games = int(exploit_games)
    # Best-response opponent is deterministic, so repeated games from the same start state are redundant.
    if int(exploit_games) > 2:
        exploit_games = 2
        _log(
            f"exploitability[{agent.ref.agent_id}:{policy_mode}]: deterministic opponent -> reducing games "
            f"{int(orig_games)} -> {int(exploit_games)} (one as X, one as O)"
        )

    wins = draws = losses = 0
    total = 0

    br_agent_x = BestResponseSolver(env, agent=agent, agent_player=1, policy_mode=policy_mode)
    br_agent_o = BestResponseSolver(env, agent=agent, agent_player=-1, policy_mode=policy_mode)

    start_t = time.time()
    last_log_t = start_t
    _log(f"exploitability[{agent.ref.agent_id}:{policy_mode}]: start games={exploit_games} seed={int(seed)}")

    for g in range(exploit_games):
        agent_player = 1 if g < (exploit_games // 2) else -1
        br = br_agent_x if int(agent_player) == 1 else br_agent_o

        done = False
        winner = 0
        moves_actions: List[int] = []
        move_records: List[Dict[str, Any]] = []
        states_before: List[Dict[str, Any]] = []
        state = game.EnvState(
            owner=np.zeros((3, 3), dtype=np.int8),
            age=np.zeros((3, 3), dtype=np.int8),
            current_player=1,
            step_count=0,
        )
        while not done:
            remaining = int(env.max_steps) - int(state.step_count)
            states_before.append(_serialize_state_flat(state))
            if int(state.current_player) == int(agent_player):
                legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
                legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
                a = int(agent.choose_action_eval(state, legal_moves=legal, mode=policy_mode))
                actor = "agent"
            else:
                _, best_actions = br.best_response_eval(state, remaining)
                if best_actions:
                    a = int(min(best_actions))
                else:
                    legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
                    legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
                    a = int(legal[0]) if legal else 0
                actor = "br"

            moves_actions.append(int(a))
            move_records.append({"actor": actor, "player": int(state.current_player), "action": int(a)})
            state, done, winner = _fast_step_state(env, state, a)

        total += 1
        outcome = _outcome_value(int(winner), int(agent_player))
        if outcome == 1:
            wins += 1
        elif outcome == 0:
            draws += 1
        else:
            losses += 1
            if len(loss_traces) < int(save_traces):
                loss_traces.append(
                    {
                        "kind": "exploit_loss",
                        "seed": int(seed),
                        "agent_id": agent.ref.agent_id,
                        "ckpt_name": str(Path(agent.ref.ckpt_path).name),
                        "policy_mode": str(policy_mode),
                        "agent_player": int(agent_player),
                        "winner": int(winner),
                        "steps": int(state.step_count),
                        "moves": [int(a) for a in moves_actions],
                        "states_before": states_before,
                        "move_records": move_records,
                        "max_age": int(env.max_age),
                        "max_steps": int(env.max_steps),
                    }
                )
        last_log_t = _maybe_log_progress(
            f"exploitability[{agent.ref.agent_id}:{policy_mode}]",
            g + 1,
            exploit_games,
            start_t,
            last_log_t,
            extra=f"W/D/L={wins}/{draws}/{losses}",
        )

    traces_dir.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in loss_traces:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    win_rate = float(wins) / float(total) if total > 0 else float("nan")
    loss_rate = float(losses) / float(total) if total > 0 else float("nan")
    _log(f"exploitability[{agent.ref.agent_id}:{policy_mode}]: done win_rate={win_rate:.4f} loss_rate={loss_rate:.4f}")
    return {
        "policy_mode": str(policy_mode),
        "games": int(total),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "win_rate": win_rate,
        "loss_rate": loss_rate,
        "trace_path": str(trace_path),
    }


class AnchorPolicy:
    name: str

    def choose_action(self, state: "game.EnvState") -> int:
        raise NotImplementedError


_DETERMINISTIC_ANCHOR_NAMES = {"WinBlock", "ExpiryGreedy"}


def _is_deterministic_anchor(anchor: AnchorPolicy) -> bool:
    # Only treat known deterministic anchors as such; RandomLegal should be stochastic.
    name = str(getattr(anchor, "name", "") or anchor.__class__.__name__)
    return str(name) in set(_DETERMINISTIC_ANCHOR_NAMES)


def _hash_state_u64(state: "game.EnvState", salt: str) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(np.asarray(state.owner, dtype=np.int8).tobytes())
    h.update(np.asarray(state.age, dtype=np.int8).tobytes())
    h.update(int(state.current_player).to_bytes(1, "little", signed=True))
    h.update(int(state.step_count).to_bytes(2, "little", signed=False))
    h.update(str(salt).encode("utf-8"))
    return int.from_bytes(h.digest(), "little", signed=False)


class RandomLegal(AnchorPolicy):
    name = "RandomLegal"

    def choose_action(self, state: "game.EnvState") -> int:
        legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
        legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
        if not legal:
            return 0
        # True randomness (deterministic only via global seeding in run.py).
        return int(legal[int(np.random.randint(0, len(legal)))])


class WinBlock(AnchorPolicy):
    name = "WinBlock"

    def __init__(self, env: "game.AgingTTTEnv"):
        self._env = _fresh_env_like(env)

    def choose_action(self, state: "game.EnvState") -> int:
        player = int(state.current_player)
        legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
        legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
        if not legal:
            return 0

        winning: List[int] = []
        for a in legal:
            _, done, winner = _fast_step_state(self._env, state, int(a))
            if done and int(winner) == player:
                winning.append(int(a))
        if winning:
            return int(min(winning))

        safe: List[int] = []
        for a in legal:
            next_state, done, _ = _fast_step_state(self._env, state, int(a))
            if done:
                safe.append(int(a))
                continue

            opp = int(next_state.current_player)
            opp_legal_mask = (next_state.owner.reshape(-1) == 0).astype(np.float32)
            opp_legal = [i for i in range(9) if float(opp_legal_mask[i]) > 0.5]

            opp_can_win = False
            for oa in opp_legal:
                _, done2, winner2 = _fast_step_state(self._env, next_state, int(oa))
                if done2 and int(winner2) == opp:
                    opp_can_win = True
                    break
            if not opp_can_win:
                safe.append(int(a))

        if safe:
            return int(min(safe))
        return int(min(legal))


class ExpiryGreedy(AnchorPolicy):
    name = "ExpiryGreedy"

    def __init__(self, env: "game.AgingTTTEnv"):
        self._env = _fresh_env_like(env)

    def choose_action(self, state: "game.EnvState") -> int:
        player = int(state.current_player)
        legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
        legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
        if not legal:
            return 0

        best_a = int(min(legal))
        best_score = -1e18
        for a in legal:
            next_state, done, winner = _fast_step_state(self._env, state, int(a))
            if done:
                if int(winner) == player:
                    score = 1e9
                elif int(winner) == 0:
                    score = 0.0
                else:
                    score = -1e9
            else:
                score = float(self._env.phi(next_state.owner, next_state.age, player))

            if score > best_score or (score == best_score and int(a) < best_a):
                best_score = float(score)
                best_a = int(a)
        return int(best_a)


def evaluate_anchors(
    agent: AgentPolicy,
    env: "game.AgingTTTEnv",
    anchors: Sequence[AnchorPolicy],
    anchor_games: int,
    policy_mode: str,
) -> List[Dict[str, Any]]:
    anchor_games = int(anchor_games)
    if anchor_games <= 0:
        return []

    policy_mode = str(policy_mode).strip().lower()
    rows: List[Dict[str, Any]] = []
    _log(
        f"anchors[{agent.ref.agent_id}]: start anchors={len(anchors)} games_per_anchor={anchor_games} policy={policy_mode} "
        "(auto-reduced for deterministic opponents)"
    )
    for anchor in anchors:
        games = int(anchor_games)
        if int(games) > 2 and _is_deterministic_anchor(anchor):
            _log(
                f"anchors[{agent.ref.agent_id}:{anchor.name}]: deterministic opponent -> reducing games "
                f"{int(games)} -> 2 (one as X, one as O)"
            )
            games = 2

        _log(f"anchors[{agent.ref.agent_id}:{anchor.name}]: start games={games}")
        start_t = time.time()
        last_log_t = start_t
        wins = draws = losses = 0
        total_len = 0
        for g in range(games):
            agent_player = 1 if g < (games // 2) else -1
            done = False
            winner = 0
            state = game.EnvState(
                owner=np.zeros((3, 3), dtype=np.int8),
                age=np.zeros((3, 3), dtype=np.int8),
                current_player=1,
                step_count=0,
            )
            while not done:
                legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
                legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
                if int(state.current_player) == int(agent_player):
                    a = int(agent.choose_action_eval(state, legal_moves=legal, mode=policy_mode))
                else:
                    a = int(anchor.choose_action(state))
                    if legal and a not in legal:
                        a = int(min(legal))
                state, done, winner = _fast_step_state(env, state, a)

            total_len += int(state.step_count)
            outcome = _outcome_value(int(winner), int(agent_player))
            if outcome == 1:
                wins += 1
            elif outcome == 0:
                draws += 1
            else:
                losses += 1
            last_log_t = _maybe_log_progress(
                f"anchors[{agent.ref.agent_id}:{anchor.name}]",
                g + 1,
                games,
                start_t,
                last_log_t,
                extra=f"W/D/L={wins}/{draws}/{losses}",
            )

        win_rate = float(wins) / float(games) if games > 0 else float("nan")
        avg_len = float(total_len) / float(games) if games > 0 else float("nan")
        _log(f"anchors[{agent.ref.agent_id}:{anchor.name}]: done win_rate={win_rate:.4f} avg_len={avg_len:.2f}")
        rows.append(
            {
                "agent_id": agent.ref.agent_id,
                "anchor_id": str(anchor.name),
                "games": games,
                "wins": int(wins),
                "draws": int(draws),
                "losses": int(losses),
                "win_rate": win_rate,
                "avg_len": avg_len,
            }
        )

    return rows


def _find_checkpoint_files(ckpt_dir: Path) -> List[Path]:
    if ckpt_dir.is_file():
        return [ckpt_dir]
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"--ckpt_dir is not a directory (or file): {ckpt_dir}")

    patterns = ["ckpt_*_epoch_*.pt", "*.pt"]
    candidates: List[Path] = []
    for pat in patterns:
        candidates = list(ckpt_dir.glob(pat))
        if candidates:
            break

    if not candidates:
        nested = ckpt_dir / "checkpoints"
        if nested.is_dir():
            for pat in patterns:
                candidates = list(nested.glob(pat))
                if candidates:
                    break

    if not candidates:
        raise FileNotFoundError(f"No checkpoint files found under: {ckpt_dir}")

    def sort_key(p: Path) -> tuple[int, int, str, str]:
        num = _parse_ckpt_step_or_epoch(p.name)
        if num is None:
            return (1, 0, str(p.name).lower(), str(p.name))
        return (0, int(num), str(p.name).lower(), str(p.name))

    return sorted(candidates, key=sort_key)


def _latest_checkpoint_path(ckpt_dir: Path) -> Path:
    files = _find_checkpoint_files(ckpt_dir)

    def latest_key(p: Path) -> tuple[int, int, float, str]:
        num = _parse_ckpt_step_or_epoch(p.name)
        if num is None:
            return (0, -1, float(p.stat().st_mtime), str(p.name))
        return (1, int(num), float(p.stat().st_mtime), str(p.name))

    return max(files, key=latest_key)


def _parse_ckpt_step_or_epoch(name: str) -> int | None:
    m = re.search(r"(?:^|[^a-zA-Z0-9])(epoch|step)[^0-9]*(\d+)", str(name))
    if not m:
        return None
    return int(m.group(2))


def select_checkpoints(ckpt_dir: Path, ckpt_arg: str) -> List[Path]:
    ckpt_arg = str(ckpt_arg).strip()
    ckpt_dir = Path(ckpt_dir)

    if ckpt_arg.lower() == "latest":
        return [_latest_checkpoint_path(ckpt_dir)]

    if ckpt_arg.lower() == "all":
        if ckpt_dir.is_file():
            raise SystemExit(f"--ckpt all requires --ckpt_dir to be a directory (got file): {ckpt_dir}")
        return list(_find_checkpoint_files(ckpt_dir))

    p = Path(ckpt_arg)
    if not p.is_absolute():
        # Prefer explicit relative-to-cwd first, then relative to ckpt_dir.
        if not p.exists():
            cand = ckpt_dir / p
            if cand.exists():
                p = cand
            else:
                cand2 = ckpt_dir / "checkpoints" / p
                if cand2.exists():
                    p = cand2
    if not p.is_file():
        raise SystemExit(f"--ckpt {ckpt_arg!r} did not resolve to a checkpoint file (tried: {p})")
    return [p]


@dataclass(frozen=True)
class AgentRef:
    ckpt_path: Path
    agent_index: int
    agent_name: str

    @property
    def agent_id(self) -> str:
        # Stable identifier used in outputs; keep simple for now.
        return str(self.agent_name)


def list_agents(ckpt_path: Path) -> List[AgentRef]:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise SystemExit(f"list_agents expects a checkpoint file path (got: {ckpt_path})")
    ckpt = _load_checkpoint(ckpt_path, device=torch.device("cpu"))

    agents_cfg = ckpt.get("agents_cfg") or {}
    specs = []
    if isinstance(agents_cfg, dict):
        specs = list(agents_cfg.get("agents") or [])

    agent_state_dicts = ckpt.get("agent_state_dicts") or []
    if not isinstance(agent_state_dicts, list) or not agent_state_dicts:
        raise KeyError(f"Checkpoint missing key 'agent_state_dicts' (or empty): {ckpt_path}")

    n_agents = len(agent_state_dicts)
    out: List[AgentRef] = []
    for idx in range(n_agents):
        name = f"agent_{idx}"
        if idx < len(specs) and isinstance(specs[idx], dict):
            spec_name = specs[idx].get("name")
            if isinstance(spec_name, str) and spec_name.strip():
                name = spec_name.strip()
        out.append(AgentRef(ckpt_path=ckpt_path, agent_index=idx, agent_name=name))
    return out


def _build_model(spec: Dict[str, Any]) -> torch.nn.Module:
    arch = spec.get("arch")
    if arch == "line_attention":
        return models.LineAttentionNet(
            in_ch=10,
            d_model=int(spec.get("d_model", 64)),
            heads=int(spec.get("heads", 4)),
        )
    if arch == "tiny_resnet":
        return models.TinyResNet(
            in_ch=10,
            width=int(spec.get("width", 32)),
            blocks=int(spec.get("blocks", 3)),
        )
    raise ValueError(f"Unknown arch: {arch!r}")


class AgentPolicy:
    def __init__(
        self,
        ref: AgentRef,
        model: torch.nn.Module,
        device: torch.device,
        env_cfg: Dict[str, Any],
        az_cfg: Dict[str, Any],
    ):
        self.ref = ref
        self.model = model.to(device)
        self.model.eval()
        self.device = device

        self.env = game.AgingTTTEnv(
            max_age=int(env_cfg.get("max_age", 3)),
            max_steps=int(env_cfg.get("max_steps", 50)),
            step_penalty=float(env_cfg.get("step_penalty", -0.005)),
            shaping_gamma=0.99,
            shaping_scale=float(env_cfg.get("shaping_scale", 0.15)),
            shaping_clip=float(env_cfg.get("shaping_clip", 0.20)),
        )
        self.eval_sims = int(az_cfg.get("eval_sims", 256))
        self.c_puct = float(az_cfg.get("c_puct", 1.75))
        self.symmetry_ensemble_k = int(az_cfg.get("symmetry_ensemble_k", 8))

    def _encode_obs(self, state: "game.EnvState") -> torch.Tensor:
        return self.env.encode(
            state.owner,
            state.age,
            int(state.current_player),
            int(state.step_count),
            int(self.env.max_steps),
            int(self.env.max_age),
        )

    @torch.no_grad()
    def choose_action(self, state: "game.EnvState") -> int:
        obs = self._encode_obs(state).unsqueeze(0).to(self.device)
        legal_mask = (state.owner.reshape(-1) == 0).astype(np.float32)
        mask_t = torch.from_numpy(legal_mask).float().unsqueeze(0).to(self.device)
        logits, _ = game.ensemble_forward(self.model, obs, k=int(self.symmetry_ensemble_k))
        neg_inf = torch.tensor(-1e9, device=logits.device, dtype=logits.dtype)
        logits = torch.where(mask_t > 0.5, logits, neg_inf)
        return int(torch.argmax(logits, dim=-1).item())

    def choose_action_eval(self, state: "game.EnvState", legal_moves: Sequence[int], mode: str) -> int:
        mode = str(mode).strip().lower()
        if mode == "logits":
            a = int(self.choose_action(state))
        elif mode == "mcts":
            if not callable(getattr(az_league, "mcts_action", None)):
                raise RuntimeError(
                    "--policy mcts requested, but az/az_league.py does not expose mcts_action(...). "
                    "Re-run with --policy logits or update az/az_league.py."
                )
            a = int(self.choose_action_mcts(state))
        else:
            raise ValueError(f"Invalid policy mode: {mode!r} (expected: logits|mcts)")

        if legal_moves and int(a) not in set(int(x) for x in legal_moves):
            return int(min(int(x) for x in legal_moves))
        return int(a)

    def choose_action_mcts(self, state: "game.EnvState") -> int:
        self.env.load_state(state)
        return int(
            az_league.mcts_action(
                env=self.env,
                agent=self,  # duck-typed: needs .model and .device
                sims=int(self.eval_sims),
                c_puct=float(self.c_puct),
                temperature=0.0,
                ensemble_k=int(self.symmetry_ensemble_k),
            )
        )


def load_agent(agent_ref: AgentRef, device: torch.device) -> AgentPolicy:
    ckpt = _load_checkpoint(agent_ref.ckpt_path, device=torch.device("cpu"))

    agents_cfg = (ckpt.get("agents_cfg") or {}) if isinstance(ckpt.get("agents_cfg"), dict) else {}
    training_cfg = (ckpt.get("training_cfg") or {}) if isinstance(ckpt.get("training_cfg"), dict) else {}

    specs = list((agents_cfg.get("agents") or []) if isinstance(agents_cfg.get("agents"), list) else [])
    if agent_ref.agent_index < len(specs) and isinstance(specs[agent_ref.agent_index], dict):
        spec = dict(specs[agent_ref.agent_index])
    else:
        spec = {"arch": "tiny_resnet", "width": 32, "blocks": 3}

    state_dicts = ckpt.get("agent_state_dicts") or []
    if not isinstance(state_dicts, list) or agent_ref.agent_index >= len(state_dicts):
        raise IndexError(f"agent_index out of range for checkpoint: {agent_ref.agent_index}")

    model = _build_model(spec)
    model.load_state_dict(state_dicts[agent_ref.agent_index])

    env_cfg = (training_cfg.get("env") or {}) if isinstance(training_cfg.get("env"), dict) else {}
    az_cfg = (training_cfg.get("az") or {}) if isinstance(training_cfg.get("az"), dict) else {}
    return AgentPolicy(ref=agent_ref, model=model, device=device, env_cfg=env_cfg, az_cfg=az_cfg)


def _write_csv_header(path: Path, fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writeheader()


def _append_csv_row(path: Path, fieldnames: Sequence[str], row: Dict[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writerow(row)


def _init_output_dir(out_dir: Path) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "traces").mkdir(parents=True, exist_ok=True)
    (out_dir / "suite").mkdir(parents=True, exist_ok=True)
    (out_dir / "cache").mkdir(parents=True, exist_ok=True)

    paths = {
        "summary": out_dir / "summary.json",
        "suite_metrics": out_dir / "suite_metrics.csv",
        "anchors": out_dir / "anchors.csv",
        "exploitability": out_dir / "exploitability.csv",
        "leaderboard": out_dir / "leaderboard.csv",
    }

    _write_csv_header(
        paths["suite_metrics"],
        [
            "agent_id",
            "policy_mode",
            "suite_seed",
            "suite_size",
            "n_win",
            "n_draw",
            "n_loss",
            "n_critical",
            "top1_optimal_move_acc",
            "critical_top1_acc",
            "blunder_win_rate",
            "blunder_draw_to_loss_rate",
            "notes",
        ],
    )
    _write_csv_header(
        paths["anchors"],
        ["agent_id", "anchor_id", "policy_mode", "games", "wins", "draws", "losses", "win_rate", "avg_len", "notes"],
    )
    _write_csv_header(
        paths["exploitability"],
        ["agent_id", "policy_mode", "games", "wins", "draws", "losses", "win_rate", "loss_rate", "notes"],
    )
    _write_csv_header(
        paths["leaderboard"],
        [
            "rank",
            "agent_id",
            "policy_mode",
            "blunder_draw_to_loss_rate",
            "blunder_win_rate",
            "critical_top1_acc",
            "exploit_loss_rate",
            "anchor_mean_win_rate",
            "notes",
        ],
    )

    # Create an initial summary.json placeholder (updated during the run).
    paths["summary"].write_text(
        json.dumps({"status": "running", "phase": "init", "timestamp": _utc_timestamp()}, indent=2) + "\n",
        encoding="utf-8",
    )

    return paths


def _select_agents(all_agents: Sequence[AgentRef], selector: str) -> List[AgentRef]:
    selector = str(selector).strip()
    if selector.lower() == "all":
        return list(all_agents)

    if selector.isdigit() or (selector.startswith("-") and selector[1:].isdigit()):
        idx = int(selector)
        if not (0 <= idx < len(all_agents)):
            raise SystemExit(f"--agent index out of range (0..{len(all_agents)-1}): {idx}")
        return [all_agents[idx]]

    exact = [a for a in all_agents if a.agent_name == selector]
    if len(exact) == 1:
        return exact

    lower = selector.lower()
    ci = [a for a in all_agents if a.agent_name.lower() == lower]
    if len(ci) == 1:
        return ci

    available = ", ".join([f"{a.agent_index}:{a.agent_name}" for a in all_agents])
    raise SystemExit(f"--agent {selector!r} not found. Available: {available}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate Aging Tic-Tac-Toe agents (FULL EVAL).",
        epilog=(
            "Examples:\n"
            "  python run.py --ckpt_dir PATH --ckpt latest --agent all --policy both --record_blunder_games 1 --blunder_games_limit 20\n"
            "  python tools/replay_jsonl.py --file eval_out/.../traces/exploit_losses_seed_0_<agent>_logits.jsonl --index 0\n"
            "  python tools/replay_jsonl.py --file eval_out/.../traces/blunder_punish_seed_0_<agent>_logits.jsonl --index 0\n"
            "  python tools/replay_gallery.py --file eval_out/.../traces/blunder_punish_seed_0_<agent>_logits.jsonl\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--ckpt_dir", type=str, required=True, help="Checkpoint directory (or a .pt file).")
    ap.add_argument("--ckpt", type=str, default="latest", help="latest | all | FILE (default: latest; all is sorted oldest->newest)")
    ap.add_argument("--agent", type=str, default="all", help="all | NAME | INDEX")
    ap.add_argument(
        "--policy",
        type=str,
        default="logits",
        choices=["logits", "mcts", "both"],
        help="Policy mode for FULL eval (suite+exploitability+anchors). Use 'both' to run twice.",
    )
    ap.add_argument("--out_dir", type=str, default="", help="Output directory (default: ./eval_out/<ckpt_dir_name>/)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suite_seed", type=int, default=None, help="Seed for suite generation (default: --seed).")
    ap.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    ap.add_argument("--suite_size", type=int, default=2000)
    ap.add_argument("--regen_suite", action="store_true", help="Regenerate suite even if cached suite exists.")
    ap.add_argument(
        "--record_blunder_games",
        type=int,
        default=1,
        choices=[0, 1],
        help="Record best-response 'punish' replays for suite blunders (default: 1).",
    )
    ap.add_argument(
        "--blunder_games_limit",
        type=int,
        default=20,
        help="Max punish replays to save per agent (default: 20).",
    )
    ap.add_argument("--anchor_games", type=int, default=400)
    ap.add_argument("--exploit_games", type=int, default=400)
    ap.add_argument("--save_traces", type=int, default=20)
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    ckpt_dir = Path(args.ckpt_dir)
    device = _select_device(args.device)
    _set_seed(int(args.seed))

    eval_policy_arg = str(args.policy).strip().lower()
    eval_policy_modes = ["logits", "mcts"] if eval_policy_arg == "both" else [eval_policy_arg]

    if "mcts" in set(eval_policy_modes):
        if not callable(getattr(az_league, "mcts_action", None)):
            raise SystemExit(
                "--policy mcts requested, but az/az_league.py does not expose mcts_action(...). "
                "Re-run with --policy logits or update az/az_league.py."
            )

    ckpt_files = select_checkpoints(ckpt_dir, args.ckpt)

    if args.out_dir.strip():
        base_out_dir = Path(args.out_dir)
    else:
        base_out_dir = Path("eval_out") / ckpt_dir.name

    timestamp = _utc_timestamp()
    suite_seed = int(args.seed) if args.suite_seed is None else int(args.suite_seed)

    _log(
        f"Eval start: ckpt_dir={ckpt_dir} ckpt={str(args.ckpt)!r} agent={str(args.agent)!r} "
        f"device={device} seed={int(args.seed)} suite_seed={int(suite_seed)} suite_size={int(args.suite_size)} "
        f"policy={str(args.policy)!r} out_dir={base_out_dir} "
        f"record_blunder_games={int(getattr(args, 'record_blunder_games', 1))} "
        f"blunder_games_limit={int(getattr(args, 'blunder_games_limit', 20))}"
    )
    _log(f"Checkpoints selected ({len(ckpt_files)}): {', '.join([p.name for p in ckpt_files])}")

    multi_ckpt = len(ckpt_files) > 1

    suite_fields = [
        "agent_id",
        "policy_mode",
        "suite_seed",
        "suite_size",
        "n_win",
        "n_draw",
        "n_loss",
        "n_critical",
        "top1_optimal_move_acc",
        "critical_top1_acc",
        "blunder_win_rate",
        "blunder_draw_to_loss_rate",
        "notes",
    ]
    exploit_fields = ["agent_id", "policy_mode", "games", "wins", "draws", "losses", "win_rate", "loss_rate", "notes"]
    anchor_fields = ["agent_id", "anchor_id", "policy_mode", "games", "wins", "draws", "losses", "win_rate", "avg_len", "notes"]
    leaderboard_fields = [
        "rank",
        "agent_id",
        "policy_mode",
        "blunder_draw_to_loss_rate",
        "blunder_win_rate",
        "critical_top1_acc",
        "exploit_loss_rate",
        "anchor_mean_win_rate",
        "notes",
    ]

    n_ckpts = len(ckpt_files)
    for ckpt_i, ckpt_path in enumerate(ckpt_files, start=1):
        ckpt_out_dir = (base_out_dir / ckpt_path.stem) if multi_ckpt else base_out_dir
        paths = _init_output_dir(ckpt_out_dir)

        oracle_cache_path = ckpt_out_dir / "cache" / "oracle_cache.pt"
        suite_path = ckpt_out_dir / "suite" / f"suite_seed_{suite_seed}.jsonl"

        agent_results: List[Dict[str, Any]] = []
        suite_meta: Dict[str, Any] = {}
        summary_agents: List[Dict[str, Any]] = []
        reg_report: Dict[str, Any] = {}
        reg_ok = False

        summary: Dict[str, Any] = {
            "status": "running",
            "phase": "init",
            "timestamp": timestamp,
            "out_dir": str(ckpt_out_dir),
            "ckpt_dir": str(ckpt_dir),
            "ckpt_file": str(ckpt_path),
            "ckpt_name": str(ckpt_path.name),
            "ckpt_selector": str(args.ckpt),
            "agent_selector": str(args.agent),
            "policy_mode": str(args.policy),
            "policy_modes": list(eval_policy_modes),
            "device": str(device),
            "seed": int(args.seed),
            "suite_seed": int(suite_seed),
            "suite_size": int(args.suite_size),
            "suite_path": str(suite_path),
            "oracle_cache_path": str(oracle_cache_path),
            "anchor_games": int(args.anchor_games),
            "exploit_games": int(args.exploit_games),
            "save_traces": int(args.save_traces),
            "regen_suite": bool(args.regen_suite),
            "record_blunder_games": bool(int(getattr(args, "record_blunder_games", 1))),
            "blunder_games_limit": int(getattr(args, "blunder_games_limit", 20)),
            "suite_policy_modes": list(eval_policy_modes),
            "anchors_policy_modes": list(eval_policy_modes),
            "exploitability_policy_modes": list(eval_policy_modes),
        }

        def write_summary(**updates: Any) -> None:
            summary.update(updates)
            paths["summary"].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        write_summary()
        _log(f"--- [{ckpt_i}/{n_ckpts}] checkpoint={ckpt_path} out_dir={ckpt_out_dir} ---")
        started_t = time.time()

        try:
            write_summary(phase="loading_checkpoint")
            _log("Loading checkpoint (cpu)...")
            ckpt_cpu = _load_checkpoint(ckpt_path, device=torch.device("cpu"))
            training_cfg = (ckpt_cpu.get("training_cfg") or {}) if isinstance(ckpt_cpu.get("training_cfg"), dict) else {}
            env_cfg = (training_cfg.get("env") or {}) if isinstance(training_cfg.get("env"), dict) else {}

            env_for_tests = game.AgingTTTEnv(
                max_age=int(env_cfg.get("max_age", 3)),
                max_steps=int(env_cfg.get("max_steps", 50)),
                step_penalty=float(env_cfg.get("step_penalty", -0.005)),
                shaping_gamma=0.99,
                shaping_scale=float(env_cfg.get("shaping_scale", 0.15)),
                shaping_clip=float(env_cfg.get("shaping_clip", 0.20)),
            )

            write_summary(phase="listing_agents")
            agents_all = list_agents(ckpt_path)
            agents_sel = _select_agents(agents_all, args.agent)
            summary_agents = [
                {
                    "agent_id": ref.agent_id,
                    "agent_name": ref.agent_name,
                    "agent_index": ref.agent_index,
                    "seed": int(args.seed),
                    "timestamp": timestamp,
                }
                for ref in agents_sel
            ]
            write_summary(agents=summary_agents)
            _log(f"Agents selected: {len(agents_sel)}/{len(agents_all)}")

            write_summary(phase="regression_tests")
            _log("Running regression tests...")
            reg_ok, reg_report = run_regression_tests(env_for_tests)
            write_summary(regression_ok=bool(reg_ok), regression_tests=reg_report)
            _log(f"Regression: ok={bool(reg_ok)}")
            if not reg_ok:
                write_summary(status="regression_failed", phase="done", duration_s=float(time.time() - started_t))
                _log("Regression failed; skipping checkpoint.")
                continue

            # Oracle (with persistent cache).
            write_summary(phase="oracle_init")
            _log(f"Initializing oracle (cache={oracle_cache_path}) ...")
            oracle = OracleSolver(env_for_tests, cache_path=oracle_cache_path)
            oracle_cache_entries = int(len(getattr(oracle, "_cache", {}) or {}))
            write_summary(oracle_cache_entries=oracle_cache_entries)
            _log(f"Oracle cache entries: {oracle_cache_entries}")

            write_summary(phase="suite")
            suite: List[SuiteItem] = []
            if suite_path.exists() and not bool(args.regen_suite):
                _log(f"Loading suite: {suite_path}")
                suite_meta, suite = _load_suite_jsonl(suite_path)
                if len(suite) != int(args.suite_size):
                    raise SystemExit(
                        f"Suite cache exists but size mismatched at {suite_path} "
                        f"(cached={len(suite)} requested={int(args.suite_size)}). "
                        "Delete the file, pass --regen_suite, or pick matching --suite_size to regenerate."
                    )

                # Validate cached suite integrity: optimal actions must be legal for the stored state.
                invalid = 0
                bad_examples: List[str] = []
                for i, it in enumerate(suite):
                    try:
                        st = _deserialize_state(it.state)
                        occ = (np.asarray(st.owner, dtype=np.int8).reshape(-1) != 0)
                        bad = [int(a) for a in it.oracle_optimal_actions if 0 <= int(a) < 9 and bool(occ[int(a)])]
                        if bad:
                            invalid += 1
                            if len(bad_examples) < 3:
                                bad_examples.append(f"idx={i} bad={bad} owner={np.asarray(st.owner, dtype=np.int8).reshape(-1).tolist()}")
                    except Exception:
                        invalid += 1
                        if len(bad_examples) < 3:
                            bad_examples.append(f"idx={i} (failed to validate)")
                if invalid > 0:
                    raise SystemExit(
                        f"Suite cache {suite_path} contains {invalid}/{len(suite)} invalid items where oracle_optimal_actions are illegal. "
                        "This usually means the suite was generated with an older buggy oracle cache. "
                        "Re-run with --regen_suite to regenerate.\n"
                        + "\n".join(bad_examples)
                    )
                write_summary(suite_meta=suite_meta, suite_cached=True)
            else:
                if suite_path.exists():
                    _log(f"Regenerating suite (overwriting): {suite_path}")
                else:
                    _log(f"Generating suite: size={int(args.suite_size)} seed={int(suite_seed)}")
                suite = generate_suite(
                    _fresh_env_like(env_for_tests),
                    suite_size=int(args.suite_size),
                    suite_seed=suite_seed,
                    oracle=oracle,
                )
                suite_meta = {
                    "suite_seed": int(suite_seed),
                    "suite_size": int(args.suite_size),
                    "generated_at": timestamp,
                    "max_age": int(env_for_tests.max_age),
                    "max_steps": int(env_for_tests.max_steps),
                }
                _save_suite_jsonl(suite_path, suite_meta, suite)
                write_summary(suite_meta=suite_meta, suite_cached=False)

            anchors: List[AnchorPolicy] = [
                RandomLegal(),
                WinBlock(env_for_tests),
                ExpiryGreedy(env_for_tests),
            ]

            total_evals = int(len(agents_sel)) * int(len(eval_policy_modes))
            write_summary(phase="evaluating_agents", agent_progress={"done": 0, "total": int(total_evals)})
            eval_done = 0

            for agent_i, ref in enumerate(agents_sel, start=1):
                write_summary(
                    phase="loading_agent",
                    agent_progress={"done": int(eval_done), "total": int(total_evals), "current": str(ref.agent_id)},
                    results=agent_results,
                )
                _log(f"[{agent_i}/{len(agents_sel)}] Loading agent={ref.agent_id!r} (index={ref.agent_index})")

                agent = load_agent(ref, device=device)

                for pol in eval_policy_modes:
                    policy_mode = str(pol).strip().lower() or "logits"
                    trace_tag = ""
                    if len(eval_policy_modes) > 1 or policy_mode != "logits":
                        trace_tag = f"_{policy_mode}"

                    write_summary(
                        phase="evaluating_agent",
                        agent_progress={
                            "done": int(eval_done),
                            "total": int(total_evals),
                            "current": f"{ref.agent_id}:{policy_mode}",
                        },
                        results=agent_results,
                    )
                    _log(
                        f"[{eval_done + 1}/{total_evals}] Evaluating agent={ref.agent_id!r} "
                        f"(index={ref.agent_index}) policy={policy_mode}"
                    )

                    # Make each policy-mode evaluation deterministic and independent of previous work.
                    _set_seed(int(args.seed))

                    _log(f"Suite metrics ({policy_mode})...")
                    suite_metrics = evaluate_suite_metrics(
                        agent=agent,
                        env=env_for_tests,
                        oracle=oracle,
                        suite=suite,
                        traces_dir=ckpt_out_dir / "traces",
                        save_traces=int(args.save_traces),
                        suite_seed=suite_seed,
                        policy_mode=str(policy_mode),
                        trace_tag=str(trace_tag),
                        record_blunder_games=bool(int(getattr(args, "record_blunder_games", 1))),
                        blunder_games_limit=int(getattr(args, "blunder_games_limit", 20)),
                        ckpt_name=str(ckpt_path.name),
                    )

                    _append_csv_row(
                        paths["suite_metrics"],
                        suite_fields,
                        {
                            "agent_id": ref.agent_id,
                            "policy_mode": str(policy_mode),
                            "suite_seed": suite_metrics["suite_seed"],
                            "suite_size": suite_metrics["suite_size"],
                            "n_win": suite_metrics["n_win"],
                            "n_draw": suite_metrics["n_draw"],
                            "n_loss": suite_metrics["n_loss"],
                            "n_critical": suite_metrics["n_critical"],
                            "top1_optimal_move_acc": suite_metrics["top1_optimal_move_acc"],
                            "critical_top1_acc": suite_metrics["critical_top1_acc"],
                            "blunder_win_rate": suite_metrics["blunder_win_rate"],
                            "blunder_draw_to_loss_rate": suite_metrics["blunder_draw_to_loss_rate"],
                            "notes": "",
                        },
                    )

                    _log(f"Exploitability ({policy_mode})...")
                    exploit = evaluate_exploitability(
                        agent=agent,
                        env=_fresh_env_like(env_for_tests),
                        exploit_games=int(args.exploit_games),
                        seed=int(args.seed),
                        policy_mode=str(policy_mode),
                        trace_tag=str(trace_tag),
                        traces_dir=ckpt_out_dir / "traces",
                        save_traces=int(args.save_traces),
                    )
                    _append_csv_row(
                        paths["exploitability"],
                        exploit_fields,
                        {
                            "agent_id": ref.agent_id,
                            "policy_mode": str(policy_mode),
                            "games": exploit["games"],
                            "wins": exploit["wins"],
                            "draws": exploit["draws"],
                            "losses": exploit["losses"],
                            "win_rate": exploit["win_rate"],
                            "loss_rate": exploit["loss_rate"],
                            "notes": "",
                        },
                    )

                    _log(f"Anchors ({policy_mode})...")
                    pol_rows = evaluate_anchors(
                        agent=agent,
                        env=_fresh_env_like(env_for_tests),
                        anchors=anchors,
                        anchor_games=int(args.anchor_games),
                        policy_mode=str(policy_mode),
                    )
                    for row in pol_rows:
                        _append_csv_row(
                            paths["anchors"],
                            anchor_fields,
                            {
                                **row,
                                "policy_mode": str(policy_mode),
                                "notes": "",
                            },
                        )
                    anchor_mean_win_rate = float(np.mean([r["win_rate"] for r in pol_rows])) if pol_rows else float("nan")

                    agent_results.append(
                        {
                            "agent_id": ref.agent_id,
                            "policy_mode": str(policy_mode),
                            "suite_metrics": suite_metrics,
                            "exploitability": exploit,
                            "anchor_mean_win_rate": anchor_mean_win_rate,
                        }
                    )
                    eval_done += 1
                    write_summary(
                        agent_progress={
                            "done": int(eval_done),
                            "total": int(total_evals),
                            "current": f"{ref.agent_id}:{policy_mode}",
                        },
                        results=agent_results,
                    )

            # Leaderboard ranking.
            write_summary(phase="leaderboard", results=agent_results)

            def nan_hi(x: float) -> float:
                return float("inf") if x != x else float(x)

            def nan_lo(x: float) -> float:
                return float("-inf") if x != x else float(x)

            for pol in eval_policy_modes:
                policy_mode = str(pol).strip().lower() or "logits"
                subset = [r for r in agent_results if str(r.get("policy_mode", "")).strip().lower() == policy_mode]
                ranked = sorted(
                    subset,
                    key=lambda r: (
                        nan_hi(float(r["suite_metrics"]["blunder_draw_to_loss_rate"])),
                        nan_hi(float(r["suite_metrics"]["blunder_win_rate"])),
                        -nan_lo(float(r["suite_metrics"]["critical_top1_acc"])),
                        nan_hi(float(r["exploitability"]["loss_rate"])),
                        -nan_lo(float(r["anchor_mean_win_rate"])),
                        str(r["agent_id"]),
                    ),
                )

                for rank, r in enumerate(ranked, start=1):
                    _append_csv_row(
                        paths["leaderboard"],
                        leaderboard_fields,
                        {
                            "rank": int(rank),
                            "agent_id": r["agent_id"],
                            "policy_mode": str(policy_mode),
                            "blunder_draw_to_loss_rate": r["suite_metrics"]["blunder_draw_to_loss_rate"],
                            "blunder_win_rate": r["suite_metrics"]["blunder_win_rate"],
                            "critical_top1_acc": r["suite_metrics"]["critical_top1_acc"],
                            "exploit_loss_rate": r["exploitability"]["loss_rate"],
                            "anchor_mean_win_rate": r["anchor_mean_win_rate"],
                            "notes": "",
                        },
                    )

            duration_s = float(time.time() - started_t)
            write_summary(
                status="ok",
                phase="saving_cache",
                duration_s=duration_s,
                regression_ok=True,
                suite_meta=suite_meta,
                results=agent_results,
            )

            cache_saved = False
            try:
                _log(f"Saving oracle cache -> {oracle_cache_path}")
                oracle.save_cache()
                cache_saved = True
            except Exception as exc:
                warn = f"Failed to save oracle cache: {exc}"
                _log(f"WARNING: {warn}")
                warnings = list(summary.get("warnings") or [])
                warnings.append(warn)
                write_summary(warnings=warnings)

            write_summary(phase="done", oracle_cache_saved=bool(cache_saved))
            _log(f"Done [{ckpt_i}/{n_ckpts}] {ckpt_path.name} in {_format_seconds(duration_s)}")
        except KeyboardInterrupt:
            duration_s = float(time.time() - started_t)
            _log("Interrupted (KeyboardInterrupt). Writing summary and exiting.")
            write_summary(
                status="interrupted",
                phase="interrupted",
                duration_s=duration_s,
                regression_ok=bool(reg_ok),
                regression_tests=reg_report,
                agents=summary_agents,
                suite_meta=suite_meta,
                results=agent_results,
                error="KeyboardInterrupt",
            )
            raise
        except BaseException as exc:
            duration_s = float(time.time() - started_t)
            _log(f"ERROR: {exc}")
            write_summary(
                status="error",
                phase="error",
                duration_s=duration_s,
                regression_ok=bool(reg_ok),
                regression_tests=reg_report,
                agents=summary_agents,
                suite_meta=suite_meta,
                results=agent_results,
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            raise


if __name__ == "__main__":
    main()
