from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _ensure_repo_root_on_path() -> Path:
    here = Path(__file__).resolve()
    repo_root = here.parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return repo_root


_ensure_repo_root_on_path()
import run as eval_run  # noqa: E402


def _player_sym(player: int) -> str:
    if int(player) == 1:
        return "X"
    if int(player) == -1:
        return "O"
    return str(int(player))


def _agent_result(*, winner: int, agent_player: int) -> str:
    if int(winner) == 0:
        return "draw"
    return "agent_win" if int(winner) == int(agent_player) else "agent_loss"


def _read_jsonl_record(path: Path, index: int) -> Dict[str, Any]:
    idx = 0
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if idx == int(index):
                return json.loads(line)
            idx += 1
    raise SystemExit(f"--index {index} out of range (found {idx} records) in {path}")


def _coerce_moves(obj: Dict[str, Any]) -> List[int]:
    moves = obj.get("moves")
    if isinstance(moves, list):
        if not moves:
            return []
        if all(isinstance(x, (int, float)) for x in moves):
            return [int(x) for x in moves]
        if all(isinstance(x, dict) for x in moves):
            out: List[int] = []
            for m in moves:
                if "action" not in m:
                    raise SystemExit("Record has moves as objects but missing 'action'.")
                out.append(int(m["action"]))
            return out

    # Some records may store detailed move objects under a different key.
    move_records = obj.get("move_records")
    if isinstance(move_records, list) and all(isinstance(x, dict) for x in move_records):
        out = []
        for m in move_records:
            if "action" not in m:
                raise SystemExit("Record has move_records but missing 'action'.")
            out.append(int(m["action"]))
        return out

    raise SystemExit("Replay record missing moves (expected list[int] or list[{'action':...}]).")


def _parse_grid9(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.int8)
    if arr.shape == (3, 3):
        return arr
    if arr.size == 9:
        return arr.reshape(3, 3)
    raise ValueError(f"Expected 3x3 or 9 elements, got shape={arr.shape}")


def _parse_state(obj: Dict[str, Any]) -> "eval_run.game.EnvState":
    owner = _parse_grid9(obj["owner"])
    age = _parse_grid9(obj["age"])
    return eval_run.game.EnvState(
        owner=owner,
        age=age,
        current_player=int(obj.get("current_player", 1)),
        step_count=int(obj.get("step_count", 0)),
    )


def _board_ascii(owner: np.ndarray, age: np.ndarray, *, show_ages: bool) -> str:
    def cell(r: int, c: int) -> str:
        o = int(owner[r, c])
        if o == 0:
            return "."
        sym = "X" if o == 1 else "O"
        if not show_ages:
            return sym
        a = int(age[r, c]) + 1  # 1-based for display
        return f"{sym}{a}"

    lines: List[str] = []
    for r in range(3):
        row = [cell(r, c) for c in range(3)]
        if show_ages:
            row = [x.ljust(2) for x in row]
        lines.append(" ".join(row))
    return "\n".join(lines)


def _env_from_record(obj: Dict[str, Any]) -> "eval_run.game.AgingTTTEnv":
    max_age = int(obj.get("max_age", 3))
    max_steps = int(obj.get("max_steps", 50))
    return eval_run.game.AgingTTTEnv(max_age=max_age, max_steps=max_steps)


def replay_record(
    obj: Dict[str, Any],
    *,
    max_moves: int | None,
    show_ages: bool,
    use_fast_step: bool,
) -> None:
    kind = str(obj.get("kind", "replay"))
    agent_id = str(obj.get("agent_id", ""))
    agent_player = int(obj.get("agent_player", 0))
    winner = int(obj.get("winner", 0))
    moves = _coerce_moves(obj)
    total_moves = len(moves)

    agent_sym = _player_sym(agent_player) if int(agent_player) in (1, -1) else str(int(agent_player))
    winner_sym = "draw" if int(winner) == 0 else _player_sym(winner)
    print(
        f"kind={kind} agent_id={agent_id} agent_player={agent_player}({agent_sym}) "
        f"winner={winner}({winner_sym}) total_moves={total_moves}"
    )

    meta_bits: List[str] = []
    if "seed" in obj:
        meta_bits.append(f"seed={obj.get('seed')}")
    if obj.get("ckpt_name"):
        meta_bits.append(f"ckpt_name={obj.get('ckpt_name')}")
    if obj.get("policy_mode"):
        meta_bits.append(f"policy_mode={obj.get('policy_mode')}")
    if meta_bits:
        print("meta: " + " ".join(meta_bits))

    print(f"expected_result={_agent_result(winner=winner, agent_player=agent_player)}")

    notes = obj.get("notes")
    if isinstance(notes, dict) and notes:
        print("notes=" + json.dumps(notes, ensure_ascii=False))

    env = _env_from_record(obj)

    # Start state selection:
    start_state = eval_run.game.EnvState(
        owner=np.zeros((3, 3), dtype=np.int8),
        age=np.zeros((3, 3), dtype=np.int8),
        current_player=1,
        step_count=0,
    )
    states_before = obj.get("states_before")
    if isinstance(states_before, list) and states_before:
        try:
            start_state = _parse_state(dict(states_before[0]))
        except Exception:
            pass

    if use_fast_step:
        state = start_state
        done = False
        w = int(winner)
        for ply, action in enumerate(moves):
            if max_moves is not None and ply >= int(max_moves):
                break

            player = int(state.current_player)
            who = "agent" if int(player) == int(agent_player) else "opp"
            r, c = divmod(int(action), 3)
            print(f"\nply {ply} | to_move={_player_sym(player)}({who}) | action={int(action)} ({r},{c})")

            state, done, w = eval_run._fast_step_state(env, state, int(action))
            print(_board_ascii(state.owner, state.age, show_ages=show_ages))
            if done:
                w_sym = "draw" if int(w) == 0 else _player_sym(int(w))
                print(
                    f"done winner={int(w)}({w_sym}) step_count={int(state.step_count)} "
                    f"result={_agent_result(winner=int(w), agent_player=agent_player)}"
                )
                break

        if not done:
            print(
                f"stopped done=0 step_count={int(state.step_count)} "
                f"(max_moves={int(max_moves) if max_moves is not None else 'None'})"
            )
        return

    # Slow path: use primeri env.step()
    env.reset(start_player=int(start_state.current_player))
    env.load_state(start_state)
    done = False
    w = 0
    for ply, action in enumerate(moves):
        if max_moves is not None and ply >= int(max_moves):
            break

        player = int(env.current_player)
        who = "agent" if int(player) == int(agent_player) else "opp"
        r, c = divmod(int(action), 3)
        print(f"\nply {ply} | to_move={_player_sym(player)}({who}) | action={int(action)} ({r},{c})")

        _, done, w = env.step(int(action))
        print(_board_ascii(env.owner, env.age, show_ages=show_ages))
        if done:
            w_sym = "draw" if int(w) == 0 else _player_sym(int(w))
            print(
                f"done winner={int(w)}({w_sym}) step_count={int(env.step_count)} "
                f"result={_agent_result(winner=int(w), agent_player=agent_player)}"
            )
            break

    if not done:
        print(
            f"stopped done=0 step_count={int(env.step_count)} "
            f"(max_moves={int(max_moves) if max_moves is not None else 'None'})"
        )


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Replay a JSONL game record (exploit_loss / blunder_punish / etc).")
    ap.add_argument("--file", type=str, required=True, help="Path to a .jsonl file (one replay per line).")
    ap.add_argument("--index", type=int, default=0, help="Which line/record to replay (0-based).")
    ap.add_argument("--max_moves", type=int, default=None, help="Stop after printing this many moves.")
    ap.add_argument("--show_ages", type=int, default=1, choices=[0, 1], help="Show piece ages in the board (default: 1).")
    ap.add_argument("--use_fast_step", type=int, default=1, choices=[0, 1], help="Use run.py _fast_step_state for transitions.")
    return ap.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    rec = _read_jsonl_record(Path(args.file), int(args.index))
    replay_record(
        rec,
        max_moves=args.max_moves if args.max_moves is None else int(args.max_moves),
        show_ages=bool(int(args.show_ages)),
        use_fast_step=bool(int(args.use_fast_step)),
    )


if __name__ == "__main__":
    main()
