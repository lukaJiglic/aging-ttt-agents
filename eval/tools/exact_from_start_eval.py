from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


def _ensure_repo_root_on_path() -> Path:
    here = Path(__file__).resolve()
    repo_root: Path | None = None
    for p in [here.parent, *here.parents]:
        if (p / "eval").is_dir():
            repo_root = p
            break
    if repo_root is None:
        raise RuntimeError("Could not find repo root with eval/")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return repo_root


_ensure_repo_root_on_path()
from eval import run as eval_run  # noqa: E402


class _TimeLimitExceeded(RuntimeError):
    pass


def _utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _fmt_s(seconds: float) -> str:
    s = float(seconds)
    if s < 60:
        return f"{s:.2f}s"
    m = int(s // 60)
    r = s - 60 * m
    return f"{m}m{r:.1f}s"


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{ts}] [exact] {msg}", flush=True)


def _select_agents(all_agents: Sequence["eval_run.AgentRef"], selector: str) -> List["eval_run.AgentRef"]:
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


def _legal_moves(state: "eval_run.game.EnvState") -> List[int]:
    owner = np.asarray(state.owner, dtype=np.int8).reshape(-1)
    return [int(i) for i in range(9) if int(owner[i]) == 0]


def _agent_outcome_counts(winner: int, agent_player: int) -> Tuple[int, int, int]:
    if int(winner) == 0:
        return (0, 1, 0)
    if int(winner) == int(agent_player):
        return (1, 0, 0)
    return (0, 0, 1)


def _agent_outcome_value(winner: int, agent_player: int) -> int:
    if int(winner) == 0:
        return 0
    return 1 if int(winner) == int(agent_player) else -1


def _deterministic_agent_action(
    agent: "eval_run.AgentPolicy",
    state: "eval_run.game.EnvState",
    legal_moves: Sequence[int],
    *,
    policy_mode: str,
) -> int:
    a = int(agent.choose_action_eval(state, legal_moves=list(legal_moves), mode=str(policy_mode)))
    if legal_moves and int(a) not in set(int(x) for x in legal_moves):
        return int(min(int(x) for x in legal_moves))
    return int(a)


def _canonical_key(state: "eval_run.game.EnvState", remaining_moves: int) -> Tuple[bytes, int, int]:
    """
    Canonicalize (owner, age) under D4 symmetries and return a hashable key.

    Key components:
      - canonical bytes for owner+age (3x3 int8 bytes, owner then age)
      - current_player
      - remaining_moves
    """
    best: Optional[bytes] = None
    owner_m = np.asarray(state.owner, dtype=np.int8).reshape(3, 3)
    age_m = np.asarray(state.age, dtype=np.int8).reshape(3, 3)
    for k in range(8):
        owner_k = eval_run.game.apply_symmetry_np(owner_m, int(k))
        age_k = eval_run.game.apply_symmetry_np(age_m, int(k))
        candidate = np.asarray(owner_k, dtype=np.int8).tobytes() + np.asarray(age_k, dtype=np.int8).tobytes()
        if best is None or candidate < best:
            best = candidate
    if best is None:
        best = owner_m.astype(np.int8).tobytes() + age_m.astype(np.int8).tobytes()
    return (best, int(state.current_player), int(remaining_moves))


@dataclass
class _DPResult:
    cw: int
    cd: int
    cl: int
    pw: float
    pd: float
    pl: float
    minimax: int


class _ExactFromStartDP:
    def __init__(
        self,
        *,
        env: "eval_run.game.AgingTTTEnv",
        agent: "eval_run.AgentPolicy",
        agent_player: int,
        policy_mode: str,
        tag: str,
        time_limit_sec: Optional[float],
    ) -> None:
        self.env = env
        self.agent = agent
        self.agent_player = int(agent_player)
        self.policy_mode = str(policy_mode).strip().lower()
        self.tag = str(tag)
        self.time_limit_sec = float(time_limit_sec) if time_limit_sec is not None else None

        self.start_t = time.time()
        self._last_progress_t = self.start_t
        self._progress_interval_sec = 5.0
        self.memo: Dict[Tuple[bytes, int, int], _DPResult] = {}
        self.memo_hits = 0
        self.max_depth = 0

    def _check_time(self) -> None:
        now = time.time()
        if (now - self._last_progress_t) >= float(self._progress_interval_sec):
            _log(
                f"{self.tag}: progress visited={len(self.memo)} hits={int(self.memo_hits)} "
                f"max_depth={int(self.max_depth)} elapsed={_fmt_s(now - self.start_t)}"
            )
            self._last_progress_t = now

        if self.time_limit_sec is not None and (now - self.start_t) > float(self.time_limit_sec):
            raise _TimeLimitExceeded(f"time_limit_sec exceeded ({self.time_limit_sec}s)")

    def eval(self, state: "eval_run.game.EnvState") -> _DPResult:
        self._check_time()
        self.max_depth = max(self.max_depth, int(state.step_count))

        remaining_moves = int(self.env.max_steps) - int(state.step_count)
        key = _canonical_key(state, int(remaining_moves))
        cached = self.memo.get(key)
        if cached is not None:
            self.memo_hits += 1
            return cached

        # Terminal check (defensive). Normally DP only recurses on non-terminal states.
        if self.env.check_win(state.owner, 1):
            v = _agent_outcome_value(1, self.agent_player)
            cw, cd, cl = _agent_outcome_counts(1, self.agent_player)
            out = _DPResult(cw=cw, cd=cd, cl=cl, pw=float(cw), pd=float(cd), pl=float(cl), minimax=int(v))
            self.memo[key] = out
            return out
        if self.env.check_win(state.owner, -1):
            v = _agent_outcome_value(-1, self.agent_player)
            cw, cd, cl = _agent_outcome_counts(-1, self.agent_player)
            out = _DPResult(cw=cw, cd=cd, cl=cl, pw=float(cw), pd=float(cd), pl=float(cl), minimax=int(v))
            self.memo[key] = out
            return out
        if int(remaining_moves) <= 0 or int(state.step_count) >= int(self.env.max_steps):
            out = _DPResult(cw=0, cd=1, cl=0, pw=0.0, pd=1.0, pl=0.0, minimax=0)
            self.memo[key] = out
            return out

        legal = _legal_moves(state)
        if not legal:
            out = _DPResult(cw=0, cd=1, cl=0, pw=0.0, pd=1.0, pl=0.0, minimax=0)
            self.memo[key] = out
            return out

        if int(state.current_player) == int(self.agent_player):
            a = _deterministic_agent_action(self.agent, state, legal, policy_mode=str(self.policy_mode))
            next_state, done, winner = eval_run._fast_step_state(self.env, state, int(a))
            self.max_depth = max(self.max_depth, int(next_state.step_count))
            if done:
                v = _agent_outcome_value(int(winner), self.agent_player)
                cw, cd, cl = _agent_outcome_counts(int(winner), self.agent_player)
                out = _DPResult(cw=cw, cd=cd, cl=cl, pw=float(cw), pd=float(cd), pl=float(cl), minimax=int(v))
                self.memo[key] = out
                return out
            out = self.eval(next_state)
            self.memo[key] = out
            return out

        # Opponent turn: branch all legal actions.
        cw_sum = cd_sum = cl_sum = 0
        pw_sum = pd_sum = pl_sum = 0.0
        minimax = 2

        inv_k = 1.0 / float(len(legal))
        for a in legal:
            next_state, done, winner = eval_run._fast_step_state(self.env, state, int(a))
            self.max_depth = max(self.max_depth, int(next_state.step_count))
            if done:
                cw, cd, cl = _agent_outcome_counts(int(winner), self.agent_player)
                v = _agent_outcome_value(int(winner), self.agent_player)
                child = _DPResult(cw=cw, cd=cd, cl=cl, pw=float(cw), pd=float(cd), pl=float(cl), minimax=int(v))
            else:
                child = self.eval(next_state)

            cw_sum += int(child.cw)
            cd_sum += int(child.cd)
            cl_sum += int(child.cl)

            pw_sum += float(child.pw)
            pd_sum += float(child.pd)
            pl_sum += float(child.pl)

            minimax = int(min(minimax, int(child.minimax)))

        out = _DPResult(
            cw=int(cw_sum),
            cd=int(cd_sum),
            cl=int(cl_sum),
            pw=float(pw_sum) * inv_k,
            pd=float(pd_sum) * inv_k,
            pl=float(pl_sum) * inv_k,
            minimax=int(minimax),
        )
        self.memo[key] = out
        return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Exact from-start search-space eval for a deterministic agent (Aging TTT). "
            "Agent moves are deterministic; opponent branches all legal moves."
        ),
        epilog=(
            "Examples:\n"
            "  py -m eval.tools.exact_from_start_eval --ckpt_dir checkpoints/RUN --ckpt latest --agent all --policy logits\n"
            "  py -m eval.tools.exact_from_start_eval --ckpt_dir checkpoints/RUN --ckpt all --agent 0 --policy greedy\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--ckpt_dir", type=str, required=True, help="Checkpoint directory (or a .pt file).")
    ap.add_argument("--ckpt", type=str, default="latest", help="latest | all | FILE (default: latest)")
    ap.add_argument("--agent", type=str, default="all", help="all | NAME | INDEX")
    ap.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    ap.add_argument("--policy", type=str, default="logits", choices=["logits", "greedy"])
    ap.add_argument("--seed", type=int, default=0, help="Seed for determinism.")
    ap.add_argument("--out_dir", type=str, default="", help="Output directory (default: ./eval_out_exact/<ckpt_name>/)")
    ap.add_argument(
        "--max_steps_override",
        type=int,
        default=None,
        help="UNSUPPORTED: passing this will exit (kept only to avoid desyncing agent env/encoding).",
    )
    ap.add_argument("--time_limit_sec", type=int, default=None, help="Optional safety time limit for a single eval run.")
    return ap.parse_args(list(argv) if argv is not None else None)


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "ckpt_name",
        "agent_id",
        "agent_player",
        "policy_mode",
        "counting_W",
        "counting_D",
        "counting_L",
        "counting_total",
        "counting_win_frac",
        "counting_loss_frac",
        "counting_draw_frac",
        "random_pW",
        "random_pD",
        "random_pL",
        "minimax_value",
        "visited_states_count",
        "memo_hits_count",
        "max_depth",
        "runtime_sec",
        "status",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _fmt_float(x: Any, digits: int = 4) -> str:
    try:
        v = float(x)
    except Exception:
        return "?"
    if v != v:
        return "nan"
    return f"{v:.{int(digits)}f}"


def _summarize_rows(rows: Sequence[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for r in rows:
        status = str(r.get("status", "ok"))
        role = "X" if int(r.get("agent_player", 0)) == 1 else "O"
        agent_id = str(r.get("agent_id", ""))
        pol = str(r.get("policy_mode", ""))
        visited = r.get("visited_states_count", "")
        runtime = r.get("runtime_sec", 0.0)
        mini = r.get("minimax_value", "")

        if status != "ok":
            err = str(r.get("error", "") or "")
            lines.append(f"- {agent_id} {role} {pol}: status={status} visited={visited} t={_fmt_s(float(runtime))} {err}")
            continue

        cw = r.get("counting_W", 0)
        cd = r.get("counting_D", 0)
        cl = r.get("counting_L", 0)
        total = r.get("counting_total", 0)

        lines.append(
            f"- {agent_id} {role} {pol}: "
            f"count W/D/L={cw}/{cd}/{cl} total={total} "
            f"win={_fmt_float(r.get('counting_win_frac'))} draw={_fmt_float(r.get('counting_draw_frac'))} loss={_fmt_float(r.get('counting_loss_frac'))} | "
            f"rand pW={_fmt_float(r.get('random_pW'))} pD={_fmt_float(r.get('random_pD'))} pL={_fmt_float(r.get('random_pL'))} | "
            f"minimax={mini} visited={visited} t={_fmt_s(float(runtime))}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    if args.max_steps_override is not None:
        raise SystemExit(
            "max_steps_override is not supported for exact eval; it would desync agent env/encoding."
        )

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_files = eval_run.select_checkpoints(ckpt_dir, str(args.ckpt))
    multi_ckpt = len(ckpt_files) > 1

    device = eval_run._select_device(str(args.device))
    policy_arg = str(args.policy).strip().lower()
    if policy_arg == "greedy":
        policy_arg = "logits"
    policy_modes = [policy_arg or "logits"]

    for ckpt_path in ckpt_files:
        ckpt_name = str(ckpt_path.name)
        timestamp = _utc_timestamp()

        if str(args.out_dir).strip():
            base_out = Path(str(args.out_dir))
            out_dir = (base_out / ckpt_path.stem) if multi_ckpt else base_out
        else:
            out_dir = Path("eval_out_exact") / ckpt_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        # Load checkpoint metadata for env asserts.
        ckpt_cpu = eval_run._load_checkpoint(ckpt_path, device=torch.device("cpu"))
        training_cfg = (ckpt_cpu.get("training_cfg") or {}) if isinstance(ckpt_cpu.get("training_cfg"), dict) else {}
        env_cfg = (training_cfg.get("env") or {}) if isinstance(training_cfg.get("env"), dict) else {}
        max_age_cfg = int(env_cfg.get("max_age", 3))
        max_steps_cfg = int(env_cfg.get("max_steps", 50))
        if max_age_cfg != 3 or max_steps_cfg != 50:
            raise SystemExit(
                f"Unsupported env config in checkpoint (expected max_age=3,max_steps=50; got max_age={max_age_cfg}, max_steps={max_steps_cfg})"
            )

        env = eval_run.game.AgingTTTEnv(
            max_age=int(max_age_cfg),
            max_steps=int(max_steps_cfg),
            step_penalty=float(env_cfg.get("step_penalty", -0.005)),
            shaping_gamma=0.99,
            shaping_scale=float(env_cfg.get("shaping_scale", 0.15)),
            shaping_clip=float(env_cfg.get("shaping_clip", 0.20)),
        )

        agents_all = eval_run.list_agents(ckpt_path)
        agents_sel = _select_agents(agents_all, str(args.agent))

        all_rows: List[Dict[str, Any]] = []
        report: Dict[str, Any] = {
            "status": "running",
            "timestamp": timestamp,
            "ckpt_dir": str(ckpt_dir),
            "ckpt_file": str(ckpt_path),
            "ckpt_name": ckpt_name,
            "agent_selector": str(args.agent),
            "policy": str(args.policy),
            "policy_modes": list(policy_modes),
            "seed": int(args.seed),
            "device": str(device),
            "max_age": int(env.max_age),
            "max_steps": int(env.max_steps),
            "max_steps_override": None,
            "time_limit_sec": int(args.time_limit_sec) if args.time_limit_sec is not None else None,
            "results": [],
        }

        _log(f"Start ckpt={ckpt_name} agents={len(agents_sel)}/{len(agents_all)} policies={policy_modes} out_dir={out_dir}")
        if args.time_limit_sec is not None:
            _log(f"time_limit_sec={int(args.time_limit_sec)} (per role/policy run)")
        _log(f"env max_age={int(env.max_age)} max_steps={int(env.max_steps)} seed={int(args.seed)} device={device}")

        for ref in agents_sel:
            _log(f"Loading agent={ref.agent_id!r} (index={ref.agent_index}) device={device} ...")
            agent = eval_run.load_agent(ref, device=device)

            for policy_mode in policy_modes:
                for agent_player in (1, -1):
                    eval_run._set_seed(int(args.seed))
                    start_state = eval_run.game.EnvState(
                        owner=np.zeros((3, 3), dtype=np.int8),
                        age=np.zeros((3, 3), dtype=np.int8),
                        current_player=1,
                        step_count=0,
                    )

                    role = "X" if int(agent_player) == 1 else "O"
                    tag = f"{ref.agent_id}/{role}/{policy_mode}"
                    _log(f"{tag}: start")

                    dp = _ExactFromStartDP(
                        env=env,
                        agent=agent,
                        agent_player=int(agent_player),
                        policy_mode=str(policy_mode),
                        tag=str(tag),
                        time_limit_sec=float(args.time_limit_sec) if args.time_limit_sec is not None else None,
                    )
                    started = time.time()

                    status = "ok"
                    err: Optional[str] = None
                    try:
                        res = dp.eval(start_state)
                    except _TimeLimitExceeded as exc:
                        status = "time_limit"
                        err = str(exc)
                        res = None

                    runtime_s = float(time.time() - started)
                    visited = int(len(dp.memo))

                    if res is None:
                        row = {
                            "ckpt_name": ckpt_name,
                            "agent_id": ref.agent_id,
                            "agent_player": int(agent_player),
                            "policy_mode": str(policy_mode),
                            "counting_W": "",
                            "counting_D": "",
                            "counting_L": "",
                            "counting_total": "",
                            "counting_win_frac": float("nan"),
                            "counting_loss_frac": float("nan"),
                            "counting_draw_frac": float("nan"),
                            "random_pW": float("nan"),
                            "random_pD": float("nan"),
                            "random_pL": float("nan"),
                            "minimax_value": "",
                            "visited_states_count": visited,
                            "memo_hits_count": int(dp.memo_hits),
                            "max_depth": int(dp.max_depth),
                            "runtime_sec": runtime_s,
                            "status": status,
                            "error": err,
                        }
                    else:
                        cw, cd, cl = int(res.cw), int(res.cd), int(res.cl)
                        total = int(cw + cd + cl)
                        win_frac = float(cw) / float(total) if total > 0 else float("nan")
                        draw_frac = float(cd) / float(total) if total > 0 else float("nan")
                        loss_frac = float(cl) / float(total) if total > 0 else float("nan")

                        row = {
                            "ckpt_name": ckpt_name,
                            "agent_id": ref.agent_id,
                            "agent_player": int(agent_player),
                            "policy_mode": str(policy_mode),
                            "counting_W": cw,
                            "counting_D": cd,
                            "counting_L": cl,
                            "counting_total": total,
                            "counting_win_frac": win_frac,
                            "counting_loss_frac": loss_frac,
                            "counting_draw_frac": draw_frac,
                            "random_pW": float(res.pw),
                            "random_pD": float(res.pd),
                            "random_pL": float(res.pl),
                            "minimax_value": int(res.minimax),
                            "visited_states_count": visited,
                            "memo_hits_count": int(dp.memo_hits),
                            "max_depth": int(dp.max_depth),
                            "runtime_sec": runtime_s,
                            "status": status,
                            "error": err,
                        }

                    all_rows.append(row)
                    report["results"].append(row)

                    _log(
                        f"{tag}: done status={status} visited={visited} hits={int(dp.memo_hits)} "
                        f"max_depth={int(dp.max_depth)} runtime={_fmt_s(runtime_s)}"
                    )

        report["status"] = "ok"
        report["finished_at"] = _utc_timestamp()

        csv_path = out_dir / "exact_from_start.csv"
        json_path = out_dir / "exact_from_start.json"
        stats_path = out_dir / "stats.txt"

        _write_csv(csv_path, all_rows)
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # Optional human-readable stats.
        lines = [
            f"timestamp={timestamp}",
            f"ckpt_name={ckpt_name}",
            f"agents={len(agents_sel)}",
            f"policy_modes={policy_modes}",
            f"max_age={int(env.max_age)}",
            f"max_steps={int(env.max_steps)}",
            f"seed={int(args.seed)}",
            "",
        ]
        for r in all_rows:
            role = "X" if int(r["agent_player"]) == 1 else "O"
            lines.append(
                f"{r['agent_id']} role={role} policy={r['policy_mode']} status={r.get('status')} "
                f"visited={r.get('visited_states_count')} hits={r.get('memo_hits_count')} "
                f"depth={r.get('max_depth')} runtime={float(r.get('runtime_sec') or 0.0):.2f}s"
            )
        stats_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        _log("Results:")
        print(_summarize_rows(all_rows))
        _log(f"Wrote {csv_path}")
        _log(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
