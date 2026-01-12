from __future__ import annotations

import argparse
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from az import az_league, game, models


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fast_step_state(env: "game.AgingTTTEnv", state: "game.EnvState", action: int) -> tuple["game.EnvState", bool, int]:
    """
    Fast, reward-free transition matching az/game.py rules:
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


def _load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location=device)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Checkpoint {path} did not load to a dict (got {type(ckpt)}).")
    return ckpt


def detect_algo_from_ckpt(ckpt_path: Path) -> str:
    ckpt = _load_checkpoint(Path(ckpt_path), device=torch.device("cpu"))
    training_cfg = ckpt.get("training_cfg") or {}
    if isinstance(training_cfg, dict):
        if isinstance(training_cfg.get("ppo"), dict):
            return "ppo"
        if isinstance(training_cfg.get("az"), dict):
            return "az"
    return "unknown"


def supported_policy_modes(ckpt_path: Path) -> List[str]:
    algo = detect_algo_from_ckpt(Path(ckpt_path))
    if algo == "az":
        return ["logits", "mcts"]
    if algo == "ppo":
        return ["logits", "greedy"]
    return ["logits"]


def _fresh_env_like(env: Any) -> Any:
    env_cls = env.__class__
    return env_cls(
        max_age=int(getattr(env, "max_age", 3)),
        max_steps=int(getattr(env, "max_steps", 50)),
        step_penalty=float(getattr(env, "step_penalty", -0.01)),
        shaping_gamma=float(getattr(env, "shaping_gamma", 0.99)),
        shaping_scale=float(getattr(env, "shaping_scale", 0.2)),
        shaping_clip=float(getattr(env, "shaping_clip", 0.2)),
    )


def _parse_ckpt_step_or_epoch(name: str) -> int | None:
    m = re.search(r"(?:^|[^a-zA-Z0-9])(epoch|step)[^0-9]*(\d+)", str(name))
    if not m:
        return None
    return int(m.group(2))


def _find_checkpoint_files(ckpt_dir: Path) -> List[Path]:
    ckpt_dir = Path(ckpt_dir)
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

    out: List[AgentRef] = []
    for idx in range(len(agent_state_dicts)):
        name = f"agent_{idx}"
        if idx < len(specs) and isinstance(specs[idx], dict):
            spec_name = specs[idx].get("name")
            if isinstance(spec_name, str) and spec_name.strip():
                name = spec_name.strip()
        out.append(AgentRef(ckpt_path=ckpt_path, agent_index=idx, agent_name=name))
    return out


def load_agent(agent_ref: AgentRef, device: torch.device):
    algo = detect_algo_from_ckpt(Path(agent_ref.ckpt_path))
    if algo == "az":
        from eval import run_az as _backend
    elif algo == "ppo":
        from eval import run_ppo as _backend
    else:
        from eval import run_az as _backend
    return _backend.load_agent(agent_ref, device=device)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Unified entrypoint for eval backends (AZ/PPO).")
    ap.add_argument("--algo", type=str, default="auto", choices=["auto", "az", "ppo"])
    args, rest = ap.parse_known_args(argv)

    algo = str(args.algo).strip().lower()
    if algo == "az":
        from eval import run_az as backend

        backend.main(rest)
        return
    if algo == "ppo":
        from eval import run_ppo as backend

        backend.main(rest)
        return

    ckpt_path: Path | None = None
    if "--ckpt_paths" in rest:
        i = rest.index("--ckpt_paths")
        if i + 1 < len(rest):
            parts = [p.strip() for p in str(rest[i + 1]).split(",") if p.strip()]
            if parts:
                ckpt_path = Path(parts[0])
    if ckpt_path is None and "--ckpt_dir" in rest:
        i = rest.index("--ckpt_dir")
        if i + 1 < len(rest):
            ckpt_dir = Path(str(rest[i + 1]))
            ckpt = "latest"
            if "--ckpt" in rest:
                j = rest.index("--ckpt")
                if j + 1 < len(rest):
                    ckpt = str(rest[j + 1])
            try:
                ckpt_path = select_checkpoints(ckpt_dir, ckpt)[0]
            except Exception:
                ckpt_path = None

    if ckpt_path is not None and ckpt_path.is_file():
        detected = detect_algo_from_ckpt(ckpt_path)
        if detected == "ppo":
            from eval import run_ppo as backend
        else:
            from eval import run_az as backend
        backend.main(rest)
        return

    raise SystemExit("Could not auto-detect --algo. Provide --algo az|ppo (or a readable checkpoint path).")


if __name__ == "__main__":  # pragma: no cover
    main()
