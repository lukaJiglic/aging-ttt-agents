from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch

from az import game, models


def _load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location=device)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Checkpoint {path} did not load to a dict (got {type(ckpt)}).")
    return ckpt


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


def parse_ckpt_paths(*, ckpt_paths: str | None, ckpt_dir: str | None, ckpt: str) -> List[Path]:
    if ckpt_paths:
        parts = [p.strip() for p in str(ckpt_paths).split(",") if p.strip()]
        if not parts:
            raise SystemExit("--ckpt_paths was provided but empty.")
        out = [Path(p) for p in parts]
        missing = [str(p) for p in out if not p.is_file()]
        if missing:
            raise SystemExit(f"--ckpt_paths contains non-existent files: {missing}")
        return out

    if ckpt_dir:
        return select_checkpoints(Path(ckpt_dir), str(ckpt))

    raise SystemExit("Must provide either --ckpt_paths path1.pt,path2.pt,... or --ckpt_dir DIR --ckpt latest|all|FILE.")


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
        *,
        agent_id: str,
        model: torch.nn.Module,
        device: torch.device,
        env_cfg: Dict[str, Any],
        az_cfg: Dict[str, Any],
    ):
        self.agent_id = str(agent_id)
        self.model = model.to(device)
        self.model.eval()
        self.device = device

        self.max_age = int(env_cfg.get("max_age", 3))
        self.max_steps = int(env_cfg.get("max_steps", 50))
        if self.max_age != 3:
            raise SystemExit(f"Checkpoint env.max_age must be 3 (got {self.max_age}) for agent {self.agent_id}")
        if self.max_steps != 50:
            raise SystemExit(f"Checkpoint env.max_steps must be 50 (got {self.max_steps}) for agent {self.agent_id}")

        self.symmetry_ensemble_k = int(az_cfg.get("symmetry_ensemble_k", 8))

    def _encode_obs(self, state: "game.EnvState") -> torch.Tensor:
        return game.AgingTTTEnv.encode(
            state.owner,
            state.age,
            int(state.current_player),
            int(state.step_count),
            int(self.max_steps),
            int(self.max_age),
        )

    @torch.inference_mode()
    def act(self, state: "game.EnvState") -> int:
        obs = self._encode_obs(state).unsqueeze(0).to(self.device)
        legal_mask = (state.owner.reshape(-1) == 0).astype("float32")
        mask_t = torch.from_numpy(legal_mask).unsqueeze(0).to(self.device)
        logits, _ = game.ensemble_forward(self.model, obs, k=int(self.symmetry_ensemble_k))
        logits = logits.masked_fill(mask_t <= 0.5, -1e9)
        return int(torch.argmax(logits, dim=-1).item())


@dataclass(frozen=True)
class LoadedAgent:
    agent_id: str
    ckpt_path: Path
    agent_index: int
    agent_name: str
    policy: AgentPolicy


def load_agents_from_checkpoints(ckpt_paths: Sequence[Path], device: torch.device) -> List[LoadedAgent]:
    out: List[LoadedAgent] = []
    for ckpt_path in ckpt_paths:
        ckpt_path = Path(ckpt_path)
        ckpt = _load_checkpoint(ckpt_path, device=torch.device("cpu"))

        agents_cfg = ckpt.get("agents_cfg") or {}
        if not isinstance(agents_cfg, dict):
            agents_cfg = {}
        training_cfg = ckpt.get("training_cfg") or {}
        if not isinstance(training_cfg, dict):
            training_cfg = {}

        specs = list((agents_cfg.get("agents") or []) if isinstance(agents_cfg.get("agents"), list) else [])

        state_dicts = ckpt.get("agent_state_dicts") or []
        if not isinstance(state_dicts, list) or not state_dicts:
            raise KeyError(f"Checkpoint missing key 'agent_state_dicts' (or empty): {ckpt_path}")

        env_cfg = (training_cfg.get("env") or {}) if isinstance(training_cfg.get("env"), dict) else {}
        az_cfg = (training_cfg.get("az") or {}) if isinstance(training_cfg.get("az"), dict) else {}

        ckpt_stem = ckpt_path.stem
        for idx, sd in enumerate(state_dicts):
            name = str(idx)
            if idx < len(specs) and isinstance(specs[idx], dict):
                spec_name = specs[idx].get("name")
                if isinstance(spec_name, str) and spec_name.strip():
                    name = spec_name.strip()

            agent_id = f"{ckpt_stem}::{name}"

            if idx < len(specs) and isinstance(specs[idx], dict):
                spec = dict(specs[idx])
            else:
                spec = {"arch": "tiny_resnet", "width": 32, "blocks": 3}

            model = _build_model(spec)
            model.load_state_dict(sd)
            policy = AgentPolicy(agent_id=agent_id, model=model, device=device, env_cfg=dict(env_cfg), az_cfg=dict(az_cfg))

            out.append(
                LoadedAgent(
                    agent_id=agent_id,
                    ckpt_path=ckpt_path,
                    agent_index=int(idx),
                    agent_name=name,
                    policy=policy,
                )
            )

    return out
