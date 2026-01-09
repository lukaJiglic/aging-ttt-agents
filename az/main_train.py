from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from az.az_league import AZAgent, AZConfig, AZLeagueTrainer, LeagueConfig, probe_optimal_moves, run_tournament_mcts
from az.game import AgingTTTEnv
from az.models import LineAttentionNet, TinyResNet
from az.utils import (
    CSVLogger,
    get_rng_state,
    load_checkpoint,
    load_yaml,
    make_run_dir,
    save_checkpoint,
    set_rng_state,
    set_seed,
)


def build_model(spec: Dict) -> torch.nn.Module:
    arch = spec.get("arch")
    if arch == "line_attention":
        return LineAttentionNet(
            in_ch=10,
            d_model=int(spec.get("d_model", 64)),
            heads=int(spec.get("heads", 4)),
        )
    if arch == "tiny_resnet":
        return TinyResNet(
            in_ch=10,
            width=int(spec.get("width", 32)),
            blocks=int(spec.get("blocks", 3)),
        )
    raise ValueError(f"Unknown arch: {arch}")


def build_agents(agents_cfg: Dict, device: torch.device, az_cfg: AZConfig) -> List[AZAgent]:
    agents: List[AZAgent] = []
    for spec in agents_cfg.get("agents", []):
        model = build_model(spec)
        agents.append(AZAgent(spec["name"], model, device, az_cfg))
    if len(agents) < 2:
        raise ValueError("Need at least 2 agents for league training.")
    return agents


def _parse_epoch_from_name(name: str) -> int:
    m = re.search(r"epoch_(\d+)\.pt$", name)
    return int(m.group(1)) if m else -1


def find_latest_checkpoint(base_dir: str, run_name: str) -> str:
    root = Path(base_dir)
    if not root.exists():
        return ""
    candidates: List[Path] = []
    patterns = [f"{run_name}_*", f"{run_name}_pruned_*"]
    seen = set()
    for pat in patterns:
        for d in root.glob(pat):
            if str(d) in seen:
                continue
            seen.add(str(d))
            ckdir = d / "checkpoints"
            if ckdir.exists():
                candidates += list(ckdir.glob("ckpt_*_epoch_*.pt"))
    if not candidates:
        return ""
    candidates.sort(key=lambda p: (_parse_epoch_from_name(p.name), p.stat().st_mtime), reverse=True)
    return str(candidates[0])


def main():
    ap = argparse.ArgumentParser()
    cfg_dir = Path(__file__).resolve().parent / "config"
    ap.add_argument("--agents", type=str, default=str(cfg_dir / "agents.yaml"))
    ap.add_argument("--training", type=str, default=str(cfg_dir / "training.yaml"))
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--fresh", action="store_true", help="Start a new run (ignore auto-resume).")
    args = ap.parse_args()

    agents_cfg = load_yaml(args.agents)
    cfg = load_yaml(args.training)

    seed = int(cfg.get("seed", 1))
    set_seed(seed)

    device_str = str(cfg.get("device", "auto"))
    if device_str == "cuda":
        device = torch.device("cuda")
    elif device_str == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    az_raw = cfg.get("az", {}) or {}
    az_cfg = AZConfig(
        c_puct=float(az_raw.get("c_puct", 1.75)),
        train_sims=int(az_raw.get("train_sims", 96)),
        eval_sims=int(az_raw.get("eval_sims", 256)),
        dirichlet_alpha=float(az_raw.get("dirichlet_alpha", 0.60)),
        dirichlet_eps=float(az_raw.get("dirichlet_eps", 0.25)),
        dirichlet_moves=int(az_raw.get("dirichlet_moves", 8)),
        temp_moves=int(az_raw.get("temp_moves", 8)),
        temp_init=float(az_raw.get("temp_init", 1.25)),
        temp_final=float(az_raw.get("temp_final", 0.20)),
        buffer_size=int(az_raw.get("buffer_size", 200_000)),
        min_buffer_before_train=int(az_raw.get("min_buffer_before_train", 5_000)),
        batch_size=int(az_raw.get("batch_size", 2048)),
        train_steps_per_epoch_per_agent=int(az_raw.get("train_steps_per_epoch_per_agent", 40)),
        lr=float(az_raw.get("lr", 1.0e-3)),
        weight_decay=float(az_raw.get("weight_decay", 1.0e-4)),
        max_grad_norm=float(az_raw.get("max_grad_norm", 1.0)),
        symmetry_ensemble_k=int(az_raw.get("symmetry_ensemble_k", 8)),
        symmetry_aug_p=float(az_raw.get("symmetry_aug_p", 1.0)),
    )

    env_cfg = cfg.get("env", {}) or {}
    env = AgingTTTEnv(
        max_age=int(env_cfg.get("max_age", 3)),
        max_steps=int(env_cfg.get("max_steps", 50)),
        step_penalty=float(env_cfg.get("step_penalty", -0.005)),
        shaping_gamma=0.99,
        shaping_scale=float(env_cfg.get("shaping_scale", 0.15)),
        shaping_clip=float(env_cfg.get("shaping_clip", 0.20)),
    )

    league_raw = cfg.get("league", {}) or {}
    intervals = cfg.get("intervals", {}) or {}

    league_cfg = LeagueConfig(
        total_epochs=int(league_raw.get("total_epochs", 600)),
        games_per_epoch_per_agent=int(league_raw.get("games_per_epoch_per_agent", 25)),
        snapshot_interval=int(league_raw.get("snapshot_interval", 25)),
        snapshot_max_per_agent=int(league_raw.get("snapshot_max_per_agent", 6)),
        pfsp_alpha=float(league_raw.get("pfsp_alpha", 2.0)),
        pfsp_mix_p=float(league_raw.get("pfsp_mix_p", 0.80)),
        p_snapshot_opponent=float(league_raw.get("p_snapshot_opponent", 0.20)),
        random_start_ply=int(league_raw.get("random_start_ply", 6)),
        start_from_pool_p=float(league_raw.get("start_from_pool_p", 0.70)),
        state_pool_size=int(league_raw.get("state_pool_size", 10_000)),
        state_pool_min_step=int(league_raw.get("state_pool_min_step", 6)),
        state_pool_store_p=float(league_raw.get("state_pool_store_p", 0.20)),
        video_interval=int(intervals.get("video_interval", league_raw.get("video_interval", 25))),
        video_episodes=int(intervals.get("video_episodes", league_raw.get("video_episodes", 5))),
        winrate_pool_interval=int(intervals.get("winrate_pool_interval", league_raw.get("winrate_pool_interval", 25))),
    )

    logging_cfg = cfg.get("logging", {}) or {}
    base_dir = str(logging_cfg.get("base_dir", "experiments"))
    run_name = str(logging_cfg.get("run_name", "aging_ttt_az"))

    resume_path = args.resume
    if not resume_path and not args.fresh:
        resume_path = find_latest_checkpoint(base_dir, run_name) or ""
        if resume_path:
            print(f"[auto-resume] {resume_path}")

    ckpt = None
    if resume_path:
        ckpt = load_checkpoint(resume_path, device=device)
        run_dir = ckpt["run_dir"]
        start_epoch = int(ckpt["epoch"]) + 1
    else:
        run_dir = make_run_dir(base_dir, run_name)
        start_epoch = 1

    if ckpt is not None and isinstance(ckpt.get("agents_cfg"), dict):
        ckpt_agents_cfg = ckpt["agents_cfg"]

        def _agent_names(d: Dict) -> List[str]:
            return [str(a.get("name", "")) for a in (d.get("agents", []) or [])]

        file_names = _agent_names(agents_cfg)
        ckpt_names = _agent_names(ckpt_agents_cfg)
        if file_names != ckpt_names:
            print(f"[resume] overriding --agents config (file={file_names}) with checkpoint agents (ckpt={ckpt_names})")
            agents_cfg = ckpt_agents_cfg

    agents = build_agents(agents_cfg, device, az_cfg)
    trainer = AZLeagueTrainer(env, agents, az_cfg, league_cfg, run_dir)

    run_path = Path(run_dir)

    if ckpt is not None:
        for agent, sd, od, snaps in zip(
            trainer.agents,
            ckpt["agent_state_dicts"],
            ckpt["optim_state_dicts"],
            ckpt["snapshots"],
        ):
            agent.model.load_state_dict(sd)
            agent.opt.load_state_dict(od)
            for pg in agent.opt.param_groups:
                pg["lr"] = float(az_cfg.lr)
                pg["weight_decay"] = float(az_cfg.weight_decay)
            agent.snapshots = snaps

        trainer.games = ckpt["league_games"]
        trainer.wins = ckpt["league_wins"]
        trainer.draws = ckpt["league_draws"]
        trainer.ratings = ckpt["ratings"]
        trainer.state_pool = ckpt["state_pool"]
        trainer.benchmark_pool = ckpt["benchmark_pool"]
        trainer.replay.load_npz(ckpt["replay_npz"])
        set_rng_state(ckpt["rng_state"])

    append_logs = ckpt is not None

    train_fields = ["epoch"]
    for idx, _ in enumerate(trainer.agents):
        train_fields += [
            f"a{idx}_policy_loss",
            f"a{idx}_value_loss",
            f"a{idx}_total_loss",
            f"a{idx}_avg_len",
            f"a{idx}_winrate_pool",
            f"a{idx}_buffer",
            f"a{idx}_snapshots",
            f"a{idx}_elo",
        ]
    train_log = CSVLogger(run_path / "logs" / "train_log.csv", train_fields, append=append_logs)

    eval_log = CSVLogger(
        run_path / "logs" / "eval_log.csv",
        ["epoch", "kind", "i", "j", "wins_i", "wins_j", "draws", "agent", "optimal_frac"],
        append=append_logs,
    )

    ckpt_interval = int(intervals.get("checkpoint_interval", 25))
    eval_interval = int(intervals.get("eval_interval", 50))
    eval_games = int(intervals.get("eval_games_per_pair", 200))
    probe_states = int(intervals.get("probe_states", 300))

    def dump_ckpt(epoch: int, tag: str):
        replay_path = run_path / "replay" / "replay_latest.npz"
        replay_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.replay.save_npz(replay_path)

        ckpt_path = run_path / "checkpoints" / f"ckpt_{tag}_epoch_{epoch:04d}.pt"
        save_checkpoint(
            ckpt_path,
            {
                "run_dir": run_dir,
                "epoch": epoch,
                "agent_state_dicts": [a.model.state_dict() for a in trainer.agents],
                "optim_state_dicts": [a.opt.state_dict() for a in trainer.agents],
                "snapshots": [a.snapshots for a in trainer.agents],
                "league_games": trainer.games,
                "league_wins": trainer.wins,
                "league_draws": trainer.draws,
                "ratings": trainer.ratings,
                "state_pool": trainer.state_pool,
                "benchmark_pool": trainer.benchmark_pool,
                "replay_npz": str(replay_path),
                "rng_state": get_rng_state(),
                "agents_cfg": agents_cfg,
                "training_cfg": cfg,
            },
        )
        print(f"[ckpt] {ckpt_path}")

    last_completed_epoch = start_epoch - 1

    try:
        for epoch in range(start_epoch, league_cfg.total_epochs + 1):
            metrics = trainer.run_epoch(epoch)

            row = {"epoch": epoch}
            for idx, agent in enumerate(trainer.agents):
                m = metrics[agent.name]
                row[f"a{idx}_policy_loss"] = m["policy_loss"]
                row[f"a{idx}_value_loss"] = m["value_loss"]
                row[f"a{idx}_total_loss"] = m["total_loss"]
                row[f"a{idx}_avg_len"] = m["avg_game_len"]
                row[f"a{idx}_winrate_pool"] = m["winrate_vs_pool"]
                row[f"a{idx}_buffer"] = m["buffer_size"]
                row[f"a{idx}_snapshots"] = len(agent.snapshots)
                row[f"a{idx}_elo"] = float(trainer.ratings[idx])
            train_log.log(row)

            if epoch % ckpt_interval == 0:
                dump_ckpt(epoch, "regular")

            if epoch % eval_interval == 0:
                results = run_tournament_mcts(
                    env=env,
                    agents=trainer.agents,
                    games_per_pair=eval_games,
                    sims=int(az_cfg.eval_sims),
                    c_puct=float(az_cfg.c_puct),
                    temperature=0.0,
                    ensemble_k=int(az_cfg.symmetry_ensemble_k),
                )
                for (i, j), (wi, wj, d) in results.items():
                    eval_log.log(
                        {
                            "epoch": epoch,
                            "kind": "tournament",
                            "i": i,
                            "j": j,
                            "wins_i": wi,
                            "wins_j": wj,
                            "draws": d,
                        }
                    )

                if probe_states > 0:
                    probe = probe_optimal_moves(env, trainer.agents, num_states=probe_states)
                    for name, frac in probe.items():
                        eval_log.log(
                            {
                                "epoch": epoch,
                                "kind": "probe",
                                "agent": name,
                                "optimal_frac": frac,
                            }
                        )

                wrs = []
                for i in range(len(trainer.agents)):
                    for j in range(i + 1, len(trainer.agents)):
                        g = int(trainer.games[i, j] + trainer.games[j, i])
                        if g > 0:
                            wi = int(trainer.wins[i, j] + trainer.wins[j, i])
                            wrs.append(f"{i}-{j}:{wi/g:.2f}")
                print(f"[epoch {epoch}] winrates {' '.join(wrs)}")

            last_completed_epoch = epoch
    except KeyboardInterrupt:
        print("\n[interrupt] Ctrl+C detected, saving checkpoint...")
        dump_ckpt(last_completed_epoch, "interrupt")
        print("[interrupt] checkpoint saved. You can resume from it.")

    print("Done. Run dir:", run_dir)


if __name__ == "__main__":
    main()
