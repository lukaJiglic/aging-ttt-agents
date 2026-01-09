from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from ppo.game import AgingTTTEnv
from ppo.models import LineAttentionNet, TinyResNet
from ppo.ppo_league import (
    AgingSolver,
    LeagueConfig,
    LeagueTrainer,
    PPOAgent,
    PPOConfig,
    build_fixed_probe,
    eval_vs_agent,
    eval_vs_random,
    probe_optimal_moves_on_states,
    run_tournament,
)
from ppo.utils import (
    CSVLogger,
    get_rng_state,
    load_checkpoint,
    load_yaml,
    make_run_dir,
    save_checkpoint,
    set_rng_state,
    set_seed,
)


def _parse_epoch_from_name(name: str) -> int:
    m = re.search(r"epoch_(\d+)", name)
    return int(m.group(1)) if m else -1


def find_latest_checkpoint(base_dir: str, run_name: str) -> Optional[str]:
    base = Path(base_dir)
    if not base.exists():
        return None

    run_suffix = f"_{run_name}"
    run_dirs = sorted(
        [d for d in base.iterdir() if d.is_dir() and d.name.endswith(run_suffix)],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    for run_dir in run_dirs:
        ckpt_dir = run_dir / "checkpoints"
        if not ckpt_dir.is_dir():
            continue
        ckpts = list(ckpt_dir.glob("ckpt_*_epoch_*.pt")) + list(
            ckpt_dir.glob("ckpt_epoch_*.pt")
        )
        if not ckpts:
            continue
        ckpts.sort(
            key=lambda p: (_parse_epoch_from_name(p.name), p.stat().st_mtime),
            reverse=True,
        )
        return str(ckpts[0])

    return None


def select_device(device_cfg: str) -> torch.device:
    if device_cfg == "cpu":
        return torch.device("cpu")
    if device_cfg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def build_agents(agents_cfg: Dict, device: torch.device, ppo_cfg: PPOConfig) -> List[PPOAgent]:
    agents: List[PPOAgent] = []
    for spec in agents_cfg.get("agents", []):
        model = build_model(spec)
        agents.append(PPOAgent(spec["name"], model, device, ppo_cfg))
    if len(agents) < 2:
        raise ValueError("Need at least 2 agents for league training.")
    return agents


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

    device = select_device(str(cfg.get("device", "auto")))

    ppo_cfg = PPOConfig(**(cfg.get("ppo", {}) or {}))

    env_cfg = cfg.get("env", {}) or {}
    env = AgingTTTEnv(
        max_age=int(env_cfg.get("max_age", 3)),
        max_steps=int(env_cfg.get("max_steps", 50)),
        step_penalty=float(env_cfg.get("step_penalty", -0.01)),
        shaping_gamma=float(ppo_cfg.gamma),
        shaping_scale=float(env_cfg.get("shaping_scale", 0.2)),
        shaping_clip=float(env_cfg.get("shaping_clip", 0.2)),
    )

    league_raw = cfg.get("league", {}) or {}
    intervals = cfg.get("intervals", {}) or {}
    league_cfg = LeagueConfig(
        total_epochs=int(league_raw.get("total_epochs", 400)),
        target_steps_per_epoch_per_agent=int(league_raw.get("target_steps_per_epoch_per_agent", 10_000)),
        episodes_per_epoch_per_agent=int(league_raw.get("episodes_per_epoch_per_agent", 0)),
        snapshot_interval=int(league_raw.get("snapshot_interval", 25)),
        snapshot_max_per_agent=int(league_raw.get("snapshot_max_per_agent", 6)),
        pfsp_alpha=float(league_raw.get("pfsp_alpha", 2.0)),
        pfsp_mix_p=float(league_raw.get("pfsp_mix_p", 0.70)),
        hard_mix_p=float(league_raw.get("hard_mix_p", 0.20)),
        easy_mix_p=float(league_raw.get("easy_mix_p", 0.10)),
        p_snapshot_opponent=float(league_raw.get("p_snapshot_opponent", 0.30)),
        dirichlet_alpha=float(league_raw.get("dirichlet_alpha", 0.30)),
        dirichlet_eps=float(league_raw.get("dirichlet_eps", 0.25)),
        dirichlet_moves=int(league_raw.get("dirichlet_moves", 4)),
        random_start_ply=int(league_raw.get("random_start_ply", 2)),
        start_from_pool_p=float(league_raw.get("start_from_pool_p", 0.0)),
        state_pool_size=int(league_raw.get("state_pool_size", 0)),
        state_pool_min_step=int(league_raw.get("state_pool_min_step", 0)),
        state_pool_store_p=float(league_raw.get("state_pool_store_p", 0.0)),
        video_interval=int(intervals.get("video_interval", 50)),
        video_episodes=int(intervals.get("video_episodes", 1)),
        entropy_schedule=league_raw.get("entropy_schedule", None),
    )

    logging_cfg = cfg.get("logging", {}) or {}
    base_dir = str(logging_cfg.get("base_dir", "experiments"))
    run_name = str(logging_cfg.get("run_name", "aging_ttt"))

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

    agents = build_agents(agents_cfg, device, ppo_cfg)
    trainer = LeagueTrainer(env, agents, ppo_cfg, league_cfg, run_dir)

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
                pg["lr"] = ppo_cfg.lr
            agent.snapshots = snaps
        trainer.games = ckpt["league_games"]
        trainer.wins = ckpt["league_wins"]
        if "rng_state" in ckpt:
            set_rng_state(ckpt["rng_state"])
        if "league_draws" in ckpt:
            trainer.draws = ckpt["league_draws"]

    # Evaluation baselines: initial (epoch-0) networks, persisted per run.
    baselines_path = run_path / "baselines" / "init_agents.pt"
    if baselines_path.exists():
        init_state_dicts = load_checkpoint(str(baselines_path), device=torch.device("cpu"))
    else:
        init_state_dicts = [{k: v.detach().cpu().clone() for k, v in a.model.state_dict().items()} for a in trainer.agents]
        save_checkpoint(str(baselines_path), init_state_dicts)

    baseline_agents = build_agents(agents_cfg, device, ppo_cfg)
    for b, sd in zip(baseline_agents, init_state_dicts):
        b.model.load_state_dict(sd)

    append_logs = ckpt is not None
    train_fields = ["epoch"]
    for idx, _ in enumerate(trainer.agents):
        train_fields += [
            f"a{idx}_policy_loss",
            f"a{idx}_value_loss",
            f"a{idx}_entropy",
            f"a{idx}_kl",
            f"a{idx}_clip",
            f"a{idx}_snapshots",
        ]
    train_log = CSVLogger(run_path / "logs" / "train_log.csv", train_fields, append=append_logs)
    eval_log = CSVLogger(
        run_path / "logs" / "eval_log.csv",
        [
            "epoch",
            "kind",
            "i",
            "j",
            "wins_i",
            "wins_j",
            "draws",
            "agent",
            "optimal_frac",
        ],
        append=append_logs,
    )

    ckpt_interval = int(intervals.get("checkpoint_interval", 25))
    eval_interval = int(intervals.get("eval_interval", 50))
    eval_games = int(intervals.get("eval_games_per_pair", 200))
    eval_mode = str(intervals.get("eval_mode", "sampled"))
    eval_temperature = float(intervals.get("eval_temperature", 1.0))
    probe_states = int(intervals.get("probe_states", 0))
    eval_vs_random_games = int(intervals.get("eval_vs_random_games", 0))
    eval_vs_init_games = int(intervals.get("eval_vs_init_games", 0))
    eval_opening_random_ply = int(intervals.get("eval_opening_random_ply", 0))
    eval_seed = int(intervals.get("eval_seed", seed + 12345))
    probe_seed = int(intervals.get("probe_seed", seed + 54321))
    probe_min_step = int(intervals.get("probe_min_step", 0))

    fixed_probe = None
    probe_solver = None
    if probe_states > 0:
        fixed_probe = build_fixed_probe(env, num_states=probe_states, seed=probe_seed, min_step_count=probe_min_step)
        probe_solver = AgingSolver(max_age=env.max_age, max_steps=env.max_steps)

    def dump_ckpt(epoch: int, tag: str):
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
                "rng_state": get_rng_state(),
                "agents_cfg": agents_cfg,
                "training_cfg": cfg,
                "device": str(device),
                "seed": seed,
            },
        )
        print(f"[checkpoint] saved {ckpt_path}")

    last_completed_epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, league_cfg.total_epochs + 1):
            metrics = trainer.run_epoch(epoch)

            row = {"epoch": epoch}
            for idx, agent in enumerate(trainer.agents):
                m = metrics[agent.name]
                row[f"a{idx}_policy_loss"] = m["policy_loss"]
                row[f"a{idx}_value_loss"] = m["value_loss"]
                row[f"a{idx}_entropy"] = m["entropy"]
                row[f"a{idx}_kl"] = m["approx_kl"]
                row[f"a{idx}_clip"] = m["clip_frac"]
                row[f"a{idx}_snapshots"] = len(agent.snapshots)
            train_log.log(row)

            if epoch % ckpt_interval == 0:
                dump_ckpt(epoch, "regular")

            if epoch % eval_interval == 0:
                # Baselines (absolute scale).
                if eval_vs_random_games > 0:
                    for i, agent in enumerate(trainer.agents):
                        wi, wj, d = eval_vs_random(
                            env,
                            agent,
                            games=eval_vs_random_games,
                            start_player=1,
                            mode="greedy",
                            temperature=1.0,
                            opening_random_ply=eval_opening_random_ply,
                            seed=eval_seed + 1000 * i + 0,
                        )
                        eval_log.log(
                            {
                                "epoch": epoch,
                                "kind": "vs_random_xfirst",
                                "i": i,
                                "j": -1,
                                "wins_i": wi,
                                "wins_j": wj,
                                "draws": d,
                                "agent": agent.name,
                            }
                        )
                        wi, wj, d = eval_vs_random(
                            env,
                            agent,
                            games=eval_vs_random_games,
                            start_player=-1,
                            mode="greedy",
                            temperature=1.0,
                            opening_random_ply=eval_opening_random_ply,
                            seed=eval_seed + 1000 * i + 1,
                        )
                        eval_log.log(
                            {
                                "epoch": epoch,
                                "kind": "vs_random_ofirst",
                                "i": i,
                                "j": -1,
                                "wins_i": wi,
                                "wins_j": wj,
                                "draws": d,
                                "agent": agent.name,
                            }
                        )

                if eval_vs_init_games > 0:
                    for i, agent in enumerate(trainer.agents):
                        base = baseline_agents[i]
                        wi, wj, d = eval_vs_agent(
                            env,
                            agent,
                            base,
                            games=eval_vs_init_games,
                            start_player=1,
                            mode="greedy",
                            temperature=1.0,
                            opening_random_ply=eval_opening_random_ply,
                            seed=eval_seed + 2000 * i + 0,
                        )
                        eval_log.log(
                            {
                                "epoch": epoch,
                                "kind": "vs_init_xfirst",
                                "i": i,
                                "j": -2,
                                "wins_i": wi,
                                "wins_j": wj,
                                "draws": d,
                                "agent": agent.name,
                            }
                        )
                        wi, wj, d = eval_vs_agent(
                            env,
                            agent,
                            base,
                            games=eval_vs_init_games,
                            start_player=-1,
                            mode="greedy",
                            temperature=1.0,
                            opening_random_ply=eval_opening_random_ply,
                            seed=eval_seed + 2000 * i + 1,
                        )
                        eval_log.log(
                            {
                                "epoch": epoch,
                                "kind": "vs_init_ofirst",
                                "i": i,
                                "j": -2,
                                "wins_i": wi,
                                "wins_j": wj,
                                "draws": d,
                                "agent": agent.name,
                            }
                        )

                results = run_tournament(
                    env,
                    trainer.agents,
                    games_per_pair=eval_games,
                    mode=eval_mode,
                    temperature=eval_temperature,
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

                if fixed_probe is not None and probe_solver is not None:
                    probe = probe_optimal_moves_on_states(env, trainer.agents, fixed_probe, solver=probe_solver)
                    for name, frac in probe.items():
                        eval_log.log({"epoch": epoch, "kind": "probe", "agent": name, "optimal_frac": frac})

            if epoch % 10 == 0:
                wrs = []
                for i in range(len(trainer.agents)):
                    for j in range(i + 1, len(trainer.agents)):
                        wrs.append(f"{i}-{j}:{trainer.winrate(i,j):.2f}")
                print(f"[epoch {epoch}] winrates {' '.join(wrs)}")

            last_completed_epoch = epoch
    except KeyboardInterrupt:
        print("\n[interrupt] Ctrl+C detected, saving checkpoint...")
        dump_ckpt(last_completed_epoch, "interrupt")
        print("[interrupt] checkpoint saved. You can resume from it.")

    print("Done. Run dir:", run_dir)


if __name__ == "__main__":
    main()
