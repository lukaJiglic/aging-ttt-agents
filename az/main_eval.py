from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from az.az_league import AZAgent, AZConfig, mcts_action, probe_optimal_moves, run_tournament_mcts
from az.game import AgingTTTEnv
from az.models import LineAttentionNet, TinyResNet
from az.utils import CSVLogger, load_checkpoint, load_yaml, now_tag, render_board_png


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


def build_agents(agents_cfg: Dict, device: torch.device, az_cfg: AZConfig) -> List[AZAgent]:
    agents: List[AZAgent] = []
    for spec in agents_cfg.get("agents", []):
        agents.append(AZAgent(spec["name"], build_model(spec), device, az_cfg))
    return agents


def _print_board(owner, age):
    for r in range(3):
        row = []
        for c in range(3):
            o = int(owner[r, c])
            if o == 0:
                row.append(" . ")
            else:
                ch = "X" if o == 1 else "O"
                row.append(f"{ch}{int(age[r, c])}")
        print(" ".join(row))


def _read_action(legal_mask) -> int | None:
    while True:
        s = input("move (0-8 or 'r c', q=quit): ").strip().lower()
        if s in {"q", "quit", "exit"}:
            return None
        parts = s.replace(",", " ").split()
        try:
            if len(parts) == 1:
                a = int(parts[0])
            elif len(parts) == 2:
                r = int(parts[0])
                c = int(parts[1])
                if not (0 <= r <= 2 and 0 <= c <= 2):
                    print("invalid r,c (use 0..2)")
                    continue
                a = r * 3 + c
            else:
                print("invalid input")
                continue
        except ValueError:
            print("invalid input")
            continue

        if not (0 <= a <= 8):
            print("invalid action (use 0..8)")
            continue
        if float(legal_mask[a]) < 0.5:
            print("illegal move (cell not empty)")
            continue
        return a


def play_human(
    env: AgingTTTEnv,
    agent: AZAgent | None,
    az_cfg: AZConfig,
    human: str,
    video_dir: str | Path,
) -> None:
    if human == "random":
        human_player = 1 if torch.rand(()) < 0.5 else -1
    else:
        human_player = 1 if human.upper() == "X" else -1

    env.reset(start_player=1)
    video_dir = Path(video_dir)
    video_dir.mkdir(parents=True, exist_ok=True)
    frame_id = 0

    print("Action indices:")
    print("0 1 2\n3 4 5\n6 7 8\n")
    print(f"You are {'X' if human_player == 1 else 'O'}")
    print(f"[frames] writing PNG frames to: {video_dir}")

    render_board_png(
        env.owner,
        env.age,
        video_dir / f"{frame_id:04d}.png",
        title=f"start to_move={'X' if env.current_player == 1 else 'O'}",
    )
    frame_id += 1

    while True:
        p = int(env.current_player)
        to_move = "X" if p == 1 else "O"

        legal_mask = env.legal_mask(p)

        print(f"\nply={env.step_count} to_move={to_move}")
        _print_board(env.owner, env.age)
        legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
        print("legal:", legal)

        if p == human_player:
            a = _read_action(legal_mask)
            if a is None:
                print("quit")
                return
        else:
            if agent is None:
                a = int(np.random.choice(legal))
            else:
                a = mcts_action(
                    env=env,
                    agent=agent,
                    sims=int(az_cfg.eval_sims),
                    c_puct=float(az_cfg.c_puct),
                    temperature=0.0,
                    ensemble_k=int(az_cfg.symmetry_ensemble_k),
                )
                print("agent plays:", a)

        _, done, winner = env.step(a)

        render_board_png(
            env.owner,
            env.age,
            video_dir / f"{frame_id:04d}.png",
            title=f"ply={env.step_count} to_move={'X' if env.current_player==1 else 'O'} winner={winner}",
        )
        frame_id += 1

        if done:
            if winner == 1:
                print("\nWinner: X")
            elif winner == -1:
                print("\nWinner: O")
            else:
                print("\nDraw")
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="")
    ap.add_argument("--games-per-pair", type=int, default=200)
    ap.add_argument("--probe-states", type=int, default=0)
    ap.add_argument("--play", action="store_true", help="Play as human vs an agent.")
    ap.add_argument("--agent-idx", type=int, default=0, help="Which agent index to play against.")
    ap.add_argument("--human", type=str, default="X", choices=["X", "O", "random"])
    ap.add_argument("--opponent", type=str, default="agent", choices=["agent", "random"])
    ap.add_argument("--play-outdir", type=str, default="", help="Optional custom directory for PNG frames.")
    args = ap.parse_args()

    device = select_device("auto")

    ckpt_path = args.checkpoint
    if args.play and not ckpt_path and args.opponent == "agent":
        from az.main_train import find_latest_checkpoint

        cfg = load_yaml(Path(__file__).resolve().parent / "config" / "training.yaml")
        logging_cfg = cfg.get("logging", {}) or {}
        base_dir = str(logging_cfg.get("base_dir", "experiments"))
        run_name = str(logging_cfg.get("run_name", "aging_ttt_az"))
        ckpt_path = find_latest_checkpoint(base_dir, run_name) or ""
        if ckpt_path:
            print(f"[auto-checkpoint] {ckpt_path}")

    if not args.play and not ckpt_path:
        ap.error("--checkpoint is required unless --play is used.")

    ckpt = load_checkpoint(ckpt_path, device=device) if ckpt_path else None

    agents_cfg = (ckpt.get("agents_cfg") if ckpt else None) or {}
    training_cfg = (ckpt.get("training_cfg") if ckpt else None) or {}

    az_raw = training_cfg.get("az", {}) or {}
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
    env_cfg = training_cfg.get("env", {}) or {}
    env = AgingTTTEnv(
        max_age=int(env_cfg.get("max_age", 3)),
        max_steps=int(env_cfg.get("max_steps", 50)),
        step_penalty=float(env_cfg.get("step_penalty", -0.005)),
        shaping_gamma=0.99,
        shaping_scale=float(env_cfg.get("shaping_scale", 0.15)),
        shaping_clip=float(env_cfg.get("shaping_clip", 0.20)),
    )

    agents: List[AZAgent] = []
    if ckpt is not None:
        agents = build_agents(agents_cfg, device, az_cfg)
        for agent, sd in zip(agents, ckpt["agent_state_dicts"]):
            agent.model.load_state_dict(sd)
            agent.model.eval()

    if args.play:
        opponent_agent = None
        if args.opponent == "agent":
            if not ckpt_path:
                raise SystemExit("No checkpoint found. Train first, or pass --checkpoint, or use --opponent random.")
            if not agents:
                raise SystemExit("No agents found in checkpoint.")
            if not (0 <= int(args.agent_idx) < len(agents)):
                raise SystemExit(f"--agent-idx out of range (0..{len(agents)-1})")
            opponent_agent = agents[int(args.agent_idx)]

        if args.play_outdir:
            out_dir = args.play_outdir
        elif ckpt is not None:
            out_dir = str(Path(ckpt["run_dir"]) / "videos" / f"human_{now_tag()}_vs_{args.opponent}{args.agent_idx}")
        else:
            out_dir = str(Path("experiments") / f"human_{now_tag()}" / "videos")
        play_human(env, opponent_agent, az_cfg=az_cfg, human=args.human, video_dir=out_dir)
        return

    run_dir = Path(ckpt.get("run_dir", ".")) if ckpt is not None else Path(".")
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    results = run_tournament_mcts(
        env,
        agents,
        games_per_pair=int(args.games_per_pair),
        sims=int(az_cfg.eval_sims),
        c_puct=float(az_cfg.c_puct),
        temperature=0.0,
        ensemble_k=int(az_cfg.symmetry_ensemble_k),
    )
    out = CSVLogger(logs_dir / "eval_tournament.csv", ["i", "j", "wins_i", "wins_j", "draws"])
    for (i, j), (wi, wj, d) in results.items():
        out.log({"i": i, "j": j, "wins_i": wi, "wins_j": wj, "draws": d})
        print(f"pair {i}-{j}: i_wins={wi} j_wins={wj} draws={d}")

    if int(args.probe_states) > 0:
        probe = probe_optimal_moves(env, agents, num_states=int(args.probe_states))
        probe_log = CSVLogger(logs_dir / "probe_log.csv", ["agent", "optimal_frac"])
        for name, frac in probe.items():
            probe_log.log({"agent": name, "optimal_frac": frac})
            print(f"probe {name}: optimal_frac={frac:.3f}")

    print("Logs saved to:", logs_dir)


if __name__ == "__main__":
    main()
