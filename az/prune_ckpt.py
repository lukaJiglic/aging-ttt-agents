import argparse
import shutil
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_ckpt", required=True)
    ap.add_argument("--out_ckpt", required=True)
    ap.add_argument("--keep", required=True, help="Comma list, e.g. 0,1")
    ap.add_argument("--new_run_dir", required=True)
    args = ap.parse_args()

    keep = [int(x) for x in args.keep.split(",") if x.strip() != ""]
    keep_set = set(keep)
    remap = {old: i for i, old in enumerate(keep)}

    ckpt = torch.load(args.in_ckpt, map_location="cpu", weights_only=False)
    if "agent_state_dicts" not in ckpt:
        raise KeyError("Checkpoint missing key: agent_state_dicts")
    if not keep:
        raise SystemExit("--keep is empty")
    n_agents = len(ckpt["agent_state_dicts"])
    if any(i < 0 or i >= n_agents for i in keep):
        raise SystemExit(f"--keep indices out of range for checkpoint (n_agents={n_agents}): {keep}")

    # copy replay npz into new run_dir (so you don't overwrite old run)
    new_run_dir = Path(args.new_run_dir)
    (new_run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (new_run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (new_run_dir / "videos").mkdir(parents=True, exist_ok=True)
    (new_run_dir / "replay").mkdir(parents=True, exist_ok=True)

    old_replay = Path(ckpt["replay_npz"])
    if not old_replay.exists():
        raise FileNotFoundError(f"replay npz not found: {old_replay}")
    new_replay = new_run_dir / "replay" / "replay_latest.npz"
    shutil.copy2(old_replay, new_replay)

    # filter per-agent lists
    ckpt["agent_state_dicts"] = [ckpt["agent_state_dicts"][i] for i in keep]
    ckpt["optim_state_dicts"] = [ckpt["optim_state_dicts"][i] for i in keep]
    ckpt["snapshots"] = [ckpt["snapshots"][i] for i in keep]
    ckpt["ratings"] = np.asarray(ckpt["ratings"])[keep]

    # filter league matrices
    G = np.asarray(ckpt["league_games"])
    W = np.asarray(ckpt["league_wins"])
    D = np.asarray(ckpt["league_draws"])
    ckpt["league_games"] = G[np.ix_(keep, keep)]
    ckpt["league_wins"] = W[np.ix_(keep, keep)]
    ckpt["league_draws"] = D[np.ix_(keep, keep)]

    # filter benchmark_pool (list of (idx, state_dict))
    new_pool = []
    for idx, sd in ckpt.get("benchmark_pool", []):
        if int(idx) in keep_set:
            new_pool.append((remap[int(idx)], sd))
    ckpt["benchmark_pool"] = new_pool

    # filter agents_cfg (used by main_eval.py)
    agents_cfg = ckpt.get("agents_cfg")
    if isinstance(agents_cfg, dict) and "agents" in agents_cfg:
        agents = list(agents_cfg.get("agents") or [])
        agents_cfg["agents"] = [agents[i] for i in keep]
        ckpt["agents_cfg"] = agents_cfg

    # update run_dir + replay path
    ckpt["run_dir"] = str(new_run_dir)
    ckpt["replay_npz"] = str(new_replay)

    Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out_ckpt)
    print("saved:", args.out_ckpt)


if __name__ == "__main__":
    main()
