from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from tournament import ckpt_loader
from tournament import elo as elo_mod
from tournament import io_utils
from tournament import match
from tournament import start_states


@dataclass(frozen=True)
class Fixture:
    agent_p1_index: int
    agent_p2_index: int
    start_state_id: int


def _overall_score_a(agg: Dict[str, int]) -> tuple[float, float, int]:
    total = sum(int(v) for v in agg.values())
    a_w = int(agg["A_as_P1_win"] + agg["A_as_P2_win"])
    a_d = int(agg["A_as_P1_draw"] + agg["A_as_P2_draw"])
    a_score = (float(a_w) + 0.5 * float(a_d)) / float(total) if total > 0 else 0.0
    return float(a_score), float(1.0 - float(a_score)), int(total)


def _stable_elos_from_pairwise(
    *,
    agent_ids: Sequence[str],
    pairwise: Dict[Tuple[str, str], Dict[str, int]],
    eps: float = 1e-4,
) -> Dict[str, float]:
    agent_ids_sorted = sorted(list(agent_ids))
    n = int(len(agent_ids_sorted))
    if n == 0:
        return {}
    idx = {aid: i for i, aid in enumerate(agent_ids_sorted)}

    L = np.zeros((n, n), dtype=np.float64)
    b = np.zeros((n,), dtype=np.float64)
    for (a_id, b_id), agg in pairwise.items():
        a_score, _, total = _overall_score_a(agg)
        if int(total) <= 0:
            continue

        p = min(max(float(a_score), float(eps)), 1.0 - float(eps))
        d_ab = 400.0 * math.log10(p / (1.0 - p))
        w = float(total)

        i = int(idx[a_id])
        j = int(idx[b_id])
        L[i, i] += w
        L[j, j] += w
        L[i, j] -= w
        L[j, i] -= w
        b[i] += w * d_ab
        b[j] -= w * d_ab

    ones = np.ones((n, 1), dtype=np.float64)
    M = np.block([[L, ones], [ones.T, np.zeros((1, 1), dtype=np.float64)]])
    rhs = np.concatenate([b, np.array([0.0], dtype=np.float64)])
    try:
        sol = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError as e:
        raise SystemExit(f"Stable rating solve failed (singular matrix): {e}") from e
    r = sol[:n]
    return {aid: float(1000.0 + float(r[int(idx[aid])])) for aid in agent_ids_sorted}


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


def _filter_agents(agents: Sequence[ckpt_loader.LoadedAgent], selector: str) -> List[ckpt_loader.LoadedAgent]:
    selector = str(selector).strip()
    agents_sorted = sorted(list(agents), key=lambda a: a.agent_id)
    if selector.lower() == "all":
        return agents_sorted

    if selector.isdigit() or (selector.startswith("-") and selector[1:].isdigit()):
        idx = int(selector)
        if not (0 <= idx < len(agents_sorted)):
            raise SystemExit(f"--agent index out of range (0..{len(agents_sorted)-1}): {idx}")
        return [agents_sorted[idx]]

    needle = selector.lower()
    matches = [a for a in agents_sorted if needle in a.agent_id.lower()]
    if not matches:
        available = ", ".join([f"{i}:{a.agent_id}" for i, a in enumerate(agents_sorted)])
        raise SystemExit(f"--agent {selector!r} did not match any agent_id. Available: {available}")
    return matches


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    class _Fmt(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
        pass

    ap = argparse.ArgumentParser(
        description="League / round-robin eval (logits-only) for Aging Tic-Tac-Toe agents.",
        epilog=(
            "Examples:\n"
            "  py -m tournament.league --ckpt_paths ckpt1.pt,ckpt2.pt,ckpt3.pt --states_k 2000 --states_tmax 16 --seed 0 --out_dir league_out\n"
            "  py -m tournament.league --ckpt_paths ckpt1.pt,ckpt2.pt,ckpt3.pt --agent \"ckpt2::resnet_w48\" --states_k 2000 --states_tmax 16 --seed 0 --out_dir league_out\n"
        ),
        formatter_class=_Fmt,
    )
    ap.add_argument("--ckpt_paths", type=str, default="", help="Comma-separated checkpoint paths: a.pt,b.pt,...")
    ap.add_argument("--ckpt_dir", type=str, default="", help="Checkpoint directory (or a .pt file).")
    ap.add_argument("--ckpt", type=str, default="latest", help="latest | all | FILE")
    ap.add_argument("--agent", type=str, default="all", help="all | NAME(substring) | INDEX (in sorted agent_id list)")
    ap.add_argument("--states_k", type=int, default=2000, help="Number of start states (suite size).")
    ap.add_argument("--states_tmax", type=int, default=16, help="Max rollout length for start-state generation.")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (also used for start-state suite).")
    ap.add_argument(
        "--tournament_seed",
        type=int,
        default=None,
        help="RNG seed for fixture shuffling (defaults to --seed).",
    )
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory.")
    ap.add_argument("--device", type=str, default="auto", help="cpu|cuda|auto")
    ap.add_argument("--elo_kfactor", type=float, default=24.0, help="Elo K-factor.")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = _select_device(args.device)

    out_dir = Path(args.out_dir)
    io_utils.ensure_dir(out_dir)

    ckpt_paths = ckpt_loader.parse_ckpt_paths(
        ckpt_paths=str(args.ckpt_paths).strip() or None,
        ckpt_dir=str(args.ckpt_dir).strip() or None,
        ckpt=str(args.ckpt),
    )

    agents_all = ckpt_loader.load_agents_from_checkpoints(ckpt_paths, device=device)
    agents_all = sorted(agents_all, key=lambda a: a.agent_id)
    target_agents = _filter_agents(agents_all, str(args.agent))

    max_age = 3
    max_steps = 50

    suite_path, states, suite_stats = start_states.load_or_generate_start_states(
        out_dir=out_dir,
        k=int(args.states_k),
        tmax=int(args.states_tmax),
        seed=int(args.seed),
        max_age=max_age,
        max_steps=max_steps,
    )

    suite_meta = start_states.compute_suite_meta(states, max_age=max_age, max_steps=max_steps)
    if int(suite_meta["num_step_odd"]) <= 0 or int(suite_meta["num_step_even"]) <= 0:
        raise SystemExit(f"suite is biased (missing parity): {suite_meta}")
    if int(suite_meta["num_win1"]) != 0:
        raise SystemExit(f"suite contains win-in-1 start states (expected 0): {suite_meta}")

    suite_env = start_states.game.AgingTTTEnv(max_age=int(max_age), max_steps=int(max_steps))
    state_step_count = [int(s.step_count) for s in states]
    state_current_player = [int(s.current_player) for s in states]
    state_is_win1 = [bool(start_states._is_win_in_1(s, env=suite_env)) for s in states]

    agent_ids = [a.agent_id for a in agents_all]
    elo: Dict[str, float] = {aid: 1000.0 for aid in agent_ids}
    elo_p1: Dict[str, float] = {aid: 1000.0 for aid in agent_ids}
    elo_p2: Dict[str, float] = {aid: 1000.0 for aid in agent_ids}

    target_ids = {a.agent_id for a in target_agents}
    full_round_robin = str(args.agent).strip().lower() == "all"

    pair_indices: List[Tuple[int, int]] = []
    for i in range(len(agents_all)):
        for j in range(i + 1, len(agents_all)):
            if full_round_robin or (agents_all[i].agent_id in target_ids) or (agents_all[j].agent_id in target_ids):
                pair_indices.append((i, j))

    if not pair_indices:
        raise SystemExit("No pairs scheduled (check --agent selection).")

    fixtures: List[Fixture] = []
    for i, j in pair_indices:
        for s_id in range(len(states)):
            fixtures.append(Fixture(agent_p1_index=int(i), agent_p2_index=int(j), start_state_id=int(s_id)))
            fixtures.append(Fixture(agent_p1_index=int(j), agent_p2_index=int(i), start_state_id=int(s_id)))

    if not fixtures:
        raise SystemExit("No fixtures scheduled (check --agent selection and --states_k).")

    tournament_seed = int(args.seed) if args.tournament_seed is None else int(args.tournament_seed)
    rng = random.Random(int(tournament_seed))
    rng.shuffle(fixtures)

    expected_total_games = int(len(states)) * int(len(pair_indices)) * 2
    if len(fixtures) != expected_total_games:
        raise SystemExit(
            f"Sanity check failed: fixtures={len(fixtures)} != expected_total_games={expected_total_games} "
            f"(K={len(states)}, pairs={len(pair_indices)})"
        )

    pairwise: Dict[Tuple[str, str], Dict[str, int]] = {}
    for i, j in pair_indices:
        a = agents_all[i].agent_id
        b = agents_all[j].agent_id
        pairwise[(a, b)] = {
            "A_as_P1_win": 0,
            "A_as_P1_draw": 0,
            "A_as_P1_loss": 0,
            "A_as_P2_win": 0,
            "A_as_P2_draw": 0,
            "A_as_P2_loss": 0,
        }

    pairwise_hard: Dict[Tuple[str, str], Dict[str, int]] = {}
    for k_pair, agg in pairwise.items():
        pairwise_hard[k_pair] = {k: 0 for k in agg.keys()}

    games_path = out_dir / "games.csv"
    games_fields = [
        "game_id",
        "agent_p1_id",
        "agent_p2_id",
        "start_state_id",
        "start_step_count",
        "start_current_player",
        "start_is_win1",
        "winner",
        "moves",
        "length",
    ]
    games_file, games_writer = io_utils.open_csv_writer(games_path, games_fields)

    illegal_moves_by_agent: Dict[str, int] = {aid: 0 for aid in agent_ids}
    total_illegal_moves = 0
    per_pair_games: Dict[Tuple[str, str], int] = {(agents_all[i].agent_id, agents_all[j].agent_id): 0 for i, j in pair_indices}
    per_state_games: List[int] = [0 for _ in range(len(states))]

    total_games = 0
    p1_wins = 0
    p2_wins = 0
    draws = 0
    sum_length = 0
    lengths: List[int] = []
    count_length_1 = 0

    agent_wins: Dict[str, int] = {aid: 0 for aid in agent_ids}
    agent_draws: Dict[str, int] = {aid: 0 for aid in agent_ids}
    agent_losses: Dict[str, int] = {aid: 0 for aid in agent_ids}
    agent_games: Dict[str, int] = {aid: 0 for aid in agent_ids}

    start_t = time.time()
    game_id = 0
    num_games = 0
    try:
        for fx in fixtures:
            agent_p1 = agents_all[int(fx.agent_p1_index)]
            agent_p2 = agents_all[int(fx.agent_p2_index)]

            p1_id = agent_p1.agent_id
            p2_id = agent_p2.agent_id
            s_id = int(fx.start_state_id)
            s = states[s_id]

            winner, moves, illegal_by = match.play_game_from_state(
                s, agent_p1.policy, agent_p2.policy, max_age=max_age, max_steps=max_steps
            )

            games_writer.writerow(
                {
                    "game_id": int(game_id),
                    "agent_p1_id": p1_id,
                    "agent_p2_id": p2_id,
                    "start_state_id": int(s_id),
                    "start_step_count": int(state_step_count[s_id]),
                    "start_current_player": int(state_current_player[s_id]),
                    "start_is_win1": int(bool(state_is_win1[s_id])),
                    "winner": int(winner),
                    "moves": " ".join(str(x) for x in moves),
                    "length": int(len(moves)),
                }
            )
            game_id += 1
            num_games += 1
            total_games += 1

            game_len = int(len(moves))
            sum_length += int(game_len)
            lengths.append(int(game_len))
            if int(game_len) == 1:
                count_length_1 += 1

            agent_games[p1_id] += 1
            agent_games[p2_id] += 1
            if int(winner) == 1:
                p1_wins += 1
                agent_wins[p1_id] += 1
                agent_losses[p2_id] += 1
            elif int(winner) == -1:
                p2_wins += 1
                agent_wins[p2_id] += 1
                agent_losses[p1_id] += 1
            else:
                draws += 1
                agent_draws[p1_id] += 1
                agent_draws[p2_id] += 1

            if int(illegal_by) == 1:
                illegal_moves_by_agent[p1_id] += 1
                total_illegal_moves += 1
            elif int(illegal_by) == -1:
                illegal_moves_by_agent[p2_id] += 1
                total_illegal_moves += 1

            lo = int(fx.agent_p1_index)
            hi = int(fx.agent_p2_index)
            if lo > hi:
                lo, hi = hi, lo
            a_id = agents_all[lo].agent_id
            b_id = agents_all[hi].agent_id

            per_pair_games[(a_id, b_id)] += 1
            per_state_games[s_id] += 1

            is_hard = not bool(state_is_win1[s_id])
            agg = pairwise[(a_id, b_id)]
            agg_hard = pairwise_hard[(a_id, b_id)] if bool(is_hard) else None
            if int(fx.agent_p1_index) == int(lo):
                # A assigned to player +1 (P1).
                if int(winner) == 1:
                    agg["A_as_P1_win"] += 1
                    if agg_hard is not None:
                        agg_hard["A_as_P1_win"] += 1
                elif int(winner) == 0:
                    agg["A_as_P1_draw"] += 1
                    if agg_hard is not None:
                        agg_hard["A_as_P1_draw"] += 1
                else:
                    agg["A_as_P1_loss"] += 1
                    if agg_hard is not None:
                        agg_hard["A_as_P1_loss"] += 1
            else:
                # A assigned to player -1 (P2).
                if int(winner) == -1:
                    agg["A_as_P2_win"] += 1
                    if agg_hard is not None:
                        agg_hard["A_as_P2_win"] += 1
                elif int(winner) == 0:
                    agg["A_as_P2_draw"] += 1
                    if agg_hard is not None:
                        agg_hard["A_as_P2_draw"] += 1
                else:
                    agg["A_as_P2_loss"] += 1
                    if agg_hard is not None:
                        agg_hard["A_as_P2_loss"] += 1

            s_p1 = elo_mod.score_from_winner(int(winner), perspective=1)
            upd = elo_mod.update_elo(elo[p1_id], elo[p2_id], s_p1, k_factor=float(args.elo_kfactor))
            elo[p1_id], elo[p2_id] = upd.r_a, upd.r_b

            upd_p = elo_mod.update_elo(elo_p1[p1_id], elo_p2[p2_id], s_p1, k_factor=float(args.elo_kfactor))
            elo_p1[p1_id], elo_p2[p2_id] = upd_p.r_a, upd_p.r_b
    finally:
        games_file.close()

    expected_per_pair = int(len(states)) * 2
    bad_pairs = {k: v for k, v in per_pair_games.items() if int(v) != expected_per_pair}
    if bad_pairs:
        raise SystemExit(f"Sanity check failed: per-pair games != {expected_per_pair}: {bad_pairs}")

    expected_per_state = int(len(pair_indices)) * 2
    bad_states = [i for i, v in enumerate(per_state_games) if int(v) != expected_per_state]
    if bad_states:
        raise SystemExit(
            f"Sanity check failed: some start_state_id usage != {expected_per_state}: "
            f"{bad_states[:20]}{'...' if len(bad_states) > 20 else ''}"
        )

    if num_games != expected_total_games:
        raise SystemExit(f"Sanity check failed: num_games={num_games} != expected_total_games={expected_total_games}")

    # pairwise_table.csv
    pairwise_rows = []
    for (a_id, b_id), agg in pairwise.items():
        total = sum(int(v) for v in agg.values())
        a_w = int(agg["A_as_P1_win"] + agg["A_as_P2_win"])
        a_d = int(agg["A_as_P1_draw"] + agg["A_as_P2_draw"])
        a_score = (float(a_w) + 0.5 * float(a_d)) / float(total) if total > 0 else 0.0
        b_score = 1.0 - a_score
        pairwise_rows.append(
            {
                "A": a_id,
                "B": b_id,
                **{k: int(v) for k, v in agg.items()},
                "overall_score_A": a_score,
                "overall_score_B": b_score,
            }
        )
    io_utils.write_csv_rows(
        out_dir / "pairwise_table.csv",
        [
            "A",
            "B",
            "A_as_P1_win",
            "A_as_P1_draw",
            "A_as_P1_loss",
            "A_as_P2_win",
            "A_as_P2_draw",
            "A_as_P2_loss",
            "overall_score_A",
            "overall_score_B",
        ],
        pairwise_rows,
    )

    # pairwise_table_hard.csv (excludes start_is_win1 states)
    pairwise_hard_rows = []
    for (a_id, b_id), agg in pairwise_hard.items():
        a_score, b_score, _total = _overall_score_a(agg)
        pairwise_hard_rows.append(
            {
                "A": a_id,
                "B": b_id,
                **{k: int(v) for k, v in agg.items()},
                "overall_score_A": float(a_score),
                "overall_score_B": float(b_score),
            }
        )
    io_utils.write_csv_rows(
        out_dir / "pairwise_table_hard.csv",
        [
            "A",
            "B",
            "A_as_P1_win",
            "A_as_P1_draw",
            "A_as_P1_loss",
            "A_as_P2_win",
            "A_as_P2_draw",
            "A_as_P2_loss",
            "overall_score_A",
            "overall_score_B",
        ],
        pairwise_hard_rows,
    )

    stable_elos = _stable_elos_from_pairwise(agent_ids=agent_ids, pairwise=pairwise)
    stable_elos_hard = _stable_elos_from_pairwise(agent_ids=agent_ids, pairwise=pairwise_hard)

    stable_rows = [{"agent_id": aid, "elo": float(stable_elos[aid])} for aid in stable_elos]
    stable_rows = sorted(stable_rows, key=lambda r: float(r["elo"]), reverse=True)
    io_utils.write_csv_rows(out_dir / "stable_ratings.csv", ["agent_id", "elo"], stable_rows)

    stable_hard_rows = [{"agent_id": aid, "elo": float(stable_elos_hard[aid])} for aid in stable_elos_hard]
    stable_hard_rows = sorted(stable_hard_rows, key=lambda r: float(r["elo"]), reverse=True)
    io_utils.write_csv_rows(out_dir / "stable_ratings_hard.csv", ["agent_id", "elo"], stable_hard_rows)

    # elo_ratings.csv
    elo_rows = []
    for aid in sorted(agent_ids):
        elo_rows.append(
            {
                "agent_id": aid,
                "elo": float(elo[aid]),
                "elo_as_P1": float(elo_p1[aid]),
                "elo_as_P2": float(elo_p2[aid]),
            }
        )
    io_utils.write_csv_rows(out_dir / "elo_ratings.csv", ["agent_id", "elo", "elo_as_P1", "elo_as_P2"], elo_rows)

    elapsed = time.time() - start_t
    leaderboard = sorted(((aid, float(elo[aid])) for aid in agent_ids), key=lambda x: x[1], reverse=True)
    p1_win_rate = float(p1_wins) / float(total_games) if int(total_games) > 0 else 0.0
    p2_win_rate = float(p2_wins) / float(total_games) if int(total_games) > 0 else 0.0
    draw_rate = float(draws) / float(total_games) if int(total_games) > 0 else 0.0
    mean_length = float(sum_length) / float(total_games) if int(total_games) > 0 else 0.0
    median_length = float(statistics.median(lengths)) if lengths else 0.0
    frac_length_1 = float(count_length_1) / float(total_games) if int(total_games) > 0 else 0.0

    avg_score_rows = []
    for aid in sorted(agent_ids):
        n = int(agent_games[aid])
        w = int(agent_wins[aid])
        d = int(agent_draws[aid])
        l = int(agent_losses[aid])
        score = (float(w) + 0.5 * float(d)) / float(n) if n > 0 else 0.0
        avg_score_rows.append(
            {
                "agent_id": str(aid),
                "avg_score": float(score),
                "games": int(n),
                "wins": int(w),
                "draws": int(d),
                "losses": int(l),
            }
        )
    avg_score_rows = sorted(avg_score_rows, key=lambda r: (-float(r["avg_score"]), str(r["agent_id"])))
    top_by_avg_score = [
        {"rank": int(i + 1), "agent_id": str(r["agent_id"]), "avg_score": float(r["avg_score"])} for i, r in enumerate(avg_score_rows)
    ]
    summary: Dict[str, Any] = {
        "seed": int(args.seed),
        "tournament_seed": int(tournament_seed),
        "fixtures_shuffled": True,
        "K": int(args.states_k),
        "T": int(args.states_tmax),
        "num_agents": int(len(agents_all)),
        "num_target_agents": int(len(target_agents)),
        "num_pairs": int(len(pair_indices)),
        "num_games": int(num_games),
        "expected_num_games": int(expected_total_games),
        "p1_win_rate": float(p1_win_rate),
        "p2_win_rate": float(p2_win_rate),
        "draw_rate": float(draw_rate),
        "mean_length": float(mean_length),
        "median_length": float(median_length),
        "frac_length_1": float(frac_length_1),
        "runtime_sec": float(elapsed),
        "suite_file": str(suite_path),
        "suite_current_player_pos": int(suite_stats.num_current_player_pos),
        "suite_current_player_neg": int(suite_stats.num_current_player_neg),
        "suite_meta": dict(suite_meta),
        "target_agents": sorted(target_ids),
        "total_illegal_moves": int(total_illegal_moves),
        "illegal_moves_by_agent": {k: int(v) for k, v in sorted(illegal_moves_by_agent.items())},
        "sanity": {
            "expected_games_per_pair": int(expected_per_pair),
            "expected_games_per_start_state": int(expected_per_state),
        },
        "top_by_avg_score": list(top_by_avg_score),
        "top_ranking": [
            {"rank": int(i + 1), "agent_id": aid, "elo": float(r)} for i, (aid, r) in enumerate(leaderboard)
        ],
        "top_ranking_elo_online": [
            {"rank": int(i + 1), "agent_id": aid, "elo": float(r)} for i, (aid, r) in enumerate(leaderboard)
        ],
        "top_ranking_avg_score": list(top_by_avg_score),
        "top_ranking_stable": [
            {"rank": int(i + 1), "agent_id": str(row["agent_id"]), "elo": float(row["elo"])}
            for i, row in enumerate(stable_rows)
        ],
        "top_ranking_hard_stable": [
            {"rank": int(i + 1), "agent_id": str(row["agent_id"]), "elo": float(row["elo"])}
            for i, row in enumerate(stable_hard_rows)
        ],
    }
    io_utils.write_json(out_dir / "summary.json", summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
