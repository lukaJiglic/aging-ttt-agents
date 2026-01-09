from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from az.game import (
    AgingTTTEnv,
    EnvState,
    LINES,
    apply_symmetry_np,
    apply_symmetry_tensor,
    ensemble_forward,
    INV_ACTION_PERM,
)
from az.utils import render_board_png


def _masked_logits(logits: torch.Tensor, mask01: torch.Tensor) -> torch.Tensor:
    neg_inf = torch.tensor(-1e9, device=logits.device, dtype=logits.dtype)
    return torch.where(mask01 > 0.5, logits, neg_inf)


def _softmax_masked(logits9: torch.Tensor, legal_mask9: np.ndarray) -> np.ndarray:
    mask_t = torch.from_numpy(legal_mask9).float().unsqueeze(0).to(logits9.device)
    masked = _masked_logits(logits9.unsqueeze(0), mask_t)
    probs = F.softmax(masked, dim=-1).squeeze(0)
    return probs.detach().cpu().numpy().astype(np.float32)


def _visits_to_pi(visits9: np.ndarray) -> np.ndarray:
    v = visits9.astype(np.float32)
    s = float(v.sum())
    if s <= 0:
        return np.ones(9, dtype=np.float32) / 9.0
    return v / s


def _visits_to_sample_dist(visits9: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        pi = np.zeros(9, dtype=np.float32)
        pi[int(np.argmax(visits9))] = 1.0
        return pi
    v = visits9.astype(np.float32)
    v = np.power(v, 1.0 / float(temperature))
    s = float(v.sum())
    if s <= 0:
        return np.ones(9, dtype=np.float32) / 9.0
    return v / s


def canonicalize_state(state: EnvState) -> EnvState:
    best_flat = None
    best_owner = state.owner
    best_age = state.age
    for k in range(8):
        o_t = apply_symmetry_np(state.owner, k)
        a_t = apply_symmetry_np(state.age, k)
        flat = tuple(o_t.reshape(-1).tolist() + a_t.reshape(-1).tolist())
        if best_flat is None or flat < best_flat:
            best_flat = flat
            best_owner = o_t
            best_age = a_t
    return EnvState(
        owner=best_owner.astype(np.int8, copy=True),
        age=best_age.astype(np.int8, copy=True),
        current_player=int(state.current_player),
        step_count=int(state.step_count),
    )


@dataclass
class AZConfig:
    c_puct: float = 1.75
    train_sims: int = 96
    eval_sims: int = 256
    dirichlet_alpha: float = 0.60
    dirichlet_eps: float = 0.25
    dirichlet_moves: int = 8
    temp_moves: int = 8
    temp_init: float = 1.25
    temp_final: float = 0.20
    buffer_size: int = 200_000
    min_buffer_before_train: int = 5_000
    batch_size: int = 2048
    train_steps_per_epoch_per_agent: int = 40
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    max_grad_norm: float = 1.0
    symmetry_ensemble_k: int = 8  # za MCTS/greedy/eval
    symmetry_aug_p: float = 1.0  # verjetnost augmentacije v treningu


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self._next = 0
        self.size = 0

        self.obs = np.zeros((self.capacity, 10, 3, 3), dtype=np.float32)
        self.legal = np.zeros((self.capacity, 9), dtype=np.float32)
        self.pi = np.zeros((self.capacity, 9), dtype=np.float32)
        self.z = np.zeros((self.capacity,), dtype=np.float32)

    def add(self, obs: np.ndarray, legal_mask: np.ndarray, pi: np.ndarray, z: float) -> None:
        idx = int(self._next)
        self.obs[idx] = obs.astype(np.float32, copy=False)
        self.legal[idx] = legal_mask.astype(np.float32, copy=False)
        self.pi[idx] = pi.astype(np.float32, copy=False)
        self.z[idx] = float(z)

        self._next = (self._next + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def add_game(self, examples: Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray, int]], winner: int) -> None:
        w = int(winner)
        for obs, legal, pi, player in examples:
            self.add(obs, legal, pi, z=float(w * int(player)))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.size <= 0:
            raise ValueError("Cannot sample from an empty replay buffer.")
        bs = int(batch_size)
        idx = np.random.randint(0, self.size, size=bs)
        return self.obs[idx], self.legal[idx], self.pi[idx], self.z[idx]

    def save_npz(self, path: str | os.PathLike) -> None:
        path = str(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        if self.size < self.capacity:
            order = np.arange(self.size, dtype=np.int64)
        else:
            order = np.concatenate(
                [
                    np.arange(self._next, self.capacity, dtype=np.int64),
                    np.arange(0, self._next, dtype=np.int64),
                ]
            )

        np.savez_compressed(
            path,
            capacity=np.array([self.capacity], dtype=np.int64),
            size=np.array([self.size], dtype=np.int64),
            obs=self.obs[order],
            legal=self.legal[order],
            pi=self.pi[order],
            z=self.z[order],
        )

    def load_npz(self, path: str | os.PathLike) -> None:
        data = np.load(str(path), allow_pickle=False)
        capacity = int(np.asarray(data["capacity"]).reshape(-1)[0])
        size = int(np.asarray(data["size"]).reshape(-1)[0])
        obs = np.asarray(data["obs"], dtype=np.float32)
        legal = np.asarray(data["legal"], dtype=np.float32)
        pi = np.asarray(data["pi"], dtype=np.float32)
        z = np.asarray(data["z"], dtype=np.float32)

        if capacity != self.capacity:
            raise ValueError(f"ReplayBuffer capacity mismatch: file={capacity} cfg={self.capacity}")
        if obs.shape[0] != size:
            raise ValueError("ReplayBuffer file is corrupted (size != obs rows).")
        if size > self.capacity:
            raise ValueError("ReplayBuffer file has more rows than capacity.")

        self.obs[:size] = obs
        self.legal[:size] = legal
        self.pi[:size] = pi
        self.z[:size] = z

        self.size = int(size)
        self._next = int(size % self.capacity)


class _MCTSNode:
    __slots__ = ("state", "is_terminal", "winner", "is_expanded", "P", "N", "W", "legal", "children")

    def __init__(self, state: EnvState, is_terminal: bool, winner: int):
        self.state = state
        self.is_terminal = bool(is_terminal)
        self.winner = int(winner)
        self.is_expanded = False
        self.P = np.zeros(9, dtype=np.float32)
        self.N = np.zeros(9, dtype=np.int32)
        self.W = np.zeros(9, dtype=np.float32)
        self.legal = np.zeros(9, dtype=np.float32)
        self.children: Dict[int, _MCTSNode] = {}

    def terminal_value(self) -> float:
        if self.winner == 0:
            return 0.0
        return float(self.winner * int(self.state.current_player))

    def select_action(self, c_puct: float) -> int:
        n_total = float(self.N.sum())
        sqrt_total = float(np.sqrt(n_total + 1e-8))

        best_a = -1
        best_score = -1e18
        for a in range(9):
            if float(self.legal[a]) <= 0.5:
                continue
            n_a = float(self.N[a])
            q = float(self.W[a] / n_a) if n_a > 0 else 0.0
            u = float(c_puct) * float(self.P[a]) * sqrt_total / (1.0 + n_a)
            score = q + u
            if score > best_score:
                best_score = score
                best_a = a
        if best_a < 0:
            legal = np.where(self.legal > 0.5)[0]
            if len(legal) == 0:
                return 0
            return int(legal[0])
        return int(best_a)


class MCTS:
    def __init__(
        self,
        env: AgingTTTEnv,
        model: torch.nn.Module,
        device: torch.device,
        c_puct: float,
        ensemble_k: int = 8,
    ):
        self.device = device
        self.model = model
        self.c_puct = float(c_puct)
        self.ensemble_k = int(ensemble_k)

        self._scratch_env = AgingTTTEnv(
            max_age=env.max_age,
            max_steps=env.max_steps,
            step_penalty=env.step_penalty,
            shaping_gamma=env.shaping_gamma,
            shaping_scale=env.shaping_scale,
            shaping_clip=env.shaping_clip,
        )

    def _step_state(self, state: EnvState, action: int) -> Tuple[EnvState, bool, int]:
        self._scratch_env.load_state(state)
        actor = int(state.current_player)
        _, done, winner = self._scratch_env.step(int(action))

        next_state = EnvState(
            owner=self._scratch_env.owner.copy(),
            age=self._scratch_env.age.copy(),
            current_player=-actor,
            step_count=int(self._scratch_env.step_count),
        )
        return next_state, bool(done), int(winner)

    @torch.no_grad()
    def _expand(self, node: _MCTSNode) -> float:
        if node.is_terminal:
            node.is_expanded = True
            return node.terminal_value()

        st = node.state
        legal_mask = (st.owner.reshape(-1) == 0).astype(np.float32)
        obs = self._scratch_env.encode(
            st.owner,
            st.age,
            int(st.current_player),
            int(st.step_count),
            self._scratch_env.max_steps,
            self._scratch_env.max_age,
        )

        x = obs.unsqueeze(0).to(self.device)
        logits, value = ensemble_forward(self.model, x, k=self.ensemble_k)
        probs = _softmax_masked(logits.squeeze(0), legal_mask)

        node.legal = legal_mask
        node.P = probs
        node.is_expanded = True

        return float(value.squeeze(0).item())

    def search(
        self,
        root_state: EnvState,
        num_sims: int,
        add_dirichlet_noise: bool,
        dirichlet_alpha: float,
        dirichlet_eps: float,
    ) -> _MCTSNode:
        root = _MCTSNode(root_state, is_terminal=False, winner=0)
        _ = self._expand(root)

        if add_dirichlet_noise and float(dirichlet_eps) > 0:
            noise = np.random.dirichlet([float(dirichlet_alpha)] * 9).astype(np.float32)
            noise = noise * root.legal
            s = float(noise.sum())
            if s > 0:
                noise = noise / s
                root.P = (1.0 - float(dirichlet_eps)) * root.P + float(dirichlet_eps) * noise
                root.P = root.P * root.legal
                root.P = root.P / float(root.P.sum() + 1e-8)

        for _ in range(int(num_sims)):
            node = root
            path: List[Tuple[_MCTSNode, int]] = []

            while node.is_expanded and not node.is_terminal:
                a = node.select_action(self.c_puct)
                path.append((node, a))
                child = node.children.get(a)
                if child is None:
                    st2, done2, winner2 = self._step_state(node.state, a)
                    child = _MCTSNode(st2, is_terminal=done2, winner=winner2)
                    node.children[a] = child
                node = child

            if node.is_terminal:
                leaf_v = node.terminal_value()
            else:
                leaf_v = self._expand(node)

            v = float(leaf_v)
            for parent, a in reversed(path):
                parent.N[a] += 1
                parent.W[a] += -v
                v = -v

        return root


class AZAgent:
    def __init__(self, name: str, model: torch.nn.Module, device: torch.device, az: AZConfig):
        self.name = str(name)
        self.model = model.to(device)
        self.device = device
        self.az = az
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(az.lr),
            weight_decay=float(az.weight_decay),
        )
        self.snapshots: List[Dict[str, torch.Tensor]] = []


@dataclass
class LeagueConfig:
    total_epochs: int = 600
    games_per_epoch_per_agent: int = 25
    snapshot_interval: int = 25
    snapshot_max_per_agent: int = 6
    pfsp_alpha: float = 2.0
    pfsp_mix_p: float = 0.80
    p_snapshot_opponent: float = 0.20
    random_start_ply: int = 6
    start_from_pool_p: float = 0.70
    state_pool_size: int = 10_000
    state_pool_min_step: int = 6
    state_pool_store_p: float = 0.20
    video_interval: int = 25
    video_episodes: int = 5
    winrate_pool_interval: int = 25


class AZLeagueTrainer:
    def __init__(self, env: AgingTTTEnv, agents: List[AZAgent], az: AZConfig, league: LeagueConfig, run_dir: str):
        self.env = env
        self.agents = agents
        self.az = az
        self.league_cfg = league
        self.run_dir = str(run_dir)

        n = len(self.agents)
        self.games = np.zeros((n, n), dtype=np.int64)
        self.wins = np.zeros((n, n), dtype=np.int64)
        self.draws = np.zeros((n, n), dtype=np.int64)
        self.ratings = np.ones(n, dtype=np.float32) * 1000.0

        self.replay = ReplayBuffer(capacity=int(self.az.buffer_size))

        self.state_pool: List[EnvState] = []
        if int(self.league_cfg.state_pool_size) > 0:
            self.state_pool = collect_random_states(self.env, num_states=int(self.league_cfg.state_pool_size))

        self.benchmark_pool: List[Tuple[int, Dict[str, torch.Tensor]]] = []
        self._cached_pool_wr = np.ones(len(self.agents), dtype=np.float32) * 0.5

    def winrate(self, i: int, j: int) -> float:
        g = int(self.games[i, j])
        if g <= 0:
            return 0.5
        return float(self.wins[i, j] + 0.5 * self.draws[i, j]) / float(g)

    def maybe_snapshot(self, epoch: int) -> None:
        if int(epoch) % int(self.league_cfg.snapshot_interval) != 0:
            return
        for idx, agent in enumerate(self.agents):
            sd = {k: v.detach().cpu().clone() for k, v in agent.model.state_dict().items()}
            agent.snapshots.append(sd)
            if len(agent.snapshots) > int(self.league_cfg.snapshot_max_per_agent):
                agent.snapshots.pop(0)
            self.benchmark_pool.append((idx, sd))
        if len(self.benchmark_pool) > 32:
            self.benchmark_pool = self.benchmark_pool[-32:]

    def sample_opponent(self, i: int) -> Tuple[str, int, Optional[int]]:
        n = len(self.agents)
        if random.random() < float(self.league_cfg.p_snapshot_opponent):
            candidates = [j for j in range(n) if j != i and self.agents[j].snapshots]
            if candidates:
                j = random.choice(candidates)
                snap_idx = random.randrange(len(self.agents[j].snapshots))
                return "snapshot", int(j), int(snap_idx)

        js = [j for j in range(n) if j != i]
        winrates = np.array([self.winrate(i, j) for j in js], dtype=np.float32)
        difficulty = 1.0 - np.abs(winrates - 0.5)
        weights = difficulty ** float(self.league_cfg.pfsp_alpha)
        if float(weights.sum()) > 0:
            weights = weights / float(weights.sum())
        else:
            weights = np.ones_like(weights) / float(len(weights))

        if random.random() < float(self.league_cfg.pfsp_mix_p):
            j = int(np.random.choice(js, p=weights))
        else:
            j = int(random.choice(js))
        return "current", j, None

    def _temperature_for_ply(self, ply: int) -> float:
        m = int(self.az.temp_moves)
        if m <= 1:
            return float(self.az.temp_final)
        if ply >= m:
            return float(self.az.temp_final)
        t = float(ply) / float(m - 1)
        return float(self.az.temp_init + t * (self.az.temp_final - self.az.temp_init))

    def _update_elo(self, idx_x: int, idx_o: int, winner: int, k: float = 16.0) -> None:
        rx = float(self.ratings[idx_x])
        ro = float(self.ratings[idx_o])
        ex = 1.0 / (1.0 + 10.0 ** ((ro - rx) / 400.0))
        eo = 1.0 - ex
        if winner == 1:
            sx, so = 1.0, 0.0
        elif winner == -1:
            sx, so = 0.0, 1.0
        else:
            sx, so = 0.5, 0.5
        self.ratings[idx_x] = rx + float(k) * (sx - ex)
        self.ratings[idx_o] = ro + float(k) * (so - eo)

    def play_episode(
        self,
        learner_idx: int,
        opp_kind: str,
        opp_idx: int,
        snap_idx: Optional[int],
    ) -> Tuple[int, int]:
        swap_roles = random.random() < 0.5
        idx_x = int(opp_idx if swap_roles else learner_idx)
        idx_o = int(learner_idx if swap_roles else opp_idx)

        start_player = 1 if random.random() < 0.5 else -1
        self.env.reset(start_player=start_player)

        if self.state_pool and random.random() < float(self.league_cfg.start_from_pool_p):
            for _ in range(50):
                st = random.choice(self.state_pool)
                if int(st.step_count) >= int(self.league_cfg.state_pool_min_step):
                    self.env.load_state(st)
                    break

        episode_start_step = int(self.env.step_count)

        ply = 0
        for _ in range(random.randint(0, int(self.league_cfg.random_start_ply))):
            mask01 = self.env.legal_mask(self.env.current_player)
            legal = np.where(mask01 > 0.5)[0]
            a = int(random.choice(legal))
            _, done, winner = self.env.step(a)
            if done:
                return int(winner), int(self.env.step_count - episode_start_step)
            ply += 1

        saved_state = None
        if opp_kind == "snapshot" and opp_idx != learner_idx and self.agents[opp_idx].snapshots:
            saved_state = {k: v.clone() for k, v in self.agents[opp_idx].model.state_dict().items()}
            self.agents[opp_idx].model.load_state_dict(self.agents[opp_idx].snapshots[int(snap_idx)])

        examples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        done, winner = False, 0
        while not done:
            player = int(self.env.current_player)
            acting_idx = idx_x if player == 1 else idx_o
            acting_agent = self.agents[acting_idx]

            obs = self.env.observe(player)
            mask01 = self.env.legal_mask(player)

            is_snapshot_actor = bool(opp_kind == "snapshot" and acting_idx == int(opp_idx))
            add_noise = (
                (not is_snapshot_actor)
                and float(self.az.dirichlet_eps) > 0
                and ply < int(self.az.dirichlet_moves)
            )

            mcts = MCTS(
                self.env,
                acting_agent.model,
                acting_agent.device,
                c_puct=float(self.az.c_puct),
                ensemble_k=int(self.az.symmetry_ensemble_k),
            )
            root = mcts.search(
                root_state=self.env.clone_state(),
                num_sims=int(self.az.train_sims),
                add_dirichlet_noise=add_noise,
                dirichlet_alpha=float(self.az.dirichlet_alpha),
                dirichlet_eps=float(self.az.dirichlet_eps),
            )

            pi_target = _visits_to_pi(root.N)
            if not is_snapshot_actor:
                examples.append((obs.numpy().astype(np.float32, copy=False), mask01.copy(), pi_target, player))

            temp = 0.0 if is_snapshot_actor else self._temperature_for_ply(ply)
            pi_select = _visits_to_sample_dist(root.N, temperature=float(temp))

            legal = np.where(mask01 > 0.5)[0]
            if len(legal) == 1:
                a = int(legal[0])
            else:
                a = int(np.random.choice(np.arange(9), p=pi_select))

            _, done, winner = self.env.step(a)

            if (
                not done
                and int(self.league_cfg.state_pool_size) > 0
                and random.random() < float(self.league_cfg.state_pool_store_p)
                and int(self.env.step_count) >= int(self.league_cfg.state_pool_min_step)
            ):
                self.state_pool.append(canonicalize_state(self.env.clone_state()))
                if len(self.state_pool) > int(self.league_cfg.state_pool_size):
                    self.state_pool.pop(0)

            ply += 1

        if saved_state is not None:
            self.agents[opp_idx].model.load_state_dict(saved_state)

        if examples:
            self.replay.add_game(examples, winner=int(winner))

        if opp_kind == "current":
            self.games[idx_x, idx_o] += 1
            self.games[idx_o, idx_x] += 1
            if winner == 1:
                self.wins[idx_x, idx_o] += 1
            elif winner == -1:
                self.wins[idx_o, idx_x] += 1
            else:
                self.draws[idx_x, idx_o] += 1
                self.draws[idx_o, idx_x] += 1
            self._update_elo(idx_x, idx_o, winner=int(winner))

        return int(winner), int(self.env.step_count - episode_start_step)

    def _train_one(self, agent: AZAgent) -> Dict[str, float]:
        if int(self.replay.size) < int(self.az.min_buffer_before_train):
            return {"policy_loss": 0.0, "value_loss": 0.0, "total_loss": 0.0}

        agent.model.train()
        policy_losses: List[float] = []
        value_losses: List[float] = []
        total_losses: List[float] = []

        for _ in range(int(self.az.train_steps_per_epoch_per_agent)):
            obs, legal, pi, z = self.replay.sample(int(self.az.batch_size))
            obs_t = torch.from_numpy(obs).to(agent.device)
            legal_t = torch.from_numpy(legal).to(agent.device)
            pi_t = torch.from_numpy(pi).to(agent.device)
            z_t = torch.from_numpy(z).to(agent.device)

            # --- symmetry augmentation (cheap, keeps quality) ---
            if random.random() < float(self.az.symmetry_aug_p):
                k = random.randrange(8)
                obs_t = apply_symmetry_tensor(obs_t, k)

                inv = torch.as_tensor(INV_ACTION_PERM[k], device=agent.device, dtype=torch.long)
                legal_t = legal_t.index_select(1, inv)
                pi_t = pi_t.index_select(1, inv)

            # --- 1x forward (no 8x ensemble) ---
            logits, v = agent.model(obs_t)
            logits = _masked_logits(logits, legal_t)
            logp = F.log_softmax(logits, dim=-1)

            policy_loss = -(pi_t * logp).sum(dim=-1).mean()
            value_loss = F.mse_loss(v, z_t)
            loss = policy_loss + value_loss

            agent.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.model.parameters(), float(self.az.max_grad_norm))
            agent.opt.step()

            policy_losses.append(float(policy_loss.item()))
            value_losses.append(float(value_loss.item()))
            total_losses.append(float(loss.item()))

        agent.model.eval()
        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "total_loss": float(np.mean(total_losses)) if total_losses else 0.0,
        }

    def winrate_vs_pool(self, agent_idx: int, games: int = 10) -> float:
        if not self.benchmark_pool:
            return 0.5
        picks = random.sample(self.benchmark_pool, k=min(2, len(self.benchmark_pool)))

        w = d = 0
        total = 0
        for opp_idx, snap_sd in picks:
            if opp_idx == agent_idx:
                continue

            saved_state = {k: v.clone() for k, v in self.agents[opp_idx].model.state_dict().items()}
            self.agents[opp_idx].model.load_state_dict(snap_sd)

            for g in range(int(games)):
                sp = 1 if (g % 2 == 0) else -1
                if g % 2 == 0:
                    winner = play_match_mcts(
                        env=self.env,
                        agent_x=self.agents[agent_idx],
                        agent_o=self.agents[opp_idx],
                        start_player=sp,
                        sims=int(self.az.train_sims),
                        c_puct=float(self.az.c_puct),
                        temperature=0.0,
                        ensemble_k=int(self.az.symmetry_ensemble_k),
                    )
                    if winner == 1:
                        w += 1
                    elif winner == 0:
                        d += 1
                else:
                    winner = play_match_mcts(
                        env=self.env,
                        agent_x=self.agents[opp_idx],
                        agent_o=self.agents[agent_idx],
                        start_player=sp,
                        sims=int(self.az.train_sims),
                        c_puct=float(self.az.c_puct),
                        temperature=0.0,
                        ensemble_k=int(self.az.symmetry_ensemble_k),
                    )
                    if winner == -1:
                        w += 1
                    elif winner == 0:
                        d += 1
                total += 1

            self.agents[opp_idx].model.load_state_dict(saved_state)

        if total <= 0:
            return 0.5
        return float(w + 0.5 * d) / float(total)

    def _record_match(self, epoch: int, idx_x: int, idx_o: int, game_id: int) -> None:
        vid_dir = os.path.join(self.run_dir, "videos", f"epoch_{epoch:04d}_top_a{idx_x}_vs_a{idx_o}_g{game_id:02d}")
        os.makedirs(vid_dir, exist_ok=True)

        start_player = 1 if (game_id % 2 == 0) else -1
        self.env.reset(start_player=start_player)

        # --- add diversity so videos aren't always the same ---
        if self.state_pool and random.random() < float(self.league_cfg.start_from_pool_p):
            for _ in range(50):
                st = random.choice(self.state_pool)
                if int(st.step_count) >= int(self.league_cfg.state_pool_min_step):
                    self.env.load_state(st)
                    break

        ply = 0
        for _ in range(random.randint(0, int(self.league_cfg.random_start_ply))):
            mask01 = self.env.legal_mask(self.env.current_player)
            legal = np.where(mask01 > 0.5)[0]
            a = int(random.choice(legal))
            _, done, winner = self.env.step(a)
            ply += 1
            if done:
                return
        # --- end diversity ---

        frame_id = 0
        render_board_png(
            self.env.owner,
            self.env.age,
            os.path.join(vid_dir, f"{frame_id:04d}.png"),
            title=f"start to_move={'X' if self.env.current_player==1 else 'O'}",
        )
        frame_id += 1

        done, winner = False, 0
        while not done:
            p = int(self.env.current_player)
            agent = self.agents[idx_x] if p == 1 else self.agents[idx_o]
            a = mcts_action(
                env=self.env,
                agent=agent,
                sims=int(self.az.eval_sims),
                c_puct=float(self.az.c_puct),
                temperature=0.0,
                ensemble_k=int(self.az.symmetry_ensemble_k),
            )
            _, done, winner = self.env.step(a)
            ply += 1

            render_board_png(
                self.env.owner,
                self.env.age,
                os.path.join(vid_dir, f"{frame_id:04d}.png"),
                title=f"ply={ply} to_move={'X' if self.env.current_player==1 else 'O'} winner={winner}",
            )
            frame_id += 1

    def dump_videos(self, epoch: int) -> None:
        video_interval = int(self.league_cfg.video_interval)
        if video_interval <= 0 or int(epoch) % video_interval != 0:
            return
        k = int(self.league_cfg.video_episodes)
        if k <= 0 or len(self.agents) < 2:
            return

        top = list(np.argsort(-self.ratings))
        a = int(top[0])
        b = int(top[1])

        for g in range(k):
            if g % 2 == 0:
                idx_x, idx_o = a, b
            else:
                idx_x, idx_o = b, a
            self._record_match(epoch=int(epoch), idx_x=idx_x, idx_o=idx_o, game_id=int(g))

    def run_epoch(self, epoch: int) -> Dict[str, Dict[str, float]]:
        n = len(self.agents)
        game_lens: Dict[str, List[int]] = {a.name: [] for a in self.agents}

        for i in range(n):
            for _ in range(int(self.league_cfg.games_per_epoch_per_agent)):
                kind, j, snap_idx = self.sample_opponent(i)
                _, gl = self.play_episode(i, kind, j, snap_idx)
                game_lens[self.agents[i].name].append(int(gl))

        self.maybe_snapshot(int(epoch))

        metrics: Dict[str, Dict[str, float]] = {}
        for idx, agent in enumerate(self.agents):
            m = self._train_one(agent)
            avg_len = float(np.mean(game_lens[agent.name])) if game_lens[agent.name] else 0.0

            if (
                int(self.league_cfg.winrate_pool_interval) > 0
                and int(epoch) % int(self.league_cfg.winrate_pool_interval) == 0
            ):
                self._cached_pool_wr[idx] = float(self.winrate_vs_pool(idx))

            metrics[agent.name] = {
                "games_generated": float(self.league_cfg.games_per_epoch_per_agent),
                "buffer_size": float(self.replay.size),
                "policy_loss": float(m["policy_loss"]),
                "value_loss": float(m["value_loss"]),
                "total_loss": float(m["total_loss"]),
                "avg_game_len": float(avg_len),
                "winrate_vs_pool": float(self._cached_pool_wr[idx]),
            }

        self.dump_videos(int(epoch))
        return metrics


@torch.no_grad()
def greedy_action(agent: AZAgent, obs: torch.Tensor, legal_mask: np.ndarray) -> int:
    x = obs.unsqueeze(0).to(agent.device)
    mask_t = torch.from_numpy(legal_mask).float().unsqueeze(0).to(agent.device)
    logits, _ = ensemble_forward(agent.model, x, k=int(agent.az.symmetry_ensemble_k))
    logits = _masked_logits(logits, mask_t)
    probs = F.softmax(logits, dim=-1)
    return int(torch.argmax(probs, dim=-1).item())


def mcts_action(
    env: AgingTTTEnv,
    agent: AZAgent,
    sims: int,
    c_puct: float,
    temperature: float,
    ensemble_k: int = 8,
) -> int:
    mcts = MCTS(env, agent.model, agent.device, c_puct=float(c_puct), ensemble_k=int(ensemble_k))
    root = mcts.search(
        root_state=env.clone_state(),
        num_sims=int(sims),
        add_dirichlet_noise=False,
        dirichlet_alpha=0.0,
        dirichlet_eps=0.0,
    )

    mask01 = env.legal_mask(env.current_player)
    legal = np.where(mask01 > 0.5)[0]
    if len(legal) == 1:
        return int(legal[0])

    pi = _visits_to_sample_dist(root.N, temperature=float(temperature))
    pi = pi * mask01
    s = float(pi.sum())
    if s <= 0:
        pi = mask01 / float(mask01.sum() + 1e-8)
    else:
        pi = pi / s

    return int(np.random.choice(np.arange(9), p=pi))


def play_match_mcts(
    env: AgingTTTEnv,
    agent_x: AZAgent,
    agent_o: AZAgent,
    start_player: int,
    sims: int,
    c_puct: float,
    temperature: float = 0.0,
    ensemble_k: int = 8,
) -> int:
    env.reset(start_player=int(start_player))
    done, winner = False, 0
    while not done:
        p = int(env.current_player)
        agent = agent_x if p == 1 else agent_o
        a = mcts_action(
            env,
            agent,
            sims=int(sims),
            c_puct=float(c_puct),
            temperature=float(temperature),
            ensemble_k=int(ensemble_k),
        )
        _, done, winner = env.step(a)
    return int(winner)


def run_tournament_mcts(
    env: AgingTTTEnv,
    agents: List[AZAgent],
    games_per_pair: int,
    sims: int,
    c_puct: float,
    temperature: float = 0.0,
    ensemble_k: int = 8,
) -> Dict[Tuple[int, int], Tuple[int, int, int]]:
    n = len(agents)
    results: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            wi = wj = d = 0
            for g in range(int(games_per_pair)):
                sp = 1 if (g % 4 < 2) else -1
                if g % 2 == 0:
                    w = play_match_mcts(
                        env,
                        agents[i],
                        agents[j],
                        start_player=sp,
                        sims=int(sims),
                        c_puct=float(c_puct),
                        temperature=float(temperature),
                        ensemble_k=int(ensemble_k),
                    )
                    if w == 1:
                        wi += 1
                    elif w == -1:
                        wj += 1
                    else:
                        d += 1
                else:
                    w = play_match_mcts(
                        env,
                        agents[j],
                        agents[i],
                        start_player=sp,
                        sims=int(sims),
                        c_puct=float(c_puct),
                        temperature=float(temperature),
                        ensemble_k=int(ensemble_k),
                    )
                    if w == 1:
                        wj += 1
                    elif w == -1:
                        wi += 1
                    else:
                        d += 1
            results[(i, j)] = (int(wi), int(wj), int(d))
    return results


# ---------------- Optional: solver probe (same as PPO repo) ----------------


def _apply_end_of_turn_aging_inplace(
    owner: np.ndarray, age: np.ndarray, player: int, placed_r: int, placed_c: int, max_age: int
) -> None:
    mask = owner == player
    age[mask] += 1
    age[placed_r, placed_c] = 0
    vanish = (owner == player) & (age >= max_age)
    owner[vanish] = 0
    age[vanish] = 0


def _check_win(owner: np.ndarray, player: int) -> bool:
    for line in LINES:
        if all(int(owner[r, c]) == player for r, c in line):
            return True
    return False


def _canonical_key(owner: np.ndarray, age: np.ndarray, player: int, step_count: int):
    best = None
    for k in range(8):
        o_t = apply_symmetry_np(owner, k)
        a_t = apply_symmetry_np(age, k)
        flat = tuple(o_t.reshape(-1).tolist() + a_t.reshape(-1).tolist())
        if best is None or flat < best:
            best = flat
    return (best, int(player), int(step_count))


class AgingSolver:
    def __init__(self, max_age: int = 3, max_steps: int = 50):
        self.max_age = int(max_age)
        self.max_steps = int(max_steps)
        self._memo: Dict[Tuple, Tuple[int, Tuple[int, ...]]] = {}

    def solve(self, owner: np.ndarray, age: np.ndarray, player: int, step_count: int) -> Tuple[int, Tuple[int, ...]]:
        key = _canonical_key(owner, age, player, step_count)
        if key in self._memo:
            return self._memo[key]

        legal = np.where(owner.reshape(-1) == 0)[0].tolist()

        best_val = -2
        best_actions: List[int] = []

        for a in legal:
            r, c = a // 3, a % 3
            o_next = owner.copy()
            a_next = age.copy()
            o_next[r, c] = player
            a_next[r, c] = 0
            _apply_end_of_turn_aging_inplace(o_next, a_next, player, r, c, self.max_age)
            step2 = step_count + 1

            if _check_win(o_next, player):
                val = 1
            elif step2 >= self.max_steps:
                val = 0
            else:
                child_val, _ = self.solve(o_next, a_next, -player, step2)
                val = -child_val

            if val > best_val:
                best_val = val
                best_actions = [a]
                if best_val == 1:
                    break
            elif val == best_val:
                best_actions.append(a)

        out = (int(best_val), tuple(best_actions))
        self._memo[key] = out
        return out


def collect_random_states(env: AgingTTTEnv, num_states: int = 500) -> List[EnvState]:
    states: List[EnvState] = []
    while len(states) < int(num_states):
        env.reset(start_player=1 if np.random.rand() < 0.5 else -1)
        done = False
        while not done and len(states) < int(num_states):
            states.append(canonicalize_state(env.clone_state()))
            mask01 = env.legal_mask(env.current_player)
            legal = np.where(mask01 > 0.5)[0]
            a = int(np.random.choice(legal))
            _, done, _ = env.step(a)
    return states


def probe_optimal_moves(env: AgingTTTEnv, agents: Sequence[AZAgent], num_states: int = 500) -> Dict[str, float]:
    solver = AgingSolver(max_age=env.max_age, max_steps=env.max_steps)
    states = collect_random_states(env, num_states=num_states)

    counts = {a.name: 0 for a in agents}
    hits = {a.name: 0 for a in agents}

    for st in states:
        owner, age, player, step_count = st.owner, st.age, st.current_player, st.step_count
        _, optimal_actions = solver.solve(owner, age, player, step_count)
        if not optimal_actions:
            continue

        legal_mask = (owner.reshape(-1) == 0).astype(np.float32)
        obs = env.encode(owner, age, player, step_count, env.max_steps, env.max_age)

        for a in agents:
            act = greedy_action(a, obs, legal_mask)
            counts[a.name] += 1
            if act in optimal_actions:
                hits[a.name] += 1

    return {name: (hits[name] / counts[name] if counts[name] else 0.0) for name in counts}
