from __future__ import annotations

import os
import random
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ppo.game import AgingTTTEnv, EnvState, LINES, apply_symmetry_np, ensemble_forward
from ppo.utils import render_board_png


# ---------------- PPO core ----------------


@dataclass
class PPOConfig:
    gamma: float = 0.99
    lam: float = 0.95
    clip_eps: float = 0.2
    vf_clip: float = 0.2
    lr: float = 3e-4
    batch_size: int = 256
    update_epochs: int = 4
    value_coef: float = 0.5
    entropy_coef: float = 0.02
    max_grad_norm: float = 1.0


class RolloutBuffer:
    def __init__(self):
        self.obs: List[torch.Tensor] = []
        self.actions: List[int] = []
        self.logprobs: List[float] = []
        self.values: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.masks: List[np.ndarray] = []

    def add(
        self,
        obs: torch.Tensor,
        action: int,
        logprob: float,
        value: float,
        reward: float,
        done: bool,
        legal_mask: np.ndarray,
    ):
        self.obs.append(obs)
        self.actions.append(int(action))
        self.logprobs.append(float(logprob))
        self.values.append(float(value))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.masks.append(legal_mask.astype(np.float32))

    def clear(self):
        self.__init__()

    def size(self) -> int:
        return len(self.actions)


def _masked_logits(logits: torch.Tensor, mask01: torch.Tensor) -> torch.Tensor:
    neg_inf = torch.tensor(-1e9, device=logits.device, dtype=logits.dtype)
    return torch.where(mask01 > 0.5, logits, neg_inf)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    lastgaelam = 0.0
    next_value = 0.0
    for t in reversed(range(T)):
        nonterminal = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        lastgaelam = delta + gamma * lam * nonterminal * lastgaelam
        adv[t] = lastgaelam
        next_value = values[t]
    ret = adv + values
    return adv, ret


class PPOAgent:
    def __init__(self, name: str, model: torch.nn.Module, device: torch.device, ppo: PPOConfig):
        self.name = name
        self.model = model.to(device)
        self.device = device
        self.opt = torch.optim.Adam(self.model.parameters(), lr=ppo.lr)
        self.rollout = RolloutBuffer()
        self.snapshots: List[Dict[str, torch.Tensor]] = []

    def act(
        self,
        obs: torch.Tensor,
        legal_mask: np.ndarray,
        explore: bool,
        ply_in_episode: int,
        dirichlet_alpha: float,
        dirichlet_eps: float,
        dirichlet_moves: int,
    ) -> Tuple[int, float, float, float]:
        x = obs.unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(legal_mask).float().unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, value = ensemble_forward(self.model, x)
            logits = _masked_logits(logits, mask_t)
            probs = F.softmax(logits, dim=-1)

            base_dist = torch.distributions.Categorical(probs=probs)

            if explore and ply_in_episode < dirichlet_moves and dirichlet_eps > 0:
                noise = np.random.dirichlet([dirichlet_alpha] * 9).astype(np.float32)

                # IMPORTANT: zero-out illegal moves in noise, then renormalize
                noise = noise * legal_mask.astype(np.float32)
                s = float(noise.sum())
                if s > 0:
                    noise = noise / s
                    noise_t = torch.from_numpy(noise).to(self.device).unsqueeze(0)

                    noisy_probs = (1.0 - dirichlet_eps) * probs + dirichlet_eps * noise_t
                    noisy_probs = noisy_probs / noisy_probs.sum(dim=-1, keepdim=True)
                    dist = torch.distributions.Categorical(probs=noisy_probs)
                else:
                    dist = base_dist
            else:
                dist = base_dist

            action_t = dist.sample() if explore else torch.argmax(probs, dim=-1)
            logprob = dist.log_prob(action_t)
            entropy = base_dist.entropy()

        return int(action_t.item()), float(logprob.item()), float(value.item()), float(entropy.item())

    def update(self, ppo: PPOConfig) -> Dict[str, float]:
        if self.rollout.size() == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_frac": 0.0,
            }

        obs = torch.stack(self.rollout.obs).to(self.device)
        actions = torch.tensor(self.rollout.actions, device=self.device)
        logp_old = torch.tensor(self.rollout.logprobs, device=self.device)
        values_old = np.array(self.rollout.values, dtype=np.float32)
        rewards = np.array(self.rollout.rewards, dtype=np.float32)
        dones = np.array(self.rollout.dones, dtype=bool)
        masks = torch.from_numpy(np.stack(self.rollout.masks, axis=0)).float().to(self.device)
        values_old_t = torch.tensor(values_old, device=self.device)

        # Rollouts store only the learner's plies; between two stored timesteps there are
        # two environment plies (learner move + opponent move), so discount accordingly.
        gamma_eff = float(ppo.gamma) ** 2
        lam_eff = float(ppo.lam) ** 2
        adv, ret = compute_gae(rewards, values_old, dones, gamma_eff, lam_eff)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        adv_t = torch.tensor(adv, device=self.device)
        ret_t = torch.tensor(ret, device=self.device)

        T = obs.size(0)
        idx = np.arange(T)

        policy_losses, value_losses, entropies, kls, clip_fracs = [], [], [], [], []

        for _ in range(ppo.update_epochs):
            np.random.shuffle(idx)
            for start in range(0, T, ppo.batch_size):
                mb = idx[start : start + ppo.batch_size]
                mb_obs = obs[mb]
                mb_actions = actions[mb]
                mb_adv = adv_t[mb]
                mb_ret = ret_t[mb]
                mb_logp_old = logp_old[mb]
                mb_masks = masks[mb]

                logits, values = ensemble_forward(self.model, mb_obs)
                logits = _masked_logits(logits, mb_masks)
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs=probs)
                logp = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                ratio = torch.exp(logp - mb_logp_old)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - ppo.clip_eps, 1 + ppo.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                if ppo.vf_clip > 0:
                    v_old = values_old_t[mb]
                    v_clip = v_old + (values - v_old).clamp(-ppo.vf_clip, ppo.vf_clip)
                    vf1 = (values - mb_ret).pow(2)
                    vf2 = (v_clip - mb_ret).pow(2)
                    value_loss = 0.5 * torch.max(vf1, vf2).mean()
                else:
                    value_loss = 0.5 * (values - mb_ret).pow(2).mean()

                loss = policy_loss + ppo.value_coef * value_loss - ppo.entropy_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), ppo.max_grad_norm)
                self.opt.step()

                approx_kl = (mb_logp_old - logp).mean().item()
                clip_frac = (torch.abs(ratio - 1.0) > ppo.clip_eps).float().mean().item()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.item())
                kls.append(approx_kl)
                clip_fracs.append(clip_frac)

        self.rollout.clear()

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(kls)),
            "clip_frac": float(np.mean(clip_fracs)),
        }


# ---------------- League trainer ----------------


@dataclass
class LeagueConfig:
    total_epochs: int = 400
    target_steps_per_epoch_per_agent: int = 10_000
    episodes_per_epoch_per_agent: int = 0  # fallback if target_steps <= 0
    snapshot_interval: int = 25
    snapshot_max_per_agent: int = 6
    pfsp_alpha: float = 2.0
    pfsp_mix_p: float = 0.70
    hard_mix_p: float = 0.20
    easy_mix_p: float = 0.10
    p_snapshot_opponent: float = 0.30
    dirichlet_alpha: float = 0.30
    dirichlet_eps: float = 0.25
    dirichlet_moves: int = 4
    random_start_ply: int = 2
    start_from_pool_p: float = 0.30
    state_pool_size: int = 5000
    state_pool_min_step: int = 6
    state_pool_store_p: float = 0.02
    video_interval: int = 50
    video_episodes: int = 1
    entropy_schedule: Optional[Dict[str, float]] = None


class LeagueTrainer:
    def __init__(self, env: AgingTTTEnv, agents: List[PPOAgent], ppo_cfg: PPOConfig, league_cfg: LeagueConfig, run_dir: str):
        self.env = env
        self.agents = agents
        self.ppo_cfg = ppo_cfg
        self.league_cfg = league_cfg
        self.run_dir = run_dir

        n = len(agents)
        self.games = np.zeros((n, n), dtype=np.int64)
        self.wins = np.zeros((n, n), dtype=np.int64)
        self.draws = np.zeros((n, n), dtype=np.int64)
        self.state_pool: List[EnvState] = []
        if int(self.league_cfg.state_pool_size) > 0:
            self.state_pool = collect_random_states(self.env, num_states=int(self.league_cfg.state_pool_size))

    def winrate(self, i: int, j: int) -> float:
        g = self.games[i, j]
        if g == 0:
            return 0.5
        return float(self.wins[i, j] + 0.5 * self.draws[i, j]) / float(g)

    def _entropy_coef_for_epoch(self, epoch: int) -> float:
        sched = self.league_cfg.entropy_schedule or {"period": 200, "min_coef": 0.01, "max_coef": 0.04}
        period = int(sched.get("period", 0))
        if period <= 0:
            return self.ppo_cfg.entropy_coef
        min_c = float(sched.get("min_coef", self.ppo_cfg.entropy_coef))
        max_c = float(sched.get("max_coef", self.ppo_cfg.entropy_coef))
        t = ((epoch - 1) % period) / float(period)
        if t < 0.5:
            coef = min_c + (max_c - min_c) * (t / 0.5)
        else:
            coef = max_c - (max_c - min_c) * ((t - 0.5) / 0.5)
        return float(coef)

    def maybe_snapshot(self, epoch: int) -> None:
        if epoch % self.league_cfg.snapshot_interval != 0:
            return
        for agent in self.agents:
            sd = {k: v.detach().cpu().clone() for k, v in agent.model.state_dict().items()}
            agent.snapshots.append(sd)
            if len(agent.snapshots) > self.league_cfg.snapshot_max_per_agent:
                agent.snapshots.pop(0)

    def sample_opponent(self, i: int) -> Tuple[str, int, Optional[int]]:
        n = len(self.agents)
        if random.random() < self.league_cfg.p_snapshot_opponent:
            candidates = [j for j in range(n) if j != i and self.agents[j].snapshots]
            if candidates:
                j = random.choice(candidates)
                snap_idx = random.randrange(len(self.agents[j].snapshots))
                return "snapshot", j, snap_idx

        js = [j for j in range(n) if j != i]
        winrates = np.array([self.winrate(i, j) for j in js], dtype=np.float32)

        difficulty = 1.0 - np.abs(winrates - 0.5)
        pfsp_weights = difficulty ** self.league_cfg.pfsp_alpha
        if pfsp_weights.sum() > 0:
            pfsp_weights = pfsp_weights / pfsp_weights.sum()
        else:
            pfsp_weights = np.ones_like(pfsp_weights) / len(pfsp_weights)

        pfsp_p = float(self.league_cfg.pfsp_mix_p)
        hard_p = float(self.league_cfg.hard_mix_p)
        easy_p = float(self.league_cfg.easy_mix_p)
        total = pfsp_p + hard_p + easy_p
        if total <= 0:
            pfsp_p, hard_p, easy_p, total = 1.0, 0.0, 0.0, 1.0
        pfsp_p, hard_p, easy_p = pfsp_p / total, hard_p / total, easy_p / total

        r = random.random()
        if r < pfsp_p:
            j = int(np.random.choice(js, p=pfsp_weights))
        elif r < pfsp_p + hard_p:
            min_wr = float(winrates.min())
            hard_js = [js[k] for k, wr in enumerate(winrates) if float(wr) == min_wr]
            j = int(random.choice(hard_js))
        else:
            max_wr = float(winrates.max())
            easy_js = [js[k] for k, wr in enumerate(winrates) if float(wr) == max_wr]
            j = int(random.choice(easy_js))

        return "current", j, None

    def play_episode(
        self,
        learner_idx: int,
        opp_kind: str,
        opp_idx: int,
        snap_idx: Optional[int],
        epoch: int,
        record_video: bool = False,
        video_id: int = 0,
    ) -> int:
        # Randomize roles so learner plays both X and O.
        swap_roles = random.random() < 0.5
        idx_x = opp_idx if swap_roles else learner_idx
        idx_o = learner_idx if swap_roles else opp_idx
        learner_symbol = 1 if learner_idx == idx_x else -1
        learner_agent = self.agents[learner_idx]

        start_player = 1 if random.random() < 0.5 else -1
        self.env.reset(start_player=start_player)

        if self.state_pool and random.random() < self.league_cfg.start_from_pool_p:
            # pick a state that is "deep enough" (aging phase)
            for _ in range(50):  # try a few times to get a deep state
                st = random.choice(self.state_pool)
                if int(st.step_count) >= self.league_cfg.state_pool_min_step:
                    self.env.load_state(st)
                    break

        ply = 0
        # Random start plies (no storage).
        for _ in range(random.randint(0, self.league_cfg.random_start_ply)):
            mask01 = self.env.legal_mask(self.env.current_player)
            legal = np.where(mask01 > 0.5)[0]
            a = int(random.choice(legal))
            _, done, winner = self.env.step(a)
            if done:
                return winner
            ply += 1

        last_learner_buf_idx: Optional[int] = None

        vid_dir, frame_id = None, 0
        if record_video:
            vid_dir = os.path.join(
                self.run_dir,
                "videos",
                f"epoch_{epoch:04d}_a{learner_idx}_v{int(video_id):02d}_vs_{opp_kind}{opp_idx}",
            )
            os.makedirs(vid_dir, exist_ok=True)
            render_board_png(
                self.env.owner,
                self.env.age,
                os.path.join(vid_dir, f"{frame_id:04d}.png"),
                title=f"start ply={ply} to_move={'X' if self.env.current_player==1 else 'O'}",
            )
            frame_id += 1

        # Snapshot opponent uses frozen weights and does NOT learn from this episode.
        saved_state = None
        if opp_kind == "snapshot" and opp_idx != learner_idx and self.agents[opp_idx].snapshots:
            saved_state = {
                k: v.clone()
                for k, v in self.agents[opp_idx].model.state_dict().items()
            }
            self.agents[opp_idx].model.load_state_dict(
                self.agents[opp_idx].snapshots[int(snap_idx)]
            )

        done, winner = False, 0
        while not done:
            player = int(self.env.current_player)
            acting_idx = idx_x if player == 1 else idx_o
            acting_agent = self.agents[acting_idx]

            obs = self.env.observe(player)
            mask01 = self.env.legal_mask(player)

            is_learner = (acting_idx == learner_idx)

            a, logp, v, _ = acting_agent.act(
                obs=obs,
                legal_mask=mask01,
                explore=is_learner,  # ONLY learner samples; opponent is greedy
                ply_in_episode=ply,
                dirichlet_alpha=self.league_cfg.dirichlet_alpha,
                dirichlet_eps=self.league_cfg.dirichlet_eps if is_learner else 0.0,
                dirichlet_moves=self.league_cfg.dirichlet_moves if is_learner else 0,
            )

            rew, done, winner = self.env.step(a)

            # Add opponent-ply reward to learner's last stored transition (zero-sum), discounted by 1 ply.
            if acting_idx != learner_idx and last_learner_buf_idx is not None:
                learner_agent.rollout.rewards[last_learner_buf_idx] += float(self.ppo_cfg.gamma) * (-float(rew))

            if (
                not done
                and int(self.league_cfg.state_pool_size) > 0
                and random.random() < float(self.league_cfg.state_pool_store_p)
                and int(self.env.step_count) >= int(self.league_cfg.state_pool_min_step)
            ):
                self.state_pool.append(self.env.clone_state())
                if len(self.state_pool) > int(self.league_cfg.state_pool_size):
                    self.state_pool.pop(0)

            # If the episode terminates on the opponent's ply, the learner's last stored
            # transition must be marked terminal in the learner-only rollout.
            if done and acting_idx != learner_idx and last_learner_buf_idx is not None:
                learner_agent.rollout.dones[last_learner_buf_idx] = True

            # Store rollout ONLY for the learner.
            if acting_idx == learner_idx:
                learner_agent.rollout.add(obs, a, logp, v, rew, done, mask01)
                last_learner_buf_idx = learner_agent.rollout.size() - 1

            ply += 1
            if vid_dir is not None:
                render_board_png(
                    self.env.owner,
                    self.env.age,
                    os.path.join(vid_dir, f"{frame_id:04d}.png"),
                    title=f"ply={ply} to_move={'X' if self.env.current_player==1 else 'O'} winner={winner}",
                )
                frame_id += 1

        if saved_state is not None:
            self.agents[opp_idx].model.load_state_dict(saved_state)

        # Terminal reward goes only to learner's last action.
        if winner != 0 and last_learner_buf_idx is not None:
            if winner == learner_symbol:
                learner_agent.rollout.rewards[last_learner_buf_idx] += 1.0
            else:
                learner_agent.rollout.rewards[last_learner_buf_idx] -= 1.0

        # League stats for current-vs-current (including draws).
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

        return winner

    def run_epoch(self, epoch: int) -> Dict[str, Dict[str, float]]:
        n = len(self.agents)
        for i in range(n):
            video_interval = int(self.league_cfg.video_interval)
            video_budget = 0
            if video_interval > 0 and epoch % video_interval == 0 and i == 0:
                video_budget = max(0, int(self.league_cfg.video_episodes))
            video_id = 0

            target_steps = int(self.league_cfg.target_steps_per_epoch_per_agent)
            if target_steps > 0:
                while self.agents[i].rollout.size() < target_steps:
                    kind, j, snap_idx = self.sample_opponent(i)
                    record_video = video_budget > 0
                    self.play_episode(
                        i,
                        kind,
                        j,
                        snap_idx,
                        epoch=epoch,
                        record_video=record_video,
                        video_id=video_id,
                    )
                    if record_video:
                        video_budget -= 1
                        video_id += 1
            else:
                for e in range(self.league_cfg.episodes_per_epoch_per_agent):
                    kind, j, snap_idx = self.sample_opponent(i)
                    record_video = video_budget > 0
                    self.play_episode(
                        i,
                        kind,
                        j,
                        snap_idx,
                        epoch=epoch,
                        record_video=record_video,
                        video_id=video_id,
                    )
                    if record_video:
                        video_budget -= 1
                        video_id += 1

        self.maybe_snapshot(epoch)

        entropy_coef = self._entropy_coef_for_epoch(epoch)
        ppo_epoch = replace(self.ppo_cfg, entropy_coef=entropy_coef)

        metrics: Dict[str, Dict[str, float]] = {}
        for a in self.agents:
            metrics[a.name] = a.update(ppo_epoch)
        return metrics


# ---------------- Eval: tournament ----------------


@torch.no_grad()
def sampled_action(
    agent: PPOAgent,
    obs: torch.Tensor,
    legal_mask: np.ndarray,
    temperature: float = 1.0,
) -> int:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    x = obs.unsqueeze(0).to(agent.device)
    mask_t = torch.from_numpy(legal_mask).float().unsqueeze(0).to(agent.device)
    logits, _ = ensemble_forward(agent.model, x)
    logits = _masked_logits(logits, mask_t)
    logits = logits / float(temperature)
    probs = F.softmax(logits, dim=-1)
    dist = torch.distributions.Categorical(probs=probs)
    return int(dist.sample().item())


@torch.no_grad()
def greedy_action(agent: PPOAgent, obs: torch.Tensor, legal_mask: np.ndarray) -> int:
    x = obs.unsqueeze(0).to(agent.device)
    mask_t = torch.from_numpy(legal_mask).float().unsqueeze(0).to(agent.device)
    logits, _ = ensemble_forward(agent.model, x)
    logits = _masked_logits(logits, mask_t)
    probs = F.softmax(logits, dim=-1)
    return int(torch.argmax(probs, dim=-1).item())


def play_match(
    env: AgingTTTEnv,
    agent_x: PPOAgent,
    agent_o: PPOAgent,
    start_player: int,
    mode: str = "greedy",
    temperature: float = 1.0,
) -> int:
    env.reset(start_player=start_player)
    return play_match_from_state(env, agent_x, agent_o, mode=mode, temperature=temperature)


def play_match_from_state(
    env: AgingTTTEnv,
    agent_x: PPOAgent,
    agent_o: PPOAgent,
    mode: str = "greedy",
    temperature: float = 1.0,
) -> int:
    done, winner = False, 0
    while not done:
        p = int(env.current_player)
        obs = env.observe(p)
        mask01 = env.legal_mask(p)
        agent = agent_x if p == 1 else agent_o
        if mode == "greedy":
            a = greedy_action(agent, obs, mask01)
        elif mode == "sampled":
            a = sampled_action(agent, obs, mask01, temperature=temperature)
        else:
            raise ValueError(f"Unknown mode: {mode!r} (expected 'greedy' or 'sampled')")
        _, done, winner = env.step(a)
    return int(winner)


def _random_opening(
    env: AgingTTTEnv,
    opening_random_ply: int,
    rng: np.random.Generator,
) -> Tuple[bool, int]:
    for _ in range(int(opening_random_ply)):
        mask01 = env.legal_mask(env.current_player)
        legal = np.where(mask01 > 0.5)[0]
        if len(legal) == 0:
            break
        a = int(rng.choice(legal))
        _, done, winner = env.step(a)
        if done:
            return True, int(winner)
    return False, 0


def eval_vs_agent(
    env: AgingTTTEnv,
    agent_a: PPOAgent,
    agent_b: PPOAgent,
    games: int,
    start_player: int,
    mode: str = "greedy",
    temperature: float = 1.0,
    opening_random_ply: int = 0,
    seed: int = 0,
    swap_roles: bool = True,
) -> Tuple[int, int, int]:
    rng = np.random.default_rng(int(seed))
    wa = wb = d = 0
    for g in range(int(games)):
        a_is_x = (g % 2 == 0) if swap_roles else True
        env.reset(start_player=start_player)
        done, winner = _random_opening(env, opening_random_ply, rng)
        if not done:
            if a_is_x:
                winner = play_match_from_state(env, agent_a, agent_b, mode=mode, temperature=temperature)
            else:
                winner = play_match_from_state(env, agent_b, agent_a, mode=mode, temperature=temperature)
        # Map winner (+1 X, -1 O, 0 draw) to (wa, wb, d) depending on assignment.
        if winner == 0:
            d += 1
        elif winner == 1:
            if a_is_x:
                wa += 1
            else:
                wb += 1
        elif winner == -1:
            if a_is_x:
                wb += 1
            else:
                wa += 1
        else:
            raise ValueError(f"Unexpected winner: {winner}")
    return int(wa), int(wb), int(d)


def eval_vs_random(
    env: AgingTTTEnv,
    agent: PPOAgent,
    games: int,
    start_player: int,
    mode: str = "greedy",
    temperature: float = 1.0,
    opening_random_ply: int = 0,
    seed: int = 0,
    swap_roles: bool = True,
) -> Tuple[int, int, int]:
    rng = np.random.default_rng(int(seed))
    wa = wr = d = 0
    for g in range(int(games)):
        agent_is_x = (g % 2 == 0) if swap_roles else True
        env.reset(start_player=start_player)
        done, winner = _random_opening(env, opening_random_ply, rng)
        if not done:
            winner = 0
            while True:
                p = int(env.current_player)
                obs = env.observe(p)
                mask01 = env.legal_mask(p)

                is_agent_turn = (p == 1 and agent_is_x) or (p == -1 and not agent_is_x)
                if is_agent_turn:
                    if mode == "greedy":
                        a = greedy_action(agent, obs, mask01)
                    elif mode == "sampled":
                        a = sampled_action(agent, obs, mask01, temperature=temperature)
                    else:
                        raise ValueError(f"Unknown mode: {mode!r} (expected 'greedy' or 'sampled')")
                else:
                    legal = np.where(mask01 > 0.5)[0]
                    a = int(rng.choice(legal))

                _, done, winner = env.step(a)
                if done:
                    break

        if winner == 0:
            d += 1
        elif winner == 1:
            if agent_is_x:
                wa += 1
            else:
                wr += 1
        elif winner == -1:
            if agent_is_x:
                wr += 1
            else:
                wa += 1
        else:
            raise ValueError(f"Unexpected winner: {winner}")

    return int(wa), int(wr), int(d)


def run_tournament(
    env: AgingTTTEnv,
    agents: List[PPOAgent],
    games_per_pair: int = 200,
    mode: str = "greedy",
    temperature: float = 1.0,
) -> Dict[Tuple[int, int], Tuple[int, int, int]]:
    n = len(agents)
    results: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            wi = wj = d = 0
            for g in range(games_per_pair):
                # Alternate start_player without biasing one agent (since we also swap X/O by g%2).
                sp = 1 if (g % 4 < 2) else -1
                if g % 2 == 0:
                    w = play_match(env, agents[i], agents[j], start_player=sp, mode=mode, temperature=temperature)
                    if w == 1:
                        wi += 1
                    elif w == -1:
                        wj += 1
                    else:
                        d += 1
                else:
                    w = play_match(env, agents[j], agents[i], start_player=sp, mode=mode, temperature=temperature)
                    if w == 1:
                        wj += 1
                    elif w == -1:
                        wi += 1
                    else:
                        d += 1
            results[(i, j)] = (wi, wj, d)
    return results


# ---------------- Eval: solver probe ----------------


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
    while len(states) < num_states:
        env.reset(start_player=1 if np.random.rand() < 0.5 else -1)
        done = False
        while not done and len(states) < num_states:
            states.append(env.clone_state())
            mask01 = env.legal_mask(env.current_player)
            legal = np.where(mask01 > 0.5)[0]
            a = int(np.random.choice(legal))
            _, done, _ = env.step(a)
    return states


def probe_optimal_moves(env: AgingTTTEnv, agents: Sequence[PPOAgent], num_states: int = 500) -> Dict[str, float]:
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


def collect_random_states_rng(
    env: AgingTTTEnv,
    num_states: int = 500,
    rng: Optional[np.random.Generator] = None,
    min_step_count: int = 0,
) -> List[EnvState]:
    if rng is None:
        rng = np.random.default_rng()

    states: List[EnvState] = []
    while len(states) < int(num_states):
        env.reset(start_player=1 if float(rng.random()) < 0.5 else -1)
        done = False
        while not done and len(states) < int(num_states):
            if int(env.step_count) >= int(min_step_count):
                states.append(env.clone_state())
            mask01 = env.legal_mask(env.current_player)
            legal = np.where(mask01 > 0.5)[0]
            a = int(rng.choice(legal))
            _, done, _ = env.step(a)
    return states


def build_fixed_probe(
    env: AgingTTTEnv,
    num_states: int,
    seed: int,
    min_step_count: int = 0,
) -> List[EnvState]:
    rng = np.random.default_rng(int(seed))
    return collect_random_states_rng(env, num_states=int(num_states), rng=rng, min_step_count=min_step_count)


def probe_optimal_moves_on_states(
    env: AgingTTTEnv,
    agents: Sequence[PPOAgent],
    states: Sequence[EnvState],
    solver: Optional[AgingSolver] = None,
) -> Dict[str, float]:
    if solver is None:
        solver = AgingSolver(max_age=env.max_age, max_steps=env.max_steps)

    counts = {a.name: 0 for a in agents}
    hits = {a.name: 0 for a in agents}

    for st in states:
        _, optimal_actions = solver.solve(st.owner, st.age, st.current_player, st.step_count)
        if not optimal_actions:
            continue

        owner, age, player, step_count = st.owner, st.age, st.current_player, st.step_count
        legal_mask = (owner.reshape(-1) == 0).astype(np.float32)
        obs = env.encode(owner, age, player, step_count, env.max_steps, env.max_age)

        for a in agents:
            act = greedy_action(a, obs, legal_mask)
            counts[a.name] += 1
            if act in optimal_actions:
                hits[a.name] += 1

    return {name: (hits[name] / counts[name] if counts[name] else 0.0) for name in counts}
