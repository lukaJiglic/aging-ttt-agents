from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch


# 8 symmetries of the square (D4):
# 0 identity
# 1 rot90
# 2 rot180
# 3 rot270
# 4 mirror left-right
# 5 mirror + rot90
# 6 mirror + rot180
# 7 mirror + rot270


def apply_symmetry_np(mat3x3: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return mat3x3
    if k == 1:
        return np.rot90(mat3x3, k=1)
    if k == 2:
        return np.rot90(mat3x3, k=2)
    if k == 3:
        return np.rot90(mat3x3, k=3)
    if k == 4:
        return np.fliplr(mat3x3)
    if k == 5:
        return np.rot90(np.fliplr(mat3x3), k=1)
    if k == 6:
        return np.rot90(np.fliplr(mat3x3), k=2)
    if k == 7:
        return np.rot90(np.fliplr(mat3x3), k=3)
    raise ValueError(k)


def apply_symmetry_tensor(x: torch.Tensor, k: int) -> torch.Tensor:
    # x: (..., C, 3, 3) or (..., 3, 3)
    if k == 0:
        return x
    if k in (1, 2, 3):
        return torch.rot90(x, k=k, dims=(-2, -1))
    if k == 4:
        return torch.flip(x, dims=(-1,))
    if k == 5:
        return torch.rot90(torch.flip(x, dims=(-1,)), k=1, dims=(-2, -1))
    if k == 6:
        return torch.rot90(torch.flip(x, dims=(-1,)), k=2, dims=(-2, -1))
    if k == 7:
        return torch.rot90(torch.flip(x, dims=(-1,)), k=3, dims=(-2, -1))
    raise ValueError(k)


def _coord(a: int):
    return a // 3, a % 3


def _a_from_coord(r: int, c: int):
    return r * 3 + c


def _transform_coord(r: int, c: int, k: int):
    # IMPORTANT: must match apply_symmetry_np/apply_symmetry_tensor
    # np.rot90 / torch.rot90 are COUNTER-CLOCKWISE (CCW).

    if k == 0:   # identity
        return r, c

    if k == 1:   # rot90 CCW
        return 2 - c, r

    if k == 2:   # rot180
        return 2 - r, 2 - c

    if k == 3:   # rot270 CCW
        return c, 2 - r

    if k == 4:   # mirror left-right (np.fliplr)
        return r, 2 - c

    if k == 5:   # rot90(CCW) after mirror: rot90(fliplr(mat))
        # mirror: (r, c) -> (r, 2-c), then rot90 CCW: (rr,cc)->(2-cc, rr)
        return c, r

    if k == 6:   # rot180 after mirror: rot180(fliplr(mat))
        # mirror then rot180
        return 2 - r, c

    if k == 7:   # rot270(CCW) after mirror: rot270(fliplr(mat))
        return 2 - c, 2 - r

    raise ValueError(k)


ACTION_PERM: List[np.ndarray] = []
INV_ACTION_PERM: List[np.ndarray] = []
for k in range(8):
    p = []
    for a in range(9):
        r, c = _coord(a)
        tr, tc = _transform_coord(r, c, k)
        p.append(_a_from_coord(tr, tc))
    p = np.array(p, dtype=np.int64)
    ACTION_PERM.append(p)
    inv = np.zeros(9, dtype=np.int64)
    for a in range(9):
        inv[p[a]] = a
    INV_ACTION_PERM.append(inv)


def map_logits_back(logits9: torch.Tensor, k: int) -> torch.Tensor:
    p = torch.as_tensor(ACTION_PERM[k], device=logits9.device, dtype=torch.long)
    return logits9.index_select(-1, p)


def ensemble_forward(model, x: torch.Tensor):
    """
    Symmetry ensemble forward.
    x: (B,C,3,3)
    returns (logits9, value) averaged over 8 symmetries with logits mapped back.
    """
    logits_acc = None
    v_acc = None
    for k in range(8):
        xt = apply_symmetry_tensor(x, k)
        logits_k, v_k = model(xt)
        logits_k = map_logits_back(logits_k, k)
        if logits_acc is None:
            logits_acc = logits_k
            v_acc = v_k
        else:
            logits_acc = logits_acc + logits_k
            v_acc = v_acc + v_k
    return logits_acc / 8.0, v_acc / 8.0


LINES = [
    [(0, 0), (0, 1), (0, 2)],
    [(1, 0), (1, 1), (1, 2)],
    [(2, 0), (2, 1), (2, 2)],
    [(0, 0), (1, 0), (2, 0)],
    [(0, 1), (1, 1), (2, 1)],
    [(0, 2), (1, 2), (2, 2)],
    [(0, 0), (1, 1), (2, 2)],
    [(0, 2), (1, 1), (2, 0)],
]


@dataclass
class EnvState:
    owner: np.ndarray
    age: np.ndarray
    current_player: int
    step_count: int


class AgingTTTEnv:
    """
    Aging Tic-Tac-Toe environment.

    Turn pipeline:
      1) current player chooses an empty cell on the current board
      2) place new piece with age 0
      3) end-of-turn aging for that player:
         - age all own pieces by +1
         - set the newly placed piece back to age 0
         - pieces with age >= max_age vanish
      4) check terminal (after end-of-turn aging)

    observe(player) and legal_mask(player) are computed on the current state
    (no simulated pre-move aging).
    """

    def __init__(
        self,
        max_age: int = 3,
        max_steps: int = 50,
        step_penalty: float = -0.01,
        shaping_gamma: float = 0.99,
        shaping_scale: float = 0.2,
        shaping_clip: float = 0.2,
    ):
        self.max_age = int(max_age)
        self.max_steps = int(max_steps)
        self.step_penalty = float(step_penalty)
        self.shaping_gamma = float(shaping_gamma)
        self.shaping_scale = float(shaping_scale)
        self.shaping_clip = float(shaping_clip)

        self.owner = np.zeros((3, 3), dtype=np.int8)
        self.age = np.zeros((3, 3), dtype=np.int8)
        self.current_player = 1
        self.step_count = 0

    def reset(self, start_player: int = 1) -> torch.Tensor:
        self.owner[:] = 0
        self.age[:] = 0
        self.current_player = int(start_player)
        self.step_count = 0
        return self.observe(self.current_player)

    def clone_state(self) -> EnvState:
        return EnvState(
            owner=self.owner.copy(),
            age=self.age.copy(),
            current_player=int(self.current_player),
            step_count=int(self.step_count),
        )

    def load_state(self, state: EnvState) -> None:
        self.owner[:] = state.owner
        self.age[:] = state.age
        self.current_player = int(state.current_player)
        self.step_count = int(state.step_count)

    def apply_end_of_turn_aging_inplace(self, player: int, placed_r: int, placed_c: int) -> None:
        mask = self.owner == player
        self.age[mask] += 1
        self.age[placed_r, placed_c] = 0
        vanish = (self.owner == player) & (self.age >= self.max_age)
        self.owner[vanish] = 0
        self.age[vanish] = 0

    def legal_mask(self, player: int) -> np.ndarray:
        return (self.owner.reshape(-1) == 0).astype(np.float32)

    def observe(self, player: int) -> torch.Tensor:
        return self.encode(self.owner, self.age, player, self.step_count, self.max_steps, self.max_age)

    @staticmethod
    def encode(
        owner2: np.ndarray,
        age2: np.ndarray,
        player: int,
        step_count: int,
        max_steps: int,
        max_age: int,
    ) -> torch.Tensor:
        # channels: my_age0/1/2, opp_age0/1/2, my_vanish_next, opp_vanish_next, ply_norm, legal_mask
        C = 10
        x = np.zeros((C, 3, 3), dtype=np.float32)
        my = player
        opp = -player
        vanish_age = max_age - 1

        for r in range(3):
            for c in range(3):
                o = int(owner2[r, c])
                if o == 0:
                    continue
                ag = int(age2[r, c])
                if o == my:
                    x[min(ag, 2), r, c] = 1.0
                    if ag == vanish_age:
                        x[6, r, c] = 1.0
                else:
                    x[3 + min(ag, 2), r, c] = 1.0
                    if ag == vanish_age:
                        x[7, r, c] = 1.0

        ply_norm = float(step_count) / float(max_steps)
        x[8, :, :] = ply_norm
        x[9, :, :] = (owner2 == 0).astype(np.float32)
        return torch.from_numpy(x)

    @staticmethod
    def check_win(owner: np.ndarray, player: int) -> bool:
        for line in LINES:
            if all(int(owner[r, c]) == player for r, c in line):
                return True
        return False

    @staticmethod
    def _freshness(age_val: int) -> float:
        if age_val <= 0:
            return 1.0
        if age_val == 1:
            return 0.6
        return 0.3

    def _phi_x_advantage(self, owner2: np.ndarray, age2: np.ndarray) -> float:
        my = 1
        opp = -1
        score = 0.0

        for line in LINES:
            my_cnt = 0
            opp_cnt = 0
            my_f = 0.0
            opp_f = 0.0
            for r, c in line:
                o = int(owner2[r, c])
                if o == my:
                    my_cnt += 1
                    my_f += self._freshness(int(age2[r, c]))
                elif o == opp:
                    opp_cnt += 1
                    opp_f += self._freshness(int(age2[r, c]))

            if opp_cnt == 0:
                if my_cnt == 2:
                    score += 0.8
                elif my_cnt == 1:
                    score += 0.2
                score += 0.05 * my_f

            if my_cnt == 0:
                if opp_cnt == 2:
                    score -= 0.9
                elif opp_cnt == 1:
                    score -= 0.25
                score -= 0.05 * opp_f

        return score

    def phi(self, owner2: np.ndarray, age2: np.ndarray, player: int) -> float:
        base_phi = self._phi_x_advantage(owner2, age2)
        return float(int(player)) * float(base_phi)

    def step(self, action: int) -> Tuple[float, bool, int]:
        """
        Execute action for current player.
        Returns (reward_for_current_player, done, winner).
        Terminal +/-1 rewards are added by the trainer to the last moves.
        """
        player = int(self.current_player)

        r = int(action) // 3
        c = int(action) % 3
        if int(self.owner[r, c]) != 0:
            self.step_count += 1
            return float(self.step_penalty), True, -player

        phi_before = self.phi(self.owner, self.age, player)

        self.owner[r, c] = player
        self.age[r, c] = 0

        self.apply_end_of_turn_aging_inplace(player, r, c)

        phi_after = self.phi(self.owner, self.age, player)

        self.step_count += 1

        if self.check_win(self.owner, player):
            done = True
            winner = player
        elif self.step_count >= self.max_steps:
            done = True
            winner = 0
        else:
            done = False
            winner = 0

        shaping = self.shaping_gamma * phi_after - phi_before
        if self.shaping_clip > 0:
            shaping = float(np.clip(shaping, -self.shaping_clip, self.shaping_clip))
        reward = self.step_penalty + self.shaping_scale * shaping

        if not done:
            self.current_player = -player

        return float(reward), bool(done), int(winner)


def count_pieces(owner: np.ndarray, player: int) -> int:
    return int((owner == player).sum())


def debug_check_three_moves_in_steady_state(env: AgingTTTEnv, steps: int = 200) -> None:
    env.reset()
    for _ in range(int(steps)):
        xcnt = count_pieces(env.owner, 1)
        ocnt = count_pieces(env.owner, -1)

        if xcnt == 3 and ocnt == 3:
            mask = env.legal_mask(env.current_player)
            assert int(mask.sum()) == 3, f"Expected 3 legal moves, got {int(mask.sum())}"

        mask = env.legal_mask(env.current_player)
        legal = np.where(mask > 0.5)[0]
        a = int(np.random.choice(legal))
        _, done, _ = env.step(a)
        if done:
            env.reset()


if __name__ == "__main__":
    import numpy as np

    def check_perm():
        for k in range(8):
            p = ACTION_PERM[k]
            for a in range(9):
                mat = np.zeros((3, 3), dtype=int)
                r, c = divmod(a, 3)
                mat[r, c] = 1
                mt = apply_symmetry_np(mat, k)
                rr, cc = np.argwhere(mt == 1)[0]
                a2 = rr * 3 + cc
                assert a2 == int(p[a]), (k, a, int(p[a]), a2)
        print("OK: action permutations match symmetry transforms")

    check_perm()

    env = AgingTTTEnv(max_age=3, max_steps=50)
    debug_check_three_moves_in_steady_state(env)
    print("OK: steady-state has 3 legal moves when both have 3 pieces")
