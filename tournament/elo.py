from __future__ import annotations

from dataclasses import dataclass


def expected_score(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((float(r_b) - float(r_a)) / 400.0))


def score_from_winner(winner: int, *, perspective: int) -> float:
    if int(winner) == 0:
        return 0.5
    return 1.0 if int(winner) == int(perspective) else 0.0


@dataclass
class EloResult:
    r_a: float
    r_b: float


def update_elo(r_a: float, r_b: float, s_a: float, *, k_factor: float) -> EloResult:
    e_a = expected_score(r_a, r_b)
    e_b = 1.0 - e_a
    r_a2 = float(r_a) + float(k_factor) * (float(s_a) - e_a)
    s_b = 1.0 - float(s_a)
    r_b2 = float(r_b) + float(k_factor) * (float(s_b) - e_b)
    return EloResult(r_a=r_a2, r_b=r_b2)

