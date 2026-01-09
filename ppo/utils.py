from __future__ import annotations

import csv
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def now_tag():
    return time.strftime("%Y%m%d_%H%M%S")


def make_run_dir(base_dir: str = "experiments", run_name: str = "aging_ttt") -> str:
    run_dir = Path(base_dir) / f"{now_tag()}_{run_name}"
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "videos").mkdir(parents=True, exist_ok=True)
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)
    return str(run_dir)


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class CSVLogger:
    def __init__(self, path: str | Path, fieldnames: Iterable[str], append: bool = False):
        self.path = Path(path)
        self.fieldnames: List[str] = list(fieldnames)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if append and self.path.exists() and self.path.stat().st_size > 0:
            return
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.fieldnames)
            w.writeheader()

    def log(self, row: dict):
        with self.path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.fieldnames)
            w.writerow(row)


def get_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_state = state["torch"]
    if isinstance(torch_state, torch.Tensor):
        torch_state = torch_state.detach().to(device="cpu", dtype=torch.uint8)
    else:
        torch_state = torch.as_tensor(torch_state, dtype=torch.uint8, device="cpu")
    torch.set_rng_state(torch_state)
    if torch.cuda.is_available() and "torch_cuda" in state:
        cuda_states = state["torch_cuda"]
        if isinstance(cuda_states, torch.Tensor):
            cuda_states = [cuda_states]
        cuda_states = [
            (s.detach().to(device="cpu", dtype=torch.uint8) if isinstance(s, torch.Tensor) else torch.as_tensor(s, dtype=torch.uint8, device="cpu"))
            for s in cuda_states
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def save_checkpoint(path: str | Path, state: Dict[str, Any]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(path))


def load_checkpoint(path: str | Path, device: torch.device):
    try:
        return torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=device)


def render_board_png(owner_3x3, age_3x3, out_path, title=""):
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(3.2, 3.2))
    ax = fig.add_subplot(111)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])

    # grid
    for i in range(4):
        ax.axhline(i - 0.5, linewidth=2)
        ax.axvline(i - 0.5, linewidth=2)

    # helper: mix base color with white based on t in [0,1]
    def mix_with_white(rgb, t):
        r, g, b = rgb
        return (r + (1 - r) * t, g + (1 - g) * t, b + (1 - b) * t)

    # base colors (X blue, O red) - feel free to swap
    col_X = (0.12, 0.47, 0.71)  # matplotlib default blue-ish
    col_O = (0.84, 0.15, 0.16)  # matplotlib default red-ish

    # age -> size + fade
    # age0 biggest/darkest, age2 smallest/lightest
    size_scale = {0: 0.42, 1: 0.32, 2: 0.24}
    fade = {0: 0.00, 1: 0.35, 2: 0.60}   # 0 = pure, 1 = very white
    alpha = {0: 1.00, 1: 0.85, 2: 0.70}

    owner = np.asarray(owner_3x3)
    age = np.asarray(age_3x3)

    for r in range(3):
        for c in range(3):
            o = int(owner[r, c])
            if o == 0:
                continue

            ag = int(age[r, c])
            ag = max(0, min(2, ag))

            if o == 1:
                base = col_X
            else:
                base = col_O

            color = mix_with_white(base, fade[ag])
            a = alpha[ag]
            s = size_scale[ag]

            # cell center
            x, y = c, r

            if o == -1:
                # O = circle ring
                circ = Circle((x, y), radius=s, fill=False, linewidth=5, edgecolor=color, alpha=a)
                ax.add_patch(circ)
            else:
                # X = two lines
                # scale line length with s
                d = s * 0.95
                ax.plot([x - d, x + d], [y - d, y + d], linewidth=6, alpha=a, color=color)
                ax.plot([x - d, x + d], [y + d, y - d], linewidth=6, alpha=a, color=color)

    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)  # keep row 0 on top
    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)
