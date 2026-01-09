from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyResNet(nn.Module):
    """
    Tiny Conv-ResNet for 3x3 boards.
    Returns (policy_logits[9], value_scalar).
    Symmetry equivariance is enforced by ensemble outside the model.
    """

    def __init__(self, in_ch: int, width: int = 32, blocks: int = 3):
        super().__init__()
        self.conv0 = nn.Conv2d(in_ch, width, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(width, width, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(width, width, kernel_size=3, padding=1),
                )
                for _ in range(blocks)
            ]
        )
        self.pi_head = nn.Conv2d(width, 1, kernel_size=1)
        self.v_fc1 = nn.Linear(width, width)
        self.v_fc2 = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor):
        h = F.relu(self.conv0(x))
        for block in self.blocks:
            residual = h
            h = block(h)
            h = F.relu(h + residual)

        logits = self.pi_head(h).view(x.size(0), 9)

        v = h.mean(dim=(2, 3))
        v = F.relu(self.v_fc1(v))
        v = self.v_fc2(v).squeeze(-1)
        v = torch.tanh(v)
        return logits, v


class LineAttentionNet(nn.Module):
    """
    Line-based attention model.
    Builds 8 line tokens and runs tiny self-attention.
    """

    def __init__(self, in_ch: int, d_model: int = 64, heads: int = 4):
        super().__init__()
        self.cell_proj = nn.Linear(in_ch, d_model)
        self.line_mlp = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=heads, batch_first=True
        )
        self.ctx = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        self.pi_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, 1),
        )
        self.v_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, 1),
        )

        self.lines = [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [0, 3, 6],
            [1, 4, 7],
            [2, 5, 8],
            [0, 4, 8],
            [2, 4, 6],
        ]

    def forward(self, x: torch.Tensor):
        B, C, _, _ = x.shape
        cells = x.reshape(B, C, 9).permute(0, 2, 1)  # (B,9,C)
        ce = self.cell_proj(cells)  # (B,9,d)

        tokens = []
        for line in self.lines:
            l = torch.cat(
                [ce[:, line[0]], ce[:, line[1]], ce[:, line[2]]], dim=-1
            )
            tokens.append(self.line_mlp(l))
        tokens = torch.stack(tokens, dim=1)  # (B,8,d)

        tok2, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        tok2 = tok2 + tokens

        g = tok2.mean(dim=1)
        g = self.ctx(g)

        ce2 = ce + g[:, None, :]
        logits = self.pi_head(ce2).squeeze(-1)
        v = self.v_head(g).squeeze(-1)
        v = torch.tanh(v)
        return logits, v
