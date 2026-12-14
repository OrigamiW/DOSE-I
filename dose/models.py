"""Conditional velocity field, trajectory sampling and ordinal prediction."""

import numpy as np
import torch
import torch.nn.functional as fn
from scipy.optimize import linear_sum_assignment
from torch import nn

from .data import DRUG_COLS, L

D = 2 * len(DRUG_COLS)  # Dose values followed by finite-value indicators.


class FlowRNN(nn.Module):
    """Predict a velocity at each second from the current path and conditioning data."""

    def __init__(self, cfg, features):
        super().__init__()
        self.register_buffer("freq", np.pi * 2.0 ** torch.arange(8))
        self.register_buffer("position", torch.linspace(-1, 1, L)[None, None])
        self.gru = nn.GRU(
            3 * features + 17 + D,
            cfg["width"] // 2,
            cfg["depth"],
            batch_first=True,
            bidirectional=True,
            dropout=cfg["dropout"],
        )
        self.velocity = nn.Linear(cfg["width"], features)
        nn.init.normal_(self.velocity.weight, std=0.001)
        nn.init.zeros_(self.velocity.bias)

    def forward(self, z, t, past, drug):
        phase = t[:, None] * self.freq
        time = torch.cat([phase.sin(), phase.cos()], dim=1)
        time = time[:, :, None].expand(-1, -1, L)
        med = drug[:, :, None].expand(-1, -1, L)

        inp = torch.cat(
            [z, past, time, self.position.expand(len(z), -1, -1), med],
            dim=1,
        )
        states, _ = self.gru(inp.transpose(1, 2).contiguous())
        return self.velocity(states).transpose(1, 2).contiguous()


class SedationRNN(nn.Module):
    """Use generated pEEG for the level and both time windows for direction."""

    def __init__(self, features):
        super().__init__()
        self.future_encoder = nn.GRU(
            features, 32, 2, batch_first=True, bidirectional=True
        )
        self.past_encoder = nn.GRU(
            2 * features, 32, 2, batch_first=True, bidirectional=True
        )
        self.level_head = nn.Linear(256 + D, 5)
        self.direction_head = nn.Linear(512 + D, 3)

    def encode(self, encoder, x):
        states, _ = encoder(x.transpose(1, 2).contiguous())
        return fn.adaptive_avg_pool1d(states.transpose(1, 2), 4).flatten(1)

    def forward(self, future, past, drug):
        f = self.encode(self.future_encoder, future)
        p = self.encode(self.past_encoder, past)
        level_logits = self.level_head(torch.cat([f, drug], dim=1))
        direction_logits = self.direction_head(torch.cat([f, p, drug], dim=1))
        return level_logits, direction_logits


@torch.no_grad()
def hungarian_noise(noise, future, context, strength):
    """Pair noise to targets using trajectory cost and pooled past context."""
    a = torch.cdist(noise.flatten(1), future.flatten(1)).square() / noise[0].numel()
    b = torch.cdist(context, context).square() / context.shape[1]
    cost = a / a.mean().clamp_min(1e-8) + strength * b / b.mean().clamp_min(1e-8)
    rows, cols = linear_sum_assignment(cost.cpu().numpy())

    paired = torch.empty_like(noise)
    paired[torch.as_tensor(cols, device=noise.device)] = noise[
        torch.as_tensor(rows, device=noise.device)
    ]
    return paired


@torch.inference_mode()
def generate(flow, past, drug, draws, seed, ode_steps=30):
    """Integrate a batch of seeded noise paths with fixed-step Euler updates."""
    if draws < 1 or ode_steps < 1:
        raise ValueError("Expected positive draws and integration steps")
    features = past.shape[1] // 2
    flow.eval()
    rng = torch.Generator(device=past.device).manual_seed(seed)
    paths = []

    for start in range(0, len(past) * draws, 128):
        end = min(start + 128, len(past) * draws)
        ids = torch.arange(start, end, device=past.device) // draws
        p, d = past[ids], drug[ids]
        z = torch.randn(len(ids), features, L, generator=rng, device=past.device)

        for step in range(ode_steps):
            t = torch.full((len(ids),), step / ode_steps, device=past.device)
            with torch.autocast(
                past.device.type, dtype=torch.float16, enabled=past.is_cuda
            ):
                v = flow(z, t, p, d)
            z = z + v.float() / ode_steps

        paths.append(z)

    return torch.cat(paths).reshape(len(past), draws, features, L)


@torch.inference_mode()
def probabilities(head, generated, past, drug):
    head.eval()
    n, draws = generated.shape[:2]
    future = generated.flatten(0, 1)
    lp, dp = [], []

    for start in range(0, len(future), 256):
        end = min(start + 256, len(future))
        ids = torch.arange(start, end, device=past.device) // draws
        a, b = head(future[start:end], past[ids], drug[ids])
        lp.append(a.softmax(1))
        dp.append(b.softmax(1))

    return (
        torch.cat(lp).reshape(n, draws, 5).mean(1).cpu().numpy(),
        torch.cat(dp).reshape(n, draws, 3).mean(1).cpu().numpy(),
    )


def decisions(prob, dp):
    """Take the lower posterior median for absolute error and the mode for direction."""
    if not np.isfinite(prob).all() or not np.isfinite(dp).all():
        raise ValueError("Nonfinite prediction")
    level = (prob[:, :4].cumsum(1) < 0.5).sum(1) + 1
    return level, dp.argmax(1)
