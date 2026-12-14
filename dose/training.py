"""Fold-specific preprocessing, training and recording-balanced scoring."""

import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as fn
from torch import nn

from .models import (
    FlowRNN,
    SedationRNN,
    decisions,
    generate,
    hungarian_noise,
    probabilities,
)

SEED = 42
FIXED_CONFIG = {
    "width": 192,
    "depth": 3,
    "fm_lr": 7.94659200946772e-05,
    "head_lr": 0.001738370448051899,
    "dropout": 0.0022463869881696047,
    "weight_decay": 3.834985824033618e-06,
    "ordinal_weight": 0.2342466137551093,
    "condition_weight": 0.3780646702308959,
}


def tensor(a, device):
    return torch.as_tensor(a, dtype=torch.float32, device=device)


def scaled(a, stats):
    center, scale = stats
    z = np.clip((a - center) / scale, -8, 8)
    return np.where(np.isfinite(a), z, 0).astype(np.float32)


def past_tensor(a, stats, device):
    z = np.concatenate([scaled(a, stats), np.isfinite(a)], axis=2)
    return tensor(z.transpose(0, 2, 1), device)


def drug_tensor(raw, stats, device):
    values = scaled(np.log1p(raw), stats)
    return tensor(np.column_stack([values, np.isfinite(raw)]), device)


def fm_sample_weights(current_dose):
    """Split known probability mass evenly and retain the unknown-dose fraction."""
    n = len(current_dose)
    if n == 0 or (current_dose < 0).any() or np.isinf(current_dose).any():
        raise ValueError("Expected nonnegative or missing doses in a nonempty pool")
    weights = np.full(n, 1 / n, dtype=np.float64)
    given = current_dose > 0
    zero = current_dose == 0

    if not given.any() or not zero.any():
        raise ValueError("The training pool needs both zero and positive doses")

    known_mass = (given.sum() + zero.sum()) / n
    weights[given] = known_mass / (2 * given.sum())
    weights[zero] = known_mass / (2 * zero.sum())
    return weights


def prepare(data, tr, device):
    """Fit both normalizers on the training fold and select its auxiliary windows."""
    use = np.isin(data.extra_ids, data.record_ids[tr])
    complete = tr[np.isfinite(data.y[tr]).all(axis=(1, 2))]

    px = np.concatenate([data.x[complete], data.extra_x[use]])
    py = np.concatenate([data.y[complete], data.extra_y[use]])
    pdose = np.concatenate([data.drug[complete], data.extra_drug[use]])

    values = np.concatenate(
        [a.reshape(-1, len(data.features)) for a in (data.x[tr], px, py)]
    )
    values[~np.isfinite(values)] = np.nan
    if np.isnan(values).all(axis=0).any():
        raise ValueError("A pEEG feature has no observed training values")
    q25, center, q75 = np.nanpercentile(values, [25, 50, 75], axis=0)
    stats = (
        center.astype("float32"),
        np.where(q75 - q25 > 1e-6, q75 - q25, 1).astype("float32"),
    )

    logdrug = np.log1p(data.drug[tr])
    # A missing covariate contributes only its availability indicator.
    logdrug[:, np.isnan(logdrug).all(axis=0)] = 0
    mu = np.nanmean(logdrug, axis=0)
    sd = np.nanstd(logdrug, axis=0)
    dstats = (np.nan_to_num(mu), np.where(sd > 1e-6, sd, 1))

    pool = (
        past_tensor(px, stats, device),
        tensor(scaled(py, stats).transpose(0, 2, 1), device),
        drug_tensor(pdose, dstats, device),
    )
    return (
        pool,
        past_tensor(data.x, stats, device),
        drug_tensor(data.drug, dstats, device),
        stats,
        dstats,
        pdose[:, 0],
    )


def official_score(data, idx, pred):
    """Average absolute errors within recordings, then recordings within dose groups."""
    if len(idx) == 0 or np.shape(pred) != (len(idx),):
        raise ValueError("Expected one predicted level per episode")
    a = pd.DataFrame(
        {
            "given": data.drug[idx, 0] > 0,
            "rid": data.record_ids[idx],
            "err": np.abs(data.level[idx] + 1 - pred),
        }
    )
    return float(a.groupby(["given", "rid"]).err.mean().groupby(level=0).mean().mean())


def fit(
    data,
    tr,
    va=None,
    *,
    cfg=FIXED_CONFIG,
    device="cpu",
    fm_steps=1500,
    epochs=100,
    train_draws=4,
    val_draws=16,
    ode_steps=30,
    batch=64,
):
    """Fit the velocity field first, then train an ordinal head on its sampled paths."""
    if min(fm_steps, epochs, train_draws, val_draws, ode_steps, batch) < 1:
        raise ValueError("Training and generation budgets must be positive")
    tr = np.asarray(tr)
    if not len(tr):
        raise ValueError("Missing training episodes")
    if va is not None:
        va = np.asarray(va)
        if not len(va) or np.intersect1d(data.record_ids[tr], data.record_ids[va]).size:
            raise ValueError("Validation must contain separate recordings")
    device = torch.device(device)
    amp = device.type == "cuda"
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if amp:
        torch.cuda.manual_seed_all(SEED)

    (pool_p, pool_y, pool_d), all_p, all_d, stats, dstats, current_dose = prepare(
        data, tr, device
    )
    context = fn.adaptive_avg_pool1d(pool_p, 3).flatten(1)

    flow = FlowRNN(cfg, len(data.features)).to(device)
    head = SedationRNN(len(data.features)).to(device)
    opt = torch.optim.AdamW(
        flow.parameters(), lr=cfg["fm_lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, fm_steps, eta_min=cfg["fm_lr"] * 0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    log = {"fm_loss": [], "head_loss": [], "validation": []}

    weights = fm_sample_weights(current_dose)
    # Sampling diagnostics follow the order positive, zero, unknown.
    group = np.where(np.isnan(current_dose), 2, (current_dose == 0).astype(int))
    target = np.bincount(group, weights=weights, minlength=3)
    log["fm_pool_counts"] = np.bincount(group, minlength=3).tolist()
    log["fm_target_fractions"] = target.tolist()

    weight_tensor = tensor(weights, device)
    group_tensor = torch.as_tensor(group, device=device)
    drawn = torch.zeros(3, device=device, dtype=torch.long)

    flow.train()
    for _ in range(fm_steps):
        ids = torch.multinomial(weight_tensor, batch, replacement=True)
        drawn += torch.stack([(group_tensor[ids] == k).sum() for k in range(3)])

        y = pool_y[ids]
        x0 = hungarian_noise(
            torch.randn_like(y), y, context[ids], cfg["condition_weight"]
        )
        t = torch.rand(batch, device=device)
        z = (1 - t[:, None, None]) * x0 + t[:, None, None] * y

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            loss = fn.mse_loss(flow(z, t, pool_p[ids], pool_d[ids]), y - x0)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(flow.parameters(), 1)
        scaler.step(opt)
        scaler.update()
        scheduler.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite flow loss")
        log["fm_loss"].append(loss.item())

    log["fm_draw_counts"] = drawn.tolist()
    del pool_p, pool_y, pool_d, context, opt, scheduler

    train_p, train_d = all_p[tr], all_d[tr]
    # A clone outside inference mode can be saved for the head’s backward pass.
    train_f = generate(
        flow, train_p, train_d, train_draws, SEED + 100, ode_steps
    ).clone()

    if va is not None:
        val_p, val_d = all_p[va], all_d[va]
        val_f = generate(flow, val_p, val_d, val_draws, SEED + 200, ode_steps)

    lev = torch.as_tensor(data.level[tr], device=device, dtype=torch.long)
    direction = torch.as_tensor(data.direction[tr], device=device, dtype=torch.long)
    opt = torch.optim.AdamW(
        head.parameters(), lr=cfg["head_lr"], weight_decay=cfg["weight_decay"]
    )
    best_score, best_state, best_epoch, stale = np.inf, None, epochs, 0

    for epoch in range(1, epochs + 1):
        head.train()
        total = 0.0

        for b in torch.randperm(len(tr), device=device).split(batch):
            draw = torch.randint(train_draws, (len(b),), device=device)
            a, d = head(train_f[b, draw], train_p[b], train_d[b])

            true_cdf = fn.one_hot(lev[b], 5).float().cumsum(1)[:, :4]
            ordinal = (a.softmax(1).cumsum(1)[:, :4] - true_cdf).square().mean()
            loss = (
                fn.cross_entropy(a, lev[b])
                + cfg["ordinal_weight"] * ordinal
                + 0.3 * fn.cross_entropy(d, direction[b])
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1)
            opt.step()
            total += loss.item() * len(b)

        if not np.isfinite(total):
            raise FloatingPointError("Nonfinite classification loss")
        log["head_loss"].append(total / len(tr))

        if va is not None and (epoch % 5 == 0 or epoch == epochs):
            prob, dp = probabilities(head, val_f, val_p, val_d)
            score = official_score(data, va, decisions(prob, dp)[0])
            log["validation"].append([epoch, score])

            if score < best_score - 1e-8:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = {
                    k: v.detach().cpu().clone() for k, v in head.state_dict().items()
                }
            else:
                stale += 1

            if stale >= 6:
                break

    result = None
    if va is not None:
        head.load_state_dict(best_state)
        prob, dp = probabilities(head, val_f, val_p, val_d)
        result = {
            "idx": va,
            "prob": prob,
            "direction_prob": dp,
            "best_epoch": best_epoch,
        }

    model = {
        "flow": flow,
        "head": head,
        "stats": stats,
        "dstats": dstats,
        "log": log,
        "cfg": cfg,
        "head_epochs": best_epoch,
        "fm_steps": fm_steps,
    }
    return model, result
