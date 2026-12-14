"""Validate on disjoint recordings, refit, and export predictions in episode order."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score

from .data import DIRECTIONS, DRUG_COLS, load_test, load_training
from .models import FlowRNN, SedationRNN, decisions, generate, probabilities
from .training import SEED, drug_tensor, fit, official_score, past_tensor

DRUG_TRANSFORM = "log1p_zscore_plus_finite_mask"


def summarize(data, results):
    """Pool held-out episodes before computing the recording-balanced score."""
    indices = np.concatenate([r["idx"] for r in results])
    level, direction = decisions(
        np.concatenate([r["prob"] for r in results]),
        np.concatenate([r["direction_prob"] for r in results]),
    )
    return {
        "episodes": len(indices),
        "recordings": len(np.unique(data.record_ids[indices])),
        "level_mae": official_score(data, indices, level),
        "direction_macro_f1": float(
            f1_score(
                data.direction[indices],
                direction,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "level_confusion": confusion_matrix(
            data.level[indices] + 1, level, labels=np.arange(1, 6)
        ).tolist(),
        "best_epochs": [r["best_epoch"] for r in results],
    }


def train(
    train_dir,
    peeg_dir,
    out,
    *,
    device="cpu",
    fm_steps=1500,
    epochs=100,
    ode_steps=30,
    test_draws=32,
    **fit_options,
):
    """Select a classifier duration on folds 0–2 and refit on the full data."""
    data = load_training(train_dir, peeg_dir)
    folds = (0, 1, 2)
    if not set(folds).issubset(data.folds):
        raise ValueError("Expected development folds 0, 1 and 2")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for fold in folds:
        print(f"Validating on fold {fold}", flush=True)
        train_idx = np.flatnonzero(data.folds != fold)
        valid_idx = np.flatnonzero(data.folds == fold)
        model, held_out = fit(
            data,
            train_idx,
            valid_idx,
            device=device,
            fm_steps=fm_steps,
            epochs=epochs,
            ode_steps=ode_steps,
            **fit_options,
        )
        results.append(held_out)
        del model

    summary = summarize(data, results)
    (out / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    head_epochs = int(np.median(summary["best_epochs"]))
    # Preserve the number of flow updates per training example from the first fold.
    steps = round(fm_steps * len(data.x) / np.count_nonzero(data.folds != folds[0]))
    print(
        f"Refitting with {steps} flow updates and {head_epochs} classifier epochs",
        flush=True,
    )
    model, _ = fit(
        data,
        np.arange(len(data.x)),
        device=device,
        fm_steps=steps,
        epochs=head_epochs,
        ode_steps=ode_steps,
        **fit_options,
    )
    checkpoint = {
        "flow": model["flow"].cpu().state_dict(),
        "sedation": model["head"].cpu().state_dict(),
        "config": model["cfg"],
        "stats": [a.tolist() for a in model["stats"]],
        "drug_stats": [a.tolist() for a in model["dstats"]],
        "drug_columns": DRUG_COLS,
        "drug_transform": DRUG_TRANSFORM,
        "features": data.features,
        "directions": DIRECTIONS,
        "seed": SEED,
        "head_epochs": head_epochs,
        "fm_steps": steps,
        "ode_steps": ode_steps,
        "test_draws": test_draws,
    }
    torch.save(checkpoint, out / "model.pt")
    (out / "training_log.json").write_text(json.dumps(model["log"], indent=2) + "\n")
    return summary


def predict(checkpoint, test_dir, out, *, device="cpu"):
    """Apply the saved training transforms and integrate independent forecast paths."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        state["drug_columns"] != DRUG_COLS
        or state["directions"] != DIRECTIONS
        or state["drug_transform"] != DRUG_TRANSFORM
    ):
        raise ValueError("Checkpoint feature transform or label order differs")
    features = state["features"]
    ids, x, drug = load_test(test_dir, features)
    flow = FlowRNN(state["config"], len(features))
    head = SedationRNN(len(features))
    flow.load_state_dict(state["flow"])
    head.load_state_dict(state["sedation"])
    past = past_tensor(x, np.asarray(state["stats"], dtype=np.float32), device)
    doses = drug_tensor(drug, np.asarray(state["drug_stats"], dtype=np.float32), device)
    futures = generate(
        flow.to(device),
        past,
        doses,
        state["test_draws"],
        state["seed"] + 300,
        state["ode_steps"],
    )
    level, direction = decisions(*probabilities(head.to(device), futures, past, doses))
    submission = pd.DataFrame(
        {
            "episode_id": ids,
            "predicted_moaas": level,
            "predicted_direction_of_change": np.asarray(DIRECTIONS)[direction],
        }
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    submission.to_csv(out / "submission.csv", index=False)
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(out / "submission.csv", arcname="submission.csv")
    return len(submission)
