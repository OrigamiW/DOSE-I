"""Read official DOSE-I splits and build unscaled pEEG and dose arrays."""

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

L = 30
DIRECTIONS = ["more_responsive", "unchanged", "less_responsive"]
DECAY_SECONDS = (30, 120, 600)
BASE_COLS = [
    "index_dose_mg",
    "cumulative_prior_propofol_mg",
    "time_since_previous_propofol_s",
]
DRUG_COLS = BASE_COLS + [
    "prior_count",
    "last_dose_mg",
    "prior_dose_120s_mg",
    *[f"decayed_dose_{s}s_mg" for s in DECAY_SECONDS],
]


@dataclass
class Windows:
    """Official rows stay in CSV order. Select auxiliary rows by training recording ID."""

    x: np.ndarray
    y: np.ndarray
    drug: np.ndarray
    record_ids: np.ndarray
    folds: np.ndarray
    level: np.ndarray
    direction: np.ndarray
    extra_x: np.ndarray
    extra_y: np.ndarray
    extra_drug: np.ndarray
    extra_ids: np.ndarray
    features: list[str]


def _read(path, required):
    table = pd.read_csv(path, dtype={"episode_id": str, "recording_id": str})
    missing = set(required).difference(table.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns {sorted(missing)}")
    return table


def _prior(age, mg):
    """Summarize strictly prior doses, sorted from oldest to most recent."""
    if not len(mg):
        return [0.0] * (len(DRUG_COLS) - len(BASE_COLS))
    decayed = [mg @ np.exp2(-age / seconds) for seconds in DECAY_SECONDS]
    return [len(mg), mg[-1], mg[age <= 120].sum(), *decayed]


def _episodes(directory, suffix=""):
    rows = _read(directory / f"episodes{suffix}.csv", ["episode_id", *BASE_COLS])
    ids = rows.episode_id
    if rows.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected nonempty, unique episode IDs")
    history = _read(
        directory / f"propofol_history{suffix}.csv", ["episode_id", "time_s", "dose_mg"]
    )
    if not history.episode_id.isin(ids).all():
        raise ValueError("Dose history contains an unknown episode ID")
    if (
        not np.isfinite(history[["time_s", "dose_mg"]].to_numpy(float)).all()
        or (history.time_s >= 0).any()
        or (history.dose_mg < 0).any()
    ):
        raise ValueError(
            "Expected finite nonnegative doses at strictly negative history times"
        )

    # The same event can occur in several episodes' histories. Keep them separate.
    logs = {
        eid: (log.time_s.to_numpy(float), log.dose_mg.to_numpy(float))
        for eid, log in history.sort_values("time_s", kind="stable").groupby(
            "episode_id"
        )
    }
    drug = np.zeros((len(rows), len(DRUG_COLS)), dtype=np.float32)
    drug[:, : len(BASE_COLS)] = rows[BASE_COLS].to_numpy(np.float32)
    for i, eid in enumerate(ids):
        if eid in logs:
            seconds, mg = logs[eid]
            drug[i, len(BASE_COLS) :] = _prior(-seconds, mg)
    return rows, drug, logs


def _recording_doses(group, logs):
    # Only the last official episode defines the known timeline's right boundary.
    last = group.sort_values("index_time", kind="stable").iloc[-1]
    end = last.index_time.value
    seconds, mg = logs.get(last.episode_id, (np.empty(0), np.empty(0)))
    times = end + np.rint(seconds * 1e9).astype(np.int64)
    if last.index_dose_mg > 0:
        times = np.append(times, end)
        mg = np.append(mg, last.index_dose_mg)
    return times, mg, end


def _window_drugs(anchors, times, mg, end):
    drug = np.full((len(anchors), len(DRUG_COLS)), np.nan, dtype=np.float32)
    for i, anchor in enumerate(anchors):
        ref = anchor.value
        if ref > end:
            continue  # Exposure after the last official episode is unknown.
        left = times.searchsorted(ref, side="left")
        right = times.searchsorted(ref, side="right")
        age = (ref - times[:left]) / 1e9
        drug[i] = [
            mg[left:right].sum(),
            mg[:left].sum(),
            age[-1] if left else np.nan,
            *_prior(age, mg[:left]),
        ]
    return drug


def _signals(path, features, support):
    raw = _read(path, features)
    times = pd.DatetimeIndex(pd.to_datetime(raw.iloc[:, 0], format="mixed"))
    if raw.empty or times.hasnans or not times.is_unique:
        raise ValueError(f"Expected unique nonmissing pEEG timestamps in {path.name}")
    # A feature becomes observable only after its forward support has elapsed.
    columns = [
        pd.Series(
            raw[name].to_numpy(np.float32),
            index=times + pd.Timedelta(seconds=support[name]),
            name=name,
        )
        for name in features
    ]
    # A missing second must leave a hole in both official and auxiliary windows.
    return pd.concat(columns, axis=1).sort_index().asfreq("s")


def _window(signals, anchor):
    grid = pd.date_range(
        anchor.ceil("s") - pd.Timedelta(seconds=L), periods=L, freq="s"
    )
    past = signals.reindex(grid).to_numpy(np.float32)
    future = signals.reindex(grid + pd.Timedelta(seconds=60)).to_numpy(np.float32)
    return past, future


def _usable(past, future):
    return np.isfinite(future).all() and np.isfinite(past).mean() >= 0.5


def _auxiliary(signals, group, logs):
    values = signals.to_numpy(np.float32)
    starts = [
        s
        for s in range(0, len(values) - (60 + L) + 1, 15)
        if _usable(values[s : s + L], values[s + 60 : s + 60 + L])
    ]
    if len(starts) > 128:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, 128).astype(int)]
    past = [values[s : s + L] for s in starts]
    future = [values[s + 60 : s + 60 + L] for s in starts]
    anchors = [signals.index[s + L] for s in starts]

    # Additional dose events retain subsecond precision in the exposure calculation.
    times, mg, end = _recording_doses(group, logs)
    used = set(anchors) | set(group.index_time)
    for anchor in pd.to_datetime(np.unique(times[mg > 0]), unit="ns"):
        if anchor in used:
            continue
        x, y = _window(signals, anchor)
        if _usable(x, y):
            past.append(x)
            future.append(y)
            anchors.append(anchor)
    return past, future, _window_drugs(anchors, times, mg, end)


def _columns(group):
    columns = json.loads(group.attrs["columns"])
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Expected distinct pEEG feature names")
    return columns


def load_training(train_dir, peeg_dir) -> Windows:
    """Build [-30, 0) and [30, 60) second windows and recording-linked auxiliaries."""
    train_dir = Path(train_dir)
    rows, drug, logs = _episodes(train_dir)
    if not {"recording_id", "index_time"}.issubset(rows):
        raise ValueError("Training episodes require recording_id and index_time")
    labels = _read(
        train_dir / "labels.csv", ["episode_id", "target_moaas", "direction_of_change"]
    )
    recordings = _read(train_dir / "recordings_info.csv", ["recording_id", "cv_fold"])
    rows = rows.merge(
        labels[["episode_id", "target_moaas", "direction_of_change"]],
        how="left",
        on="episode_id",
        validate="one_to_one",
    )
    rows = rows.merge(
        recordings[["recording_id", "cv_fold"]],
        how="left",
        on="recording_id",
        validate="many_to_one",
    )
    rows["index_time"] = pd.to_datetime(rows.index_time, format="mixed")
    if rows[["recording_id", "index_time", "cv_fold"]].isna().any().any():
        raise ValueError("Each episode needs a recording, an anchor time and a CV fold")
    if (rows.cv_fold % 1 != 0).any():
        raise ValueError("Expected integer CV folds")
    if not rows.target_moaas.isin(range(1, 6)).all():
        raise ValueError("Expected a MOAAS label from 1 to 5 for each episode")
    direction = pd.Categorical(
        rows.direction_of_change, categories=DIRECTIONS
    ).codes.astype(int)
    if (direction < 0).any():
        raise ValueError("Missing or invalid direction_of_change")

    with h5py.File(train_dir / "signals.h5", "r") as h:
        g = h["episodes"][rows.episode_id.iloc[0]]["peeg"]
        features = _columns(g)
        support = json.loads(g.attrs["forward_support_s"])
    if any(
        name not in support or not np.isfinite(support[name]) or support[name] < 0
        for name in features
    ):
        raise ValueError("Missing or invalid pEEG forward support")

    x = np.empty((len(rows), L, len(features)), dtype=np.float32)
    y = np.empty_like(x)
    extra_x, extra_y, extra_drug, extra_ids = [], [], [], []
    for rid, group in rows.groupby("recording_id"):
        if "/" in rid or "\\" in rid:
            raise ValueError("Expected a recording ID without path separators")
        signals = _signals(Path(peeg_dir) / f"{rid}_pEEG.csv", features, support)
        for i, anchor in group.index_time.items():
            x[i], y[i] = _window(signals, anchor)
        past, future, doses = _auxiliary(signals, group, logs)
        extra_x.extend(past)
        extra_y.extend(future)
        extra_drug.append(doses)
        extra_ids.extend([rid] * len(past))

    return Windows(
        x=x,
        y=y,
        drug=drug,
        record_ids=rows.recording_id.to_numpy(str),
        folds=rows.cv_fold.to_numpy(int),
        level=rows.target_moaas.to_numpy(int) - 1,
        direction=direction,
        extra_x=np.asarray(extra_x, np.float32).reshape(-1, L, len(features)),
        extra_y=np.asarray(extra_y, np.float32).reshape(-1, L, len(features)),
        extra_drug=np.concatenate(extra_drug),
        extra_ids=np.asarray(extra_ids, dtype=str),
        features=features,
    )


def load_test(test_dir, features):
    """Return episode IDs, unscaled past pEEG and doses for one official test split."""
    directory = Path(test_dir)
    split = [
        name
        for name in ("test_final", "test_feedback")
        if (directory / f"episodes_{name}.csv").is_file()
    ]
    if len(split) != 1:
        raise ValueError(
            "Expected exactly one test_final or test_feedback episode table"
        )
    rows, drug, _ = _episodes(directory, "_" + split[0])
    ids = rows.episode_id.to_numpy(str)
    x = np.empty((len(ids), L, len(features)), dtype=np.float32)
    with h5py.File(directory / f"signals_{split[0]}.h5", "r") as h:
        for i, eid in enumerate(ids):
            g = h["episodes"][eid]["peeg"]
            values = pd.DataFrame(g["values"][:], columns=_columns(g))[list(features)]
            times = g["time_s"][:]
            if times.shape != (len(values),) or not np.isfinite(times).all():
                raise ValueError("Expected one finite time per pEEG observation")
            # Last nonmissing value per feature per second, in source row order.
            x[i] = (
                values.groupby(np.floor(times)).last().reindex(range(-L, 0)).to_numpy()
            )
    return ids, x, drug
