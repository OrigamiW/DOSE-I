# Auxiliary models for DOSE-I

[DOSE-I](../README.md) · [Simplified Chinese](README.zh-CN.md)

This package fits the auxiliary classifiers for one recording-disjoint split and combines their predictions with a supplied five-class neural posterior. It also provides the four PK covariates for a neural classifier. Neural training, episode extraction and competition scoring sit outside this package.

## Run a synthetic example

Run from the repository root with NumPy, SciPy and scikit-learn installed.

```python
import numpy as np
from extensions import DIRECTIONS, Episodes, decode_levels, fit_auxiliaries

rng = np.random.default_rng(42)


def batch(start, n):
    dose = rng.uniform(size=(n, 9))
    dose[::2, 0] = 0
    return Episodes(
        recordings=start + np.arange(n) // 3,
        peeg=rng.normal(size=(n, 30, 40)),
        doses=dose,
        pk=rng.uniform(size=(n, 4)),
        signals=rng.normal(size=(n, 54)),
    )


train, heldout = batch(0, 60), batch(100, 6)
levels = np.arange(60) % 5
directions = np.arange(60) % 3
aux = fit_auxiliaries(train, heldout, levels, directions)
neural = rng.dirichlet(np.ones(5), size=6)
prob = aux.fuse(neural)
grades = decode_levels(prob, aux.dose)
changes = np.asarray(DIRECTIONS)[aux.direction.argmax(axis=1)]
```

The example uses simulated waveform summaries and neural probabilities. The tests exercise waveform extraction on sampled signals and fit the complete auxiliary ensemble.

```bash
python -m unittest discover -s extensions/tests -v
```

## Input contract

Use the same row order for all arrays within each partition. Pass only training labels. Fit each fold separately.

| Input | Shape | Meaning |
| --- | --- | --- |
| `recordings` | N | Recording IDs. An ID may occur in only one partition. |
| `peeg` | N × 30 × 40 | One observation per second over [−30, 0). The default order is `PEEG_COLUMNS`. Pass `columns=` for a permutation shared by both partitions. |
| `doses` | N × 9 | Raw index dose, cumulative prior dose, seconds since the preceding dose, prior count, preceding dose, total in the last 120 s, then three decayed totals with 30, 120 and 600 s half-lives. |
| `pk` | N × 4 | Raw Eleveld states x1, x2, x3 and xeo at time zero. |
| `signals` | N × 54 | Optional stacked rows from `waveform_features(eeg_time, eeg, pleth_time, pleth)`. Omit for both partitions to stop after signature fusion. |
| `levels`, `directions` | N train | Integer level indices 0–4 and optional direction indices 0–2 in `DIRECTIONS` order. |
| `neural` | N held out × 5 | Probabilities in ascending grade order, averaged over generated trajectories. |

Represent missing measurements with NaN. The index dose must be finite. Each pEEG, dose and PK column needs at least one finite training observation. The waveform models need both index-dose groups in training. The neural helper `pk_covariates(train.pk, heldout.pk)` returns training and held-out arrays after log1p, training-fold standardization, clipping at ±8 and zero filling. Append these four features to the classifier covariates before fitting a PK-conditioned head.

## Prediction rule

1. Fit a 160-tree dose classifier and mix its level probabilities with the neural probabilities in a 1:3 ratio. An independent 160-tree direction classifier also uses raw PK states and median pEEG features.
2. Fit both path experts on the whole training fold. For positive index doses, mix in 25% from a 300-tree classifier using seven pEEG groups, signed areas, increments and lead–lag variation. For zero doses, mix in 50% from kernel ridge regression using six whitened principal components and a time channel over the full and two overlapping subwindows.
3. With waveform inputs, fit three kernel models weighted by the square root of each episode’s recording- and dose-balanced scoring weight. Add one quarter of the difference between the EEG/pleth and covariate-only posteriors. Clip the first four cumulative probabilities to [0, 1], take the running maximum and difference back to class probabilities.
4. For zero doses only, mix in 25% from the model that also uses pulse templates. Decode the first grade whose cumulative probability reaches 0.475 for positive doses or 0.5 for zero doses. Returned grades run from 1 to 5.

Waveform timestamps are increasing seconds in [−30, 0) at 125 Hz. EEG accepts one or several channels, pleth accepts one. The extractor summarizes five-second EEG and ten-second pleth segments. It rescales individual beats to 64 samples and retains 16 points from the median accepted beat. Unusable segments and templates yield missing values. Pass empty time and value arrays for an absent waveform.

Dense ridge solves use quadratic memory and cubic time in the training episode count. The synthetic checks cover implementation behavior and split isolation. Reproducing a competition run requires the original inputs and corresponding neural posteriors.
