# DOSE-I · Forecasting responsiveness under propofol

[Simplified Chinese](README.zh-CN.md) · [ICASSP 2027 Grand Challenge](https://safe-ai-research.github.io/DOSE-I-Challenge/)

The best of three submissions scored **0.6863 recording-balanced MAE**. It used 30 seconds of processed EEG (pEEG) and propofol dosing history to predict the MOAA/S responsiveness level (1–5) roughly one minute later, along with the direction of change.

## Results

| Challenge submission | MOAA/S MAE ↓ |
| --- | ---: |
| Conditional flow matching + bidirectional GRU (BiGRU) | **0.6863** |
| Added Eleveld pharmacokinetic states, ExtraTrees and path signatures | 0.6990 |
| Extended the ensemble with pulse templates for zero-dose episodes | 0.6916 |

The challenge averages absolute errors within each recording, then across recordings in each dose group. Positive-dose and matched zero-dose groups receive equal weight.

### 46 runs of five-fold cross-validation

I retrained all three models under the same protocol and ran five-fold cross-validation 46 times. In each run, I kept all episodes from a recording in the same fold. I then pooled the held-out predictions from all five folds and computed MAE using the challenge scoring rules.

**The second and third models had lower MAE than the first in every run. On the final test set, the first model had the lowest MAE.**

I think part of the explanation is that every run covered the same 1,324 episodes from 169 recordings. Suppose the first model always predicts level 4 for an episode with a true level of 5, and the third model always gets it right. That same correction lowers the third model’s error in every run, regardless of which fold contains the episode. New recordings may have fewer cases like it.

I compared the second and third models’ predictions episode by episode. On some zero-dose episodes, the third model predicted a higher level than the second, raising the prediction to 4 or 5.

- **Local validation.** In six runs grouped by recording ID or signal features, these increases accounted for **about 58%** of the drop in MAE from the second model to the third.
- **Final test.** The two models gave different predictions for 21 of 400 episodes. **Only one** involved such an increase, from 4 to 5.

### Development results for the first model

The first model reached **0.6485 MAE** and **0.5465 direction macro-F1** across 795 held-out episodes pooled from folds 0, 1 and 2. These folds also guided epoch selection. Of the 128 level-5 episodes, the model correctly classified 51 and predicted level 4 for 49.

![Development confusion matrix with true MOAA/S levels in rows and predictions in columns. Each cell shows a count and a row percentage.](results/validation.png)

## How the model works

1. **Align the input.** Shift each of the 40 pEEG features to the time it becomes available. Pair the preceding 30 seconds with nine dose features, including the index dose and totals calculated with half-lives of 30, 120 and 600 seconds. Masks distinguish missing values from zeros.
2. **Generate plausible futures.** Conditional flow matching learns to transform noise into pEEG trajectories for seconds 30–60 after the index time. A Hungarian assignment pairs noise and target paths within each minibatch using both trajectory distance and the pooled pEEG context. Continuous recordings provide extra training windows at 15-second intervals and at dose events. Each fold uses only training recordings for these windows and for normalization.
3. **Predict responsiveness.** The level head uses a BiGRU encoding of the generated trajectory and the dose features. The direction head also reads the observed past. At inference, the model averages probabilities across 32 generated trajectories, then takes the median level and the most likely direction. Inference requires only past pEEG and known doses.

The command-line workflow trains and runs the first model. The [extension modules](extensions/README.md) provide separate feature extractors, auxiliary models and probability fusion for the later experiments. Their example uses synthetic inputs and supplied neural probabilities.

## Run the neural model

Use Python 3.11 or 3.12 and a new output directory for each run. The command selects CUDA when available. Run commands from the repository root. The [challenge page](https://safe-ai-research.github.io/DOSE-I-Challenge/) describes data access. Raw recordings and challenge files are distributed separately.

| Directory | Required files |
| --- | --- |
| `data/train/` | `episodes.csv`, `labels.csv`, `recordings_info.csv`, `propofol_history.csv`, `signals.h5` |
| `data/peeg/` | One continuous `<recording_id>_pEEG.csv` per training recording |
| `data/test_final/` | `episodes_test_final.csv`, `propofol_history_test_final.csv`, `signals_test_final.h5` |

```bash
python -m pip install -r requirements.txt
python -m dose train --train-dir data/train --peeg-dir data/peeg --out runs/fit
python -m dose predict --checkpoint runs/fit/model.pt --test-dir data/test_final --out runs/final
```

Training holds out folds 0, 1 and 2 in turn, then refits on all training recordings using the median of the three best classifier epoch counts. Prediction writes `submission.csv` and `submission.zip` to `runs/final/` in episode-table order. For the feedback split, point `--test-dir` at the directory containing the corresponding `test_feedback` files.

## Tests

Both suites run on synthetic examples without challenge data.

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s extensions/tests -v
```
