"""Command-line entry points for model fitting and submission export."""

import argparse
from pathlib import Path

import torch

from .workflow import predict, train


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fit = commands.add_parser(
        "train", help="validate and refit the flow and classifier"
    )
    fit.add_argument("--train-dir", type=Path, required=True)
    fit.add_argument("--peeg-dir", type=Path, required=True)
    fit.add_argument("--fm-steps", type=int, default=1500)
    fit.add_argument("--epochs", type=int, default=100)
    infer = commands.add_parser(
        "predict", help="create submission.csv and submission.zip"
    )
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--test-dir", type=Path, required=True)
    for command in (fit, infer):
        command.add_argument(
            "--out", type=Path, required=True, help="new output directory"
        )
        command.add_argument(
            "--device",
            choices=("cpu", "cuda"),
            default="cuda" if torch.cuda.is_available() else "cpu",
        )
    options = vars(parser.parse_args(argv))
    action = options.pop("action")
    if options["out"].exists():
        parser.error("Choose a new output directory for each run")
    if options["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if action == "train":
        if min(options["fm_steps"], options["epochs"]) < 1:
            parser.error("Specify positive training budgets")
        scores = train(**options)
        print(
            f"Development MAE {scores['level_mae']:.4f}, direction macro-F1 {scores['direction_macro_f1']:.4f}"
        )
    else:
        count = predict(**options)
        print(f"Wrote {count} predictions to {options['out']}")


if __name__ == "__main__":
    main()
