#!/usr/bin/env python3
"""Run paired DocRED experiments and score frozen predictions."""

import argparse
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Set this before importing torch or initializing CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    import torch

    from src import train as experiment

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    paths.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    paths.add_argument("--audit-seed", type=int, default=1337)

    inputs = argparse.ArgumentParser(add_help=False, parents=[paths])
    inputs.add_argument("--dev-track", choices=experiment.DEV_TRACKS, default="zero_extra_dev")
    inputs.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    inputs.add_argument("--seed", type=int, default=1337)
    inputs.add_argument("--budget", type=float, default=0.10, help="fraction of the paired pool")
    inputs.add_argument("--model-tag", default="bert-base-cased")

    compute = argparse.ArgumentParser(add_help=False)
    compute.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    optimizer = argparse.ArgumentParser(add_help=False, parents=[inputs, compute])
    optimizer.add_argument("--model-name-or-path", "--model", default="bert-base-cased")
    optimizer.add_argument("--max-seq-length", type=positive_int, default=1024)
    optimizer.add_argument("--epochs", type=positive_int, default=10)
    optimizer.add_argument("--max-updates", type=positive_int, help="override the epoch schedule")
    optimizer.add_argument("--grad-accum", type=positive_int, default=8)
    optimizer.add_argument("--encoder-lr", type=float, help="auto by backbone unless overridden")
    optimizer.add_argument("--head-lr", type=float, default=1e-4)
    optimizer.add_argument("--weight-decay", type=float, default=0.01)
    optimizer.add_argument("--warmup-ratio", type=float, default=0.06)
    optimizer.add_argument("--grad-clip", type=float, default=1.0)
    optimizer.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    optimizer.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True)

    oof = commands.add_parser("train-oof-teachers", parents=[optimizer],
                              help="train five original-label teachers and cache held-out features")
    oof.add_argument("--pair-emb-dim", type=positive_int, default=32)
    oof.set_defaults(handler=experiment.train_oof_teachers)

    audit_teachers = commands.add_parser(
        "train-audit-teachers", parents=[optimizer],
        help="fine-tune five audit teachers and cache held-out probabilities",
    )
    audit_teachers.add_argument("--init-checkpoint", type=Path, required=True)
    audit_teachers.add_argument("--temperature", type=float, default=1.0)
    audit_teachers.add_argument("--output-dir", type=Path)
    audit_teachers.set_defaults(handler=experiment.train_audit_teachers)

    imputer = commands.add_parser("fit-imputer", parents=[inputs],
                                  help="fit and cache fold-specific audit imputations")
    imputer.add_argument("--margin-core", type=float, default=6.0)
    imputer.add_argument("--margin-tail", type=float, default=2.0)
    imputer.set_defaults(handler=experiment.fit_imputer)

    train = commands.add_parser("train", parents=[optimizer], help="train one experimental variant")
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--variant", choices=experiment.VARIANTS, required=True)
    train.add_argument("--init-checkpoint", type=Path)
    train.add_argument("--imputer-dir", type=Path)
    train.add_argument("--save-update", type=positive_int, help="save warm_start.pt at this update")
    train.add_argument("--audit-oversample", type=float, default=4)
    train.add_argument("--neg-weight", type=float, default=0.5)
    train.add_argument("--margin-core", type=float, default=6.0)
    train.add_argument("--margin-tail", type=float, default=2.0)
    train.add_argument("--bounded-margin", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--bce-pos-weight", type=float, default=1.0)
    train.add_argument("--lambda-g", type=float, default=0.25)
    train.add_argument("--ctrl-beta", type=float, default=0.05)
    train.add_argument("--atgl-alpha", type=float, default=16.5)
    train.add_argument("--max-pred-per-pair", type=positive_int, default=4)
    train.add_argument("--select-last", action="store_true", help="score only the final checkpoint")
    train.add_argument("--defer-eval", action="store_true", help="leave scoring to the eval command")
    train.set_defaults(handler=experiment.train)

    scoring = argparse.ArgumentParser(add_help=False, parents=[paths])
    scoring.add_argument("--eval-split", choices=experiment.EVAL_SPLITS)
    scoring.add_argument("--dev-track", choices=experiment.DEV_TRACKS)

    evaluate = commands.add_parser("eval", parents=[scoring, compute],
                                   help="score a frozen checkpoint on an authorized split")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--output-dir", type=Path)
    evaluate.set_defaults(handler=experiment.evaluate)

    compare = commands.add_parser("compare", parents=[scoring],
                                  help="compare prediction directories with paired document bootstrap")
    compare.add_argument("predictions_a", type=Path)
    compare.add_argument("predictions_b", type=Path)
    compare.add_argument("--n-resamples", type=positive_int, default=10000)
    compare.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    compare.set_defaults(handler=experiment.compare)

    args = parser.parse_args()
    if args.command == "train-audit-teachers" and args.max_updates is None:
        args.max_updates = 724
    if hasattr(args, "budget") and not 0 <= args.budget <= 1:
        parser.error("--budget must be between 0 and 1")
    if hasattr(args, "warmup_ratio") and not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be in [0, 1)")
    if args.command == "train" and not (
        args.audit_oversample >= 1 and 0 <= args.neg_weight <= 1
        and args.margin_core >= 0 and args.margin_tail > 0
    ):
        parser.error("invalid audit oversampling, negative weight, or margin bounds")
    if args.command == "train":
        if args.bounded_margin is None:
            args.bounded_margin = args.variant != "soft_bce_paired"
        if not math.isfinite(args.bce_pos_weight) or args.bce_pos_weight <= 0:
            parser.error("--bce-pos-weight must be finite and > 0")
        if not math.isfinite(args.lambda_g) or args.lambda_g < 0:
            parser.error("--lambda-g must be finite and >= 0")
        if not math.isfinite(args.ctrl_beta) or args.ctrl_beta < 0:
            parser.error("--ctrl-beta must be finite and >= 0")
        if not math.isfinite(args.atgl_alpha) or args.atgl_alpha <= 0:
            parser.error("--atgl-alpha must be finite and > 0")
    args.handler(args)


if __name__ == "__main__":
    main()
