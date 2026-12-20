#!/usr/bin/env python3
"""CLI runner for P³M, CAST, LogicST baselines and leak-free active-audit manifests."""

import argparse
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Set before importing torch or initializing CUDA for deterministic execution.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def parse_budget(value):
    if "." not in value and "e" not in value.lower():
        number = int(value)
        if number > 1:
            return number
    number = float(value)
    if not math.isfinite(number) or not 0 < number <= 1:
        raise argparse.ArgumentTypeError(
            "budget must be a fraction in (0, 1] or an integer count > 1"
        )
    return number


def build_parser():
    import torch
    from src import baseline_runners as runners
    from src.active_audit import DEFAULT_SEEDS

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    paths.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    paths.add_argument("--manifest-path", type=Path,
                       help="optional manifest JSON (defaults to data-dir/audit_manifests.json)")
    paths.add_argument("--audit-seed", type=int, default=1337)

    compute = argparse.ArgumentParser(add_help=False)
    compute.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    train_common = argparse.ArgumentParser(add_help=False, parents=[paths, compute])
    train_common.add_argument("--dev-track", choices=runners.DEV_TRACKS, default="audit_split_dev")
    train_common.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    train_common.add_argument("--output-dir", type=Path, required=True)
    train_common.add_argument("--seed", type=int, default=1337)
    train_common.add_argument("--budget", type=float, default=0.0,
                              help="0.0 for original-only, or paired audit fraction")
    train_common.add_argument("--model-name-or-path", "--model", default="bert-base-cased")
    train_common.add_argument("--init-checkpoint", type=Path,
                              help="optional verified atlop_orig warm_start.pt checkpoint")
    train_common.add_argument("--max-seq-length", type=positive_int, default=1024)
    train_common.add_argument("--epochs", type=positive_int, default=10)
    train_common.add_argument("--max-updates", type=positive_int,
                              help="override the epoch update schedule")
    train_common.add_argument("--grad-accum", type=positive_int, default=8)
    train_common.add_argument("--encoder-lr", type=float,
                              help="auto by backbone unless overridden")
    train_common.add_argument("--head-lr", type=float, default=1e-4)
    train_common.add_argument("--weight-decay", type=float, default=0.01)
    train_common.add_argument("--warmup-ratio", type=float, default=0.06)
    train_common.add_argument("--grad-clip", type=float, default=1.0)
    train_common.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    train_common.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction,
                              default=True)
    train_common.add_argument("--audit-oversample", type=float, default=1.0)
    train_common.add_argument("--max-pred-per-pair", type=positive_int, default=4)
    train_common.add_argument("--select-last", action="store_true",
                              help="evaluate only the final checkpoint")
    train_common.add_argument("--defer-eval", action="store_true",
                              help="skip primary dev evaluation during training")
    train_common.add_argument("--eval-dev-clean", action="store_true",
                              help="also evaluate best.pt on dev_clean_499")

    # 1. P³M
    p3m = commands.add_parser("p3m", parents=[train_common],
                              help="train P³M (AAAI 2024) on 0%% or paired audit budget")
    p3m.add_argument("--dropout-rate", type=float, default=0.2)
    p3m.add_argument("--prior-multiple", type=float, default=3.0)
    p3m.add_argument("--positive-dropout", action=argparse.BooleanOptionalAction, default=True)
    p3m.add_argument("--mixup-rate", type=float, default=0.05)
    p3m.add_argument("--mixup-alpha", type=float, default=1.0)
    p3m.add_argument("--p3m-scale", type=float, default=10.0)
    p3m.add_argument("--p3m-beta", type=float, default=0.0)
    p3m.add_argument("--p3m-gamma", type=float, default=1.0)
    p3m.set_defaults(handler=runners.run_p3m)

    # 2. CAST
    cast = commands.add_parser("cast", parents=[train_common],
                               help="train CAST (ACL 2023) dual-student iterative self-training")
    cast.add_argument("--cast-rounds", type=positive_int, default=2)
    cast.add_argument("--cast-beta", type=float, default=1.0)
    cast.add_argument("--cast-student-updates", type=positive_int,
                      help="override updates per half-pool student in each CAST round")
    cast.set_defaults(handler=runners.run_cast)

    # 3. LogicST
    logicst = commands.add_parser("logicst", parents=[train_common],
                                  help="train LogicST (EMNLP 2024) logic-rule self-training")
    logicst.add_argument("--min-rule-support", type=positive_int, default=3)
    logicst.add_argument("--min-rule-confidence", type=float, default=0.8)
    logicst.add_argument("--logic-warmup-epochs", type=nonnegative_int, default=None)
    logicst.add_argument("--margin-ema", type=float, default=0.01)
    logicst.add_argument("--logic-tau", type=float, default=0.0)
    logicst.add_argument("--logic-gamma", type=float, default=2.0)
    logicst.add_argument("--beam-width", type=positive_int, default=20)
    logicst.add_argument("--max-flips", type=nonnegative_int, default=32)
    logicst.set_defaults(handler=runners.run_logicst)

    # 4. Active Audit Manifest Builder
    active = commands.add_parser(
        "build-active-manifests", parents=[paths, compute],
        help="build leak-free active_ht and doremi manifests from a 0%%-revision atlop_orig checkpoint",
    )
    active.add_argument("--checkpoint", type=Path, action="append", required=True,
                        help="frozen atlop_orig warm_start.pt checkpoint (repeatable for ensemble)")
    active.add_argument("--output-dir", type=Path, required=True)
    active.add_argument("--dev-track", choices=("audit_split_dev", "zero_extra_dev"),
                        default="audit_split_dev")
    active.add_argument("--model-name-or-path", "--model", default=None,
                        help="override backbone path stored in checkpoint config")
    active.add_argument("--max-seq-length", type=positive_int, default=None)
    active.add_argument("--budgets", nargs="+", type=parse_budget,
                        default=[0.01, 0.02, 0.05, 0.10, 0.20])
    active.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    active.add_argument("--seed", type=int, default=1337,
                        help="deterministic MC-dropout scoring seed")
    active.add_argument("--mc-passes", type=positive_int, default=5)
    active.add_argument("--top-k", type=positive_int, default=10)
    active.add_argument("--cross-weight", type=float, default=1.0)
    active.add_argument("--tail-weight", type=float, default=1.0)
    active.add_argument("--pi-min", type=float, default=0.0,
                        help="minimum required inclusion probability for available active_ht budgets")
    active.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    active.set_defaults(handler=runners.build_active_manifests)

    # 5. Evaluator
    evaluate = commands.add_parser("eval", parents=[paths, compute],
                                   help="evaluate a saved baseline checkpoint on an authorized split")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--eval-split", choices=runners.EVAL_SPLITS)
    evaluate.add_argument("--dev-track", choices=runners.DEV_TRACKS)
    evaluate.add_argument("--output-dir", type=Path)
    evaluate.set_defaults(handler=runners.evaluate_baseline)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "budget") and not 0 <= args.budget <= 1:
        parser.error("--budget must be in [0, 1]")
    if hasattr(args, "warmup_ratio") and not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be in [0, 1)")
    if hasattr(args, "audit_oversample") and args.audit_oversample < 1.0:
        parser.error("--audit-oversample must be >= 1.0")
    if args.command == "p3m":
        if not 0 <= args.dropout_rate < 1:
            parser.error("--dropout-rate must be in [0, 1)")
        if args.prior_multiple <= 0:
            parser.error("--prior-multiple must be > 0")
    if args.command == "cast" and args.cast_beta < 0:
        parser.error("--cast-beta must be >= 0")
    if args.command == "logicst":
        if not 0 <= args.min_rule_confidence <= 1:
            parser.error("--min-rule-confidence must be in [0, 1]")
        if args.logic_gamma <= 0:
            parser.error("--logic-gamma must be > 0")
    if args.command == "build-active-manifests":
        if args.mc_passes < 2 and len(args.checkpoint) < 2:
            parser.error("--mc-passes must be >= 2 when scoring with a single checkpoint")
        if not 0 <= args.pi_min <= 1:
            parser.error("--pi-min must be in [0, 1]")
    return args.handler(args)


if __name__ == "__main__":
    main()
