"""Data, configuration and fold handling shared by both training commands."""

import json
from pathlib import Path

import numpy as np
import torch

from .data import make_folds, read_table, write_manifest

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def add_inputs(parser, *, allow_reuse=False):
    parser.add_argument("--csv", type=Path, required=True, help="Normalized essay CSV")
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    parser.add_argument("--config", type=Path, help="Training configuration JSON")
    parser.add_argument("--fold", choices=["1", "2", "3", "4", "5", "all"])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    if allow_reuse:
        source.add_argument(
            "--encoders", type=Path, help="Reuse a completed trait_encoders run"
        )
    source.add_argument(
        "--dataset",
        choices=[f"p{i}" for i in range(1, 9)] + ["aihub"],
        help="Train trait encoders from the CSV",
    )
    options = parser.add_argument_group("Encoder training options")
    options.add_argument(
        "--backbone", help="Hugging Face model ID or local model directory"
    )
    options.add_argument("--max-length", type=int)
    options.add_argument("--rubric", choices=["experiment", "appendix"])
    options.add_argument(
        "--manifest", type=Path, help="Fixed split CSV with ID,fold,split"
    )
    options.add_argument(
        "--check", action="store_true", help="Validate data and write splits only"
    )


def encoder_defaults(parser, args):
    if args.backbone is None:
        args.backbone = (
            "klue/roberta-base" if args.dataset == "aihub" else "roberta-base"
        )
    if args.max_length is None:
        args.max_length = 512
    if args.max_length < 4:
        parser.error("--max-length must be at least 4")
    args.rubric = args.rubric or "experiment"
    args.fold = args.fold or "all"


def read_config(path=None, *, defaults=None):
    default_cfg = json.loads((CONFIGS / "hierarchical.json").read_text())
    cfg = json.loads(path.read_text()) if path else (defaults or default_cfg)
    if cfg.keys() != default_cfg.keys():
        raise ValueError(f"Check config fields: {cfg.keys() ^ default_cfg.keys()}")
    for k in (
        "encoder_epochs",
        "scorer_epochs",
        "encoder_batch_size",
        "accumulation_steps",
        "scorer_batch_size",
        "patience",
    ):
        if not isinstance(cfg[k], int) or cfg[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    if not 0 <= cfg["contrastive_weight"] <= 1 or not 0 <= cfg["dropout"] < 1:
        raise ValueError("Invalid contrastive weight or dropout")
    return cfg


def prepare_run(args, cfg, groups, **details):
    df = read_table(args.csv, args.dataset, groups)
    folds = make_folds(df, cfg["split_seed"], args.manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    write_manifest(df, folds, args.out / "splits.csv")
    metadata = {
        "settings": cfg,
        "backbone": args.backbone,
        "max_length": args.max_length,
        "dataset": args.dataset,
        "rubric": args.rubric,
        "groups": groups,
        "fold": args.fold,
        "n": len(df),
        "fixed_splits": args.manifest is not None,
        "check_only": args.check,
        "device": args.device,
        **details,
    }
    write_json(args.out / "run.json", metadata)
    print(
        f"Validated {len(df)} essays, {sum(map(len, groups))} traits and {len(folds)} folds.",
        flush=True,
    )
    selected = [
        (i, fold) for i, fold in enumerate(folds, 1) if args.fold in ("all", str(i))
    ]
    return df, selected
