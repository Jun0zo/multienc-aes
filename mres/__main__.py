"""Run mrES from a normalized essay table."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import make_folds, read_table, rubric, write_manifest
from .encoders import encode
from .training import train_scorer

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument(
        "--dataset", choices=[f"p{i}" for i in range(1, 9)] + ["aihub"], required=True
    )
    p.add_argument("--out", type=Path, required=True, help="New run directory")
    p.add_argument("--config", type=Path, default=CONFIGS / "hierarchical.json")
    p.add_argument("--backbone", help="Hugging Face model ID or local model directory")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--rubric", choices=["experiment", "appendix"], default="experiment")
    p.add_argument("--manifest", type=Path, help="Fixed split CSV with ID,fold,split")
    p.add_argument("--fold", choices=["1", "2", "3", "4", "5", "all"], default="all")
    p.add_argument("--stage", choices=["m1", "m2", "m3", "m4", "all"], default="m4")
    p.add_argument(
        "--target", default="total_score", help="total_score, a trait column or all"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--check", action="store_true", help="Validate data and write splits only"
    )
    args = p.parse_args(argv)
    if not args.backbone:
        args.backbone = (
            "klue/roberta-base" if args.dataset == "aihub" else "roberta-base"
        )
    if args.max_length < 4:
        p.error("--max-length must be at least 4")
    return args


def read_config(path):
    cfg = json.loads(path.read_text())
    keys = json.loads((CONFIGS / "hierarchical.json").read_text()).keys()
    if cfg.keys() != keys:
        raise ValueError(f"Check config fields: {cfg.keys() ^ keys}")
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


def summarize(results):
    summary = {}
    for key, rows in results.items():
        items = {"overall": [r["test"] for r in rows]}
        for category in sorted(
            {c for r in rows for c in r["test"].get("categories", {})}
        ):
            items[category] = [r["test"]["categories"].get(category, {}) for r in rows]
        summary[key] = {}
        for name, metrics in items.items():
            scores = [m["qwk"] for m in metrics if m.get("qwk") is not None]
            summary[key][name] = {
                "valid_folds": len(scores),
                "mean_qwk": float(np.mean(scores)) if scores else None,
                "std_qwk": float(np.std(scores)) if scores else None,
            }
    return summary


def main(argv=None):
    args = options(argv)
    cfg = read_config(args.config)
    groups = rubric(args.dataset, args.rubric)
    names = ["total_score", *(name for group in groups for name in group)]
    targets = names if args.target == "all" else [args.target]
    if not set(targets).issubset(names):
        raise ValueError(f"Choose a target from {names}")
    stages = ["m1", "m2", "m3", "m4"] if args.stage == "all" else [args.stage]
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
        "targets": targets,
        "stages": stages,
        "fold": args.fold,
        "n": len(df),
        "fixed_splits": args.manifest is not None,
        "check_only": args.check,
        "device": args.device,
    }
    write_json(args.out / "run.json", metadata)
    print(
        f"Validated {len(df)} essays, {len(names) - 1} traits and {len(folds)} folds.",
        flush=True,
    )
    if args.check:
        return
    results = {}
    for i, fold in enumerate(folds, 1):
        if args.fold not in ("all", str(i)):
            continue
        root = args.out / f"fold-{i}"
        root.mkdir()
        seed = cfg["model_seed"] + i
        print(f"Fold {i}, model seed {seed}", flush=True)
        vectors, encoder_stats = encode(
            df,
            fold,
            groups,
            args.dataset,
            args.backbone,
            args.max_length,
            cfg,
            args.device,
            cfg["encoder_seed"],
            root,
        )
        write_json(root / "encoders.json", encoder_stats)
        for target in targets:
            for stage in stages:
                key = f"{target}/{stage}"
                trial = root / key
                trial.mkdir(parents=True)
                outcome = train_scorer(
                    df,
                    fold,
                    vectors,
                    groups,
                    args.dataset,
                    target,
                    stage,
                    cfg,
                    args.device,
                    seed,
                    trial,
                )
                outcome["fold"] = i
                results.setdefault(key, []).append(outcome)
                write_json(trial / "metrics.json", outcome)
                print(f"Fold {i} {key} test QWK {outcome['test']['qwk']}", flush=True)
    write_json(args.out / "summary.json", summarize(results))


if __name__ == "__main__":
    main()
