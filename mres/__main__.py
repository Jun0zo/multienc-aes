"""Train and evaluate mrES using saved embeddings or a fresh set of trait encoders."""

import argparse
import json

import numpy as np

from .data import rubric
from .embeddings import input_digest, load_embeddings
from .experiment import (
    add_inputs,
    encoder_defaults,
    prepare_run,
    read_config,
    write_json,
)
from .training import train_scorer


def options(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mres", description=__doc__)
    add_inputs(parser, allow_reuse=True)
    parser.add_argument(
        "--stage", choices=["m1", "m2", "m3", "m4", "all"], default="m4"
    )
    parser.add_argument(
        "--target",
        default="total_score",
        help="Score to predict (total_score, a trait or all)",
    )
    args = parser.parse_args(argv)
    if args.encoders is None:
        encoder_defaults(parser, args)
        return args, read_config(args.config), None

    if args.check or any(
        x is not None
        for x in (args.backbone, args.max_length, args.rubric, args.manifest)
    ):
        parser.error(
            "--encoders reuses the original encoder options and split manifest"
        )
    metadata = args.encoders / "run.json"
    if not metadata.is_file() or not (args.encoders / "splits.csv").is_file():
        parser.error("--encoders needs a run directory with run.json and splits.csv")
    run = json.loads(metadata.read_text())
    if run.get("check_only") or "traits" not in run:
        parser.error("--encoders requires a training run from python -m trait_encoders")
    args.dataset = run["dataset"]
    args.rubric = run["rubric"]
    args.backbone = run["backbone"]
    args.max_length = run["max_length"]
    args.manifest = args.encoders / "splits.csv"
    args.fold = args.fold or run["fold"]
    if run["fold"] not in ("all", args.fold):
        parser.error(f"Only fold {run['fold']} was encoded")
    groups = rubric(args.dataset, args.rubric)
    if run["groups"] != [list(group) for group in groups]:
        parser.error("The rubric groups differ from the saved encoder run")
    if run["traits"] != [name for group in groups for name in group]:
        parser.error("mrES requires every trait. Train the encoders with --trait all")
    return args, read_config(args.config, defaults=run["settings"]), run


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
    args, cfg, encoder_run = options(argv)
    groups = rubric(args.dataset, args.rubric)
    traits = [name for group in groups for name in group]
    names = ["total_score", *traits]
    targets = names if args.target == "all" else [args.target]
    if not set(targets).issubset(names):
        raise ValueError(f"Choose a target from {names}")
    stages = ["m1", "m2", "m3", "m4"] if args.stage == "all" else [args.stage]
    if encoder_run:
        # Validate every selected fold before creating outputs. The tensors are
        # memory-mapped so only the current fold needs to be resident in RAM.
        digest = input_digest(args.csv, args.encoders)
        selected = range(1, 6) if args.fold == "all" else [int(args.fold)]
        saved = {
            i: load_embeddings(args.encoders, i, digest, traits, encoder_run["n"])
            for i in selected
        }
    df, folds = prepare_run(
        args,
        cfg,
        groups,
        targets=targets,
        stages=stages,
        encoder_run=str(args.encoders) if args.encoders else None,
    )
    if args.check:
        return
    if not encoder_run:
        # Only the end-to-end command needs a tokenizer and a language model.
        from trait_encoders.training import train_encoders

    results = {}
    for i, fold in folds:
        root = args.out / f"fold-{i}"
        root.mkdir()
        seed = cfg["model_seed"] + i
        print(f"Fold {i}, model seed {seed}", flush=True)
        if encoder_run:
            vectors = saved.pop(i)
        else:
            vectors = train_encoders(df, fold, traits, args, cfg, root)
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
        del vectors
    write_json(args.out / "summary.json", summarize(results))


if __name__ == "__main__":
    main()
