"""Fine-tune trait encoders and save their frozen CLS embeddings for mrES."""

import argparse

from mres.data import rubric
from mres.embeddings import input_digest, save_embeddings
from mres.experiment import add_inputs, encoder_defaults, prepare_run, read_config


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m trait_encoders", description=__doc__
    )
    add_inputs(parser)
    parser.add_argument(
        "--trait", default="all", help="One rubric trait, or all (required for mrES)"
    )
    args = parser.parse_args(argv)
    encoder_defaults(parser, args)
    cfg = read_config(args.config)
    groups = rubric(args.dataset, args.rubric)
    traits = [name for group in groups for name in group]
    if args.trait != "all":
        if args.trait not in traits:
            parser.error(f"Choose --trait from {traits} or all")
        traits = [args.trait]
    df, folds = prepare_run(args, cfg, groups, traits=traits)
    if args.check:
        return
    from .training import train_encoders

    digest = input_digest(args.csv, args.out)
    for i, fold in folds:
        root = args.out / f"fold-{i}"
        root.mkdir()
        print(f"Fold {i}", flush=True)
        vectors = train_encoders(df, fold, traits, args, cfg, root)
        save_embeddings(root, i, digest, vectors)
        del vectors


if __name__ == "__main__":
    main()
