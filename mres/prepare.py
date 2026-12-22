"""Convert ASAP source tables to a single prompt CSV using essay IDs."""

import argparse
from pathlib import Path

import pandas as pd

from .data import normalize, rubric

RATER_COLUMNS = {
    7: ["content", "organization", "style", "conventions"],
    8: [
        "content",
        "organization",
        "voice",
        "word_choice",
        "sentence_fluency",
        "conventions",
    ],
}


def prepare_asap(raw, prompt, traits=None, encoding="latin-1"):
    source = pd.read_csv(
        raw, sep="\t", encoding=encoding, dtype={"essay_id": str}, keep_default_na=False
    )
    subset = source.loc[source.essay_set == prompt].rename(
        columns={
            "essay_id": "ID",
            "essay": "text",
            "domain1_score": "total_score",
            "essay_set": "prompt",
        }
    )
    dataset = f"p{prompt}"
    groups = rubric(dataset, "experiment")
    if prompt in RATER_COLUMNS:
        if traits is not None:
            raise ValueError("P7 and P8 use the two rater columns from the TSV")
        for n, name in enumerate(RATER_COLUMNS[prompt], 1):
            subset[name] = sum(
                pd.to_numeric(subset[f"rater{r}_trait{n}"]) for r in (1, 2)
            )
    else:
        if traits is None:
            raise ValueError("Provide an ASAP++ trait CSV for P1 through P6")
        extra = pd.read_csv(traits, dtype=str, keep_default_na=False)
        # ASAP++ uses both EssayID and Essay ID, with spaces in trait names.
        extra.columns = (
            extra.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
        )
        extra = extra.rename(columns={"id": "ID", "essay_id": "ID", "essayid": "ID"})
        if not extra.columns.is_unique or "ID" not in extra:
            raise ValueError("Expected one essay ID column and distinct trait headers")
        if "prompt" in extra:
            extra = extra.loc[pd.to_numeric(extra.prompt) == prompt]
        names = [t for g in groups for t in g]
        if not extra.ID.is_unique:
            raise ValueError(
                "Duplicate essay IDs in the trait annotations. Check the source edition."
            )
        if set(subset.ID) != set(extra.ID):
            raise ValueError("Trait annotation IDs must match this prompt exactly")
        if "total_score" in extra:
            annotated = extra.set_index("ID").loc[subset.ID, "total_score"]
            if not (
                pd.to_numeric(annotated).to_numpy() == subset.total_score.to_numpy()
            ).all():
                raise ValueError("The two editions disagree on holistic scores")
        subset = subset.merge(extra[["ID", *names]], on="ID", validate="one_to_one")
    return normalize(subset, dataset, groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--prompt", type=int, choices=range(1, 9), required=True)
    parser.add_argument("--traits", type=Path)
    parser.add_argument("--encoding", default="latin-1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    df = prepare_asap(args.raw, args.prompt, args.traits, args.encoding)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(args.out, index=False, mode="x")
    print(f"Prepared {len(df)} essays for P{args.prompt}")


if __name__ == "__main__":
    main()
