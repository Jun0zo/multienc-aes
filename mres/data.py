"""Normalized essay tables, trait mappings and fold assignments."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ASAP_RANGES = [(2, 12), (1, 6), (0, 3), (0, 3), (0, 4), (0, 4), (2, 24), (10, 60)]
AIHUB = (
    ("org1", "org2", "org3", "org4"),
    ("cont1", "cont2", "cont3", "cont4"),
    ("exp1", "exp2", "exp3"),
)
ASAP_12 = (
    ("word_choice", "sentence_fluency", "conventions"),
    ("organization",),
    ("content",),
)


def rubric(dataset, profile):
    """Return groups in their original order, which also fixes the scorer input order."""
    if dataset == "aihub":
        return AIHUB if profile == "experiment" else (AIHUB[2], AIHUB[0], AIHUB[1])
    prompt = int(dataset[1:])
    if prompt <= 2:
        return ASAP_12
    if profile == "appendix":
        if prompt <= 6:
            return (("narrativity",), ("language",), ("prompt_adherence", "content"))
        if prompt == 7:
            return (("content", "organization"), ("style",), ("conventions",))
        return (("content", "organization"), ("voice",), ("word_choice",))
    if prompt <= 6:
        return (("narrativity",), ("prompt_adherence", "language"), ("content",))
    if prompt == 7:
        return (("style", "conventions"), ("organization",), ("content",))
    return (("voice", *ASAP_12[0]), *ASAP_12[1:])


def score_range(dataset, target):
    if dataset == "aihub":
        return 0, 3
    p = int(dataset[1:])
    if target == "total_score":
        return ASAP_RANGES[p - 1]
    return [(1, 6), (1, 6), (0, 3), (0, 3), (0, 4), (0, 4), (0, 6), (2, 12)][p - 1]


def read_table(csv, dataset, groups):
    df = pd.read_csv(csv, dtype=str, keep_default_na=False)
    aliases = {"id": "ID", "essay_id": "ID"}
    if dataset == "aihub" and "total_score" not in df:
        aliases["avg"] = "total_score"
    return normalize(df.rename(columns=aliases), dataset, groups)


def normalize(df, dataset, groups):
    if not df.columns.is_unique:
        raise ValueError("Ambiguous input columns")
    if dataset != "aihub" and "prompt" in df:
        df = df.loc[pd.to_numeric(df.prompt) == int(dataset[1:])].copy()
    scores = ["total_score", *(t for g in groups for t in g)]
    required = ["ID", "text", *scores]
    if dataset == "aihub":
        required.append("category")
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if len(df) < 5 or not df.ID.str.strip().ne("").all() or not df.ID.is_unique:
        raise ValueError("Expected at least five rows with unique nonempty IDs")
    if not df.text.astype(str).str.strip().ne("").all():
        raise ValueError("Empty essay text")
    if (
        dataset == "aihub"
        and not df.category.isin(["C1", "C2", "C3", "C4", "C5"]).all()
    ):
        raise ValueError("Expected AIHUB category C1 through C5")
    for col in scores:
        lo, hi = score_range(dataset, col)
        values = pd.to_numeric(df[col], errors="coerce")
        if not (values.between(lo, hi) & (values % 1 == 0)).all():
            raise ValueError(f"{col} must contain integer scores in [{lo}, {hi}]")
        df[col] = values.astype("int64")
    df["text"] = df.text.astype(str)
    if dataset != "aihub":
        df["prompt"] = int(dataset[1:])
        required.append("prompt")
    return df[required].sort_values("ID").reset_index(drop=True)


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def make_folds(df, seed, manifest=None):
    """Assign each essay to test once. User-supplied splits take priority."""
    if manifest is None:
        parts = [idx for _, idx in KFold(5, shuffle=True, random_state=seed).split(df)]
        return [
            Fold(
                np.sort(
                    np.concatenate(
                        [parts[j] for j in range(5) if j not in {i, (i + 1) % 5}]
                    )
                ),
                parts[(i + 1) % 5],
                parts[i],
            )
            for i in range(5)
        ]
    assignments = pd.read_csv(manifest, dtype={"ID": str}, keep_default_na=False)
    if not {"ID", "fold", "split"}.issubset(assignments.columns):
        raise ValueError("Expected manifest columns ID, fold and split")
    if set(assignments.fold) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected folds numbered 1 through 5")
    folds = []
    for i in range(1, 6):
        split = assignments.loc[assignments.fold == i].set_index("ID").split
        if not split.index.is_unique or set(split.index) != set(df.ID):
            raise ValueError(f"Fold {i} must assign every ID exactly once")
        if set(split) != {"train", "val", "test"}:
            raise ValueError(f"Fold {i} must have train, val and test partitions")
        ordered = split.loc[df.ID].to_numpy()
        folds.append(
            Fold(*(np.flatnonzero(ordered == s) for s in ("train", "val", "test")))
        )
    if not np.array_equal(
        np.sort(np.concatenate([f.test for f in folds])), np.arange(len(df))
    ):
        raise ValueError("Each essay must be tested exactly once across five folds")
    return folds


def write_manifest(df, folds, path):
    pd.concat(
        [
            pd.DataFrame({"ID": df.ID.iloc[indices], "fold": i, "split": name})
            for i, fold in enumerate(folds, 1)
            for name, indices in vars(fold).items()
        ]
    ).to_csv(path, index=False)
