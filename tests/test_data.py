import numpy as np
import pandas as pd
import pytest

from mres.data import make_folds, read_table, rubric, write_manifest
from mres.prepare import prepare_asap


@pytest.mark.parametrize("profile", ["experiment", "appendix"])
@pytest.mark.parametrize("dataset", [f"p{n}" for n in range(1, 9)] + ["aihub"])
def test_rubrics_are_disjoint(dataset, profile):
    groups = rubric(dataset, profile)
    names = [name for group in groups for name in group]
    assert len(groups) == 3 and all(groups)
    assert len(names) == len(set(names))
    if dataset == "p8":
        assert len(names) == (6 if profile == "experiment" else 4)
    if dataset == "aihub":
        assert len(names) == 11


def test_splits_replay_exactly(tmp_path):
    df = pd.DataFrame({"ID": [f"{i:04}" for i in range(50)]})
    folds = make_folds(df, 42)
    path = tmp_path / "folds.csv"
    write_manifest(df, folds, path)
    replay = make_folds(df, 12, path)
    for fold, again in zip(folds, replay):
        assert [len(a) for a in vars(fold).values()] == [30, 10, 10]
        assert len(set(fold.train) | set(fold.val) | set(fold.test)) == 50
        for key, rows in vars(fold).items():
            np.testing.assert_array_equal(rows, getattr(again, key))
    assert len(set(np.concatenate([f.test for f in folds]))) == 50
    bad = pd.read_csv(path, dtype={"ID": str})
    bad.loc[0, "ID"] = bad.loc[1, "ID"]
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="exactly once"):
        make_folds(df, 42, path)


def test_repeated_test_fold_rejected(tmp_path):
    df = pd.DataFrame({"ID": [str(i) for i in range(20)]})
    path = tmp_path / "folds.csv"
    write_manifest(df, [make_folds(df, 1)[0]] * 5, path)
    with pytest.raises(ValueError, match="across five folds"):
        make_folds(df, 42, path)


def test_asap_conversion_and_missing_ids(tmp_path):
    raw = tmp_path / "raw.tsv"
    traits = tmp_path / "traits.csv"
    source = pd.DataFrame(
        {"essay_id": range(8), "essay_set": 3, "essay": "fake", "domain1_score": 2}
    )
    source.to_csv(raw, sep="\t", index=False)
    trait = pd.DataFrame(
        {
            "id": list(reversed(range(8))),
            "content": [i % 4 for i in range(8)],
            "prompt_adherence": 0,
            "narrativity": 0,
            "language": 0,
        }
    )
    trait.to_csv(traits, index=False)
    assert prepare_asap(raw, 3, traits).content.tolist() == [3, 2, 1, 0, 3, 2, 1, 0]
    for header in ("Essay ID", "EssayID"):
        original = trait.rename(
            columns={
                "id": header,
                "content": "Content",
                "prompt_adherence": "Prompt Adherence",
                "language": "Language",
                "narrativity": "Narrativity",
            }
        )
        original.to_csv(traits, index=False)
        assert prepare_asap(raw, 3, traits).content.tolist() == [3, 2, 1, 0, 3, 2, 1, 0]
    pd.concat([trait, trait.iloc[:1]]).to_csv(traits, index=False)
    with pytest.raises(ValueError, match="Duplicate essay IDs"):
        prepare_asap(raw, 3, traits)
    trait.assign(total_score=1).to_csv(traits, index=False)
    with pytest.raises(ValueError, match="disagree"):
        prepare_asap(raw, 3, traits)
    trait.iloc[1:].to_csv(traits, index=False)
    with pytest.raises(ValueError, match="IDs"):
        prepare_asap(raw, 3, traits)
    source["essay_set"] = 7
    for i in range(1, 5):
        source[f"rater1_trait{i}"] = i - 1
        source[f"rater2_trait{i}"] = 2
    source.to_csv(raw, sep="\t", index=False)
    assert prepare_asap(raw, 7).iloc[0][
        ["content", "organization", "style", "conventions"]
    ].tolist() == [2, 3, 4, 5]


def test_bad_labels_and_duplicate_ids(tmp_path):
    path = tmp_path / "sample.csv"
    frame = pd.DataFrame(
        {
            "id": range(5),
            "text": "sample",
            "total_score": 0,
            "content": 0,
            "prompt_adherence": 0,
            "language": 0,
            "narrativity": 1.5,
        }
    )
    frame.to_csv(path, index=False)
    groups = rubric("p3", "experiment")
    with pytest.raises(ValueError, match="narrativity"):
        read_table(path, "p3", groups)
    frame["narrativity"] = 0
    frame.loc[0, "id"] = 1
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="unique"):
        read_table(path, "p3", groups)
