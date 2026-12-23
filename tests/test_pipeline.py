import json

import pandas as pd
import pytest
import torch

from mres.__main__ import main
from mres.demo import EXAMPLES, create
from mres.experiment import CONFIGS


@pytest.mark.parametrize("longformer", [False, True])
def test_offline_pipeline(tmp_path, longformer):
    torch.set_num_threads(1)
    data = tmp_path / "data"
    out = tmp_path / "out"
    create(data, longformer)
    args = [
        "--dataset",
        "p3",
        "--csv",
        str(data / "p3.csv"),
        "--config",
        str(CONFIGS / "smoke.json"),
        "--backbone",
        str(data / "backbone"),
        "--out",
        str(out),
        "--max-length",
        "64",
        "--fold",
        "1",
        "--stage",
        "all",
        "--device",
        "cpu",
    ]
    main(args)
    split = pd.read_csv(out / "splits.csv")
    ids = set(split.loc[(split.fold == 1) & (split.split == "test"), "ID"])
    results = json.loads((out / "summary.json").read_text())
    for stage in ["m1", "m2", "m3", "m4"]:
        trial = out / "fold-1" / "total_score" / stage
        assert results[f"total_score/{stage}"]["overall"]["valid_folds"] == 1
        assert set(pd.read_csv(trial / "test.csv").ID) == ids
        assert (trial / "scorer.pt").is_file()
    with pytest.raises(FileExistsError):
        main(args)


def test_aihub_categories_and_trait_selection(tmp_path):
    torch.set_num_threads(1)
    data = tmp_path / "data"
    out = tmp_path / "out"
    create(data, dataset="aihub")
    main(
        [
            "--dataset",
            "aihub",
            "--csv",
            str(data / "aihub.csv"),
            "--config",
            str(CONFIGS / "smoke.json"),
            "--backbone",
            str(data / "backbone"),
            "--out",
            str(out),
            "--max-length",
            "64",
            "--fold",
            "1",
            "--target",
            "cont2",
            "--device",
            "cpu",
        ]
    )
    metrics = json.loads((out / "fold-1" / "cont2" / "m4" / "metrics.json").read_text())
    assert sum(r["n"] for r in metrics["test"]["categories"].values()) == 10
    assert len(json.loads((out / "fold-1" / "encoders.json").read_text())) == 11


@pytest.mark.parametrize("dataset", ["p3", "aihub"])
def test_synthetic_examples(dataset):
    table = pd.read_csv(EXAMPLES[dataset])
    assert len(table) == 50
    assert table.ID.str.startswith(f"SYN-{dataset.upper()}-").all()
    assert table.ID.is_unique and table.text.is_unique
    if dataset == "aihub":
        assert set(table.category) == {"C1", "C2", "C3", "C4", "C5"}
    else:
        assert (table.prompt == 3).all()
