"""The scorer must reuse exactly the trait vectors from its own fold."""

import json
import shutil

import pandas as pd
import pytest
import torch

from mres.__main__ import main as score
from mres.demo import create
from mres.embeddings import load_embeddings, save_embeddings
from mres.experiment import CONFIGS
from trait_encoders.__main__ import main as encode


@pytest.fixture
def p3(tmp_path):
    torch.set_num_threads(1)
    data = tmp_path / "data"
    create(data)
    return [
        "--dataset",
        "p3",
        "--csv",
        str(data / "p3.csv"),
        "--config",
        str(CONFIGS / "smoke.json"),
        "--backbone",
        str(data / "backbone"),
        "--max-length",
        "64",
        "--device",
        "cpu",
        "--fold",
        "2",
    ]


def reuse(tmp_path, out="scorer"):
    return [
        "--encoders",
        str(tmp_path / "encoders"),
        "--csv",
        str(tmp_path / "data" / "p3.csv"),
        "--device",
        "cpu",
        "--out",
        str(tmp_path / out),
    ]


def test_saved_embeddings_match_end_to_end(tmp_path, p3):
    integrated = tmp_path / "both"
    encoders = tmp_path / "encoders"
    scorer = tmp_path / "scorer"
    score([*p3, "--out", str(integrated), "--target", "all"])
    encode([*p3, "--out", str(encoders)])
    fold = encoders / "fold-2"
    assert not list(encoders.rglob("scorer.pt"))
    assert (fold / "embeddings.pt").is_file()
    assert (fold / "encoders.json").read_bytes() == (
        integrated / "fold-2" / "encoders.json"
    ).read_bytes()
    # Scoring must work without the tokenizer, backbone or classifier weights.
    shutil.rmtree(tmp_path / "data" / "backbone")
    for name in json.loads((fold / "encoders.json").read_text()):
        (fold / f"{name}.pt").unlink()
    score([*reuse(tmp_path), "--target", "all"])
    assert not list(scorer.rglob("encoders.json"))
    assert (scorer / "splits.csv").read_bytes() == (
        encoders / "splits.csv"
    ).read_bytes()
    assert (scorer / "summary.json").read_bytes() == (
        integrated / "summary.json"
    ).read_bytes()
    predictions = list(integrated.rglob("test.csv"))
    assert len(predictions) == 5
    for path in predictions:
        assert path.read_bytes() == (scorer / path.relative_to(integrated)).read_bytes()
    score([*reuse(tmp_path, "another"), "--target", "content", "--stage", "m1"])
    assert (tmp_path / "another/fold-2/content/m1/scorer.pt").is_file()


def test_one_encoder_is_not_a_trait_scoring_head(tmp_path, p3, capsys):
    root = tmp_path / "encoders"
    encode([*p3, "--out", str(root), "--trait", "content"])
    assert set(json.loads((root / "fold-2/encoders.json").read_text())) == {"content"}
    assert (root / "fold-2/content.pt").is_file()
    with pytest.raises(SystemExit):
        score(reuse(tmp_path))
    assert "--trait all" in capsys.readouterr().err
    assert not (tmp_path / "scorer").exists()


def test_invalid_encoder_requests(tmp_path, p3, capsys):
    root = tmp_path / "encoders"
    with pytest.raises(SystemExit):
        encode([*p3, "--out", str(root), "--trait", "total_score"])
    assert "Choose --trait" in capsys.readouterr().err
    encode([*p3, "--out", str(root), "--check"])
    with pytest.raises(SystemExit):
        score(reuse(tmp_path))
    assert "requires a training run" in capsys.readouterr().err


def test_reject_changed_csv_or_split(tmp_path, p3, capsys):
    root = tmp_path / "encoders"
    encode([*p3, "--out", str(root)])
    with pytest.raises(SystemExit):
        score([*reuse(tmp_path), "--fold", "1"])
    assert "Only fold 2" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        score([*reuse(tmp_path), "--manifest", str(root / "splits.csv")])
    assert "original encoder options" in capsys.readouterr().err
    splits = root / "splits.csv"
    original = splits.read_bytes()
    assignments = pd.read_csv(splits)
    mask = (assignments.fold == 2) & assignments.split.isin(["train", "val"])
    assignments.loc[mask, "split"] = assignments.loc[mask, "split"].replace(
        {"train": "val", "val": "train"}
    )
    assignments.to_csv(splits, index=False)
    with pytest.raises(ValueError, match="fold assignments"):
        score(reuse(tmp_path))
    assert not (tmp_path / "scorer").exists()
    splits.write_bytes(original)
    csv = tmp_path / "data/p3.csv"
    data = pd.read_csv(csv)
    data.loc[0, "text"] = "Different text with the same essay ID."
    data.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="CSV"):
        score(reuse(tmp_path))
    assert not (tmp_path / "scorer").exists()


def test_reject_swapped_folds_and_incomplete_vectors(tmp_path):
    root = tmp_path / "fold-1"
    root.mkdir()
    v = torch.zeros(10, 8)
    traits = ["content", "language"]
    save_embeddings(root, 2, "input", dict.fromkeys(traits, v))
    with pytest.raises(ValueError, match="fold"):
        load_embeddings(tmp_path, 1, "input", traits, 10)
    save_embeddings(root, 1, "input", {"content": v})
    with pytest.raises(ValueError, match="all rubric traits"):
        load_embeddings(tmp_path, 1, "input", traits, 10)
    save_embeddings(root, 1, "input", {"content": v, "language": v[:5]})
    with pytest.raises(ValueError, match="shape"):
        load_embeddings(tmp_path, 1, "input", traits, 10)
