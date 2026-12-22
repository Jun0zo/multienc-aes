"""Prepare a synthetic sample and a tiny, randomly initialized offline model."""

import argparse
import shutil
from pathlib import Path

import pandas as pd
import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import (
    LongformerConfig,
    LongformerForSequenceClassification,
    RobertaConfig,
    RobertaForSequenceClassification,
    RobertaTokenizerFast,
)

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
EXAMPLES = {
    "p3": FIXTURES / "synthetic_p3.csv",
    "aihub": FIXTURES / "synthetic_aihub.csv",
}


def create(root, longformer=False, dataset="p3"):
    sample = EXAMPLES[dataset]
    frame = pd.read_csv(sample)
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(sample, root / f"{dataset}.csv")
    path = root / "backbone"
    path.mkdir()
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        frame.text.tolist(),
        vocab_size=300,
        special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
    )
    bpe.save_model(str(path))
    tokenizer = RobertaTokenizerFast(
        vocab_file=str(path / "vocab.json"),
        merges_file=str(path / "merges.txt"),
        model_max_length=64,
    )
    tokenizer.save_pretrained(path)
    torch.manual_seed(7)
    kwargs = {
        "vocab_size": len(tokenizer),
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "max_position_embeddings": 66,
        "num_labels": 4,
    }
    if longformer:
        model = LongformerForSequenceClassification(
            LongformerConfig(attention_window=8, **kwargs)
        )
    else:
        model = RobertaForSequenceClassification(RobertaConfig(**kwargs))
    model.save_pretrained(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--longformer", action="store_true")
    parser.add_argument("--dataset", choices=EXAMPLES, default="p3")
    args = parser.parse_args()
    create(args.out, args.longformer, args.dataset)
